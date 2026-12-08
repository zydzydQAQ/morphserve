"""Unified Python `PeerByteTransport` adapters backed by C++17 `morphserve::runtime::PeerByteTransport`."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import socket
import threading
from typing import Any

from morphserve._core import get_core_lib, last_error


def find_free_tcp_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((str(host), 0))
        return int(sock.getsockname()[1])


def _nccl_hint_path(hint_lib_path: str | Path | None = None) -> bytes | None:
    if hint_lib_path is not None:
        return str(hint_lib_path).encode("utf-8")
    try:
        import torch

        cand = os.path.join(os.path.dirname(os.path.dirname(torch.__file__)), "nvidia", "nccl", "lib", "libnccl.so.2")
        if os.path.exists(cand):
            return cand.encode("utf-8")
    except Exception:
        pass
    return None


def generate_nccl_unique_id(hint_lib_path: str | Path | None = None) -> bytes:
    L = get_core_lib()
    uid_arr = (ctypes.c_uint8 * 128)()
    if int(L.ms_nccl_generate_uid(_nccl_hint_path(hint_lib_path), uid_arr)) != 0:
        raise RuntimeError(f"ms_nccl_generate_uid failed: {last_error(L)}")
    return bytes(uid_arr)


def _readonly_buffer_ptr(payload: Any) -> tuple[int, int, Any]:
    """Return `(data_ptr, nbytes, keepalive)` with zero copies for `bytes`, `bytearray`, or C-contiguous `memoryview`."""
    if isinstance(payload, bytes):
        nb = len(payload)
        if nb == 0:
            return 0, 0, None
        c_ptr = ctypes.c_char_p(payload)
        addr = int(ctypes.cast(c_ptr, ctypes.c_void_p).value or 0)
        return addr, nb, (payload, c_ptr)
    if isinstance(payload, bytearray):
        nb = len(payload)
        if nb == 0:
            return 0, 0, None
        c_arr = (ctypes.c_uint8 * nb).from_buffer(payload)
        return ctypes.addressof(c_arr), nb, (payload, c_arr)
    if isinstance(payload, memoryview):
        mv = payload.cast("B") if payload.c_contiguous else memoryview(payload.tobytes())
        nb = mv.nbytes
        if nb == 0:
            return 0, 0, None
        if not mv.readonly:
            c_arr = (ctypes.c_uint8 * nb).from_buffer(mv)
            return ctypes.addressof(c_arr), nb, (mv, c_arr)
        raw = mv.tobytes()
        c_ptr = ctypes.c_char_p(raw)
        addr = int(ctypes.cast(c_ptr, ctypes.c_void_p).value or 0)
        return addr, nb, (raw, c_ptr)
    raw = bytes(payload)
    nb = len(raw)
    if nb == 0:
        return 0, 0, None
    c_ptr = ctypes.c_char_p(raw)
    addr = int(ctypes.cast(c_ptr, ctypes.c_void_p).value or 0)
    return addr, nb, (raw, c_ptr)


class PeerByteTransport:
    """Base RAII wrapper over C++17 `ms_transport_t` (`ms_transport_send`/`recv`/`close`/`destroy`)."""

    _transport_kind: str = "transport"
    _send_error_cls: type[Exception] = RuntimeError
    _recv_error_cls: type[Exception] = RuntimeError

    def __init__(self, rank: int, world_size: int, handle: int, lib: ctypes.CDLL) -> None:
        if handle == 0:
            raise RuntimeError(f"{self._transport_kind} handle must be non-null")
        self.rank, self.world_size, self._lib, self._handle = int(rank), int(world_size), lib, int(handle)
        self._mu = threading.RLock()
        self._op_cv = threading.Condition(self._mu)
        self._active_ops = 0
        self._closing = False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "PeerByteTransport":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _ensure_open(self, *, err_cls: type[Exception] | None = None) -> int:
        with self._mu:
            h = getattr(self, "_handle", 0)
            if not h or getattr(self, "_closing", False):
                raise (err_cls or self._send_error_cls)(f"{self._transport_kind} transport is closed")
            return h

    @contextmanager
    def _use_handle(self, *, err_cls: type[Exception] | None = None) -> Iterator[int]:
        with self._mu:
            h = getattr(self, "_handle", 0)
            if not h or getattr(self, "_closing", False):
                raise (err_cls or self._send_error_cls)(f"{self._transport_kind} transport is closed")
            self._active_ops += 1
        try:
            yield h
        finally:
            with self._mu:
                self._active_ops = max(0, self._active_ops - 1)
                if self._active_ops == 0:
                    self._op_cv.notify_all()

    def _send_ptr(self, src_ptr: int, nbytes: int, dst_rank: int, *, cuda_stream: int = 0, sync_stream: bool = True) -> float:
        with self._use_handle(err_cls=self._send_error_cls) as h:
            elapsed = float(
                self._lib.ms_transport_send(
                    ctypes.c_void_p(h),
                    ctypes.c_void_p(int(src_ptr)),
                    ctypes.c_size_t(int(nbytes)),
                    ctypes.c_int(int(dst_rank)),
                    ctypes.c_void_p(int(cuda_stream)),
                    1 if sync_stream else 0,
                )
            )
        if elapsed < 0.0:
            raise self._send_error_cls(f"ms_transport_send({self._transport_kind}) failed: {last_error(self._lib)}")
        return round(elapsed, 3)

    def _recv_ptr(self, dst_ptr: int, nbytes: int, src_rank: int, *, cuda_stream: int = 0, sync_stream: bool = True) -> tuple[int, float]:
        actual, elapsed = ctypes.c_size_t(0), ctypes.c_double(0.0)
        with self._use_handle(err_cls=self._recv_error_cls) as h:
            rc = int(
                self._lib.ms_transport_recv(
                    ctypes.c_void_p(h),
                    ctypes.c_void_p(int(dst_ptr)),
                    ctypes.c_size_t(int(nbytes)),
                    ctypes.c_int(int(src_rank)),
                    ctypes.c_void_p(int(cuda_stream)),
                    1 if sync_stream else 0,
                    ctypes.byref(actual),
                    ctypes.byref(elapsed),
                )
            )
        if rc != 0:
            raise self._recv_error_cls(f"ms_transport_recv({self._transport_kind}) failed: {last_error(self._lib)}")
        return int(actual.value), round(float(elapsed.value), 3)

    def alloc_recv_u8(self, nbytes: int) -> Any:
        return bytearray(max(0, int(nbytes)))

    def send_u8(self, payload: Any, dst_rank: int, sync_stream: bool = True, *, ready_event: Any = None, cuda_stream: int | None = None) -> float:
        del ready_event
        addr, nb, _keepalive = _readonly_buffer_ptr(payload)
        return self._send_ptr(addr, nb, int(dst_rank), cuda_stream=int(cuda_stream or 0), sync_stream=sync_stream)

    def recv_u8(
        self, nbytes: int, src_rank: int, sync_stream: bool = True, *, out_tensor: Any = None, ready_event: Any = None, cuda_stream: int | None = None
    ) -> tuple[Any, float]:
        del ready_event
        nb = max(0, int(nbytes))
        if isinstance(out_tensor, (bytearray, memoryview)):
            out_mv = memoryview(out_tensor).cast("B")
            try:
                if nb == 0:
                    _, elapsed_ms = self._recv_ptr(0, 0, int(src_rank), cuda_stream=int(cuda_stream or 0), sync_stream=sync_stream)
                    return out_tensor, elapsed_ms
                if (not out_mv.readonly) and out_mv.c_contiguous and out_mv.nbytes >= nb:
                    c_arr = (ctypes.c_uint8 * nb).from_buffer(out_mv)
                    try:
                        _, elapsed_ms = self._recv_ptr(
                            ctypes.addressof(c_arr),
                            nb,
                            int(src_rank),
                            cuda_stream=int(cuda_stream or 0),
                            sync_stream=sync_stream,
                        )
                    finally:
                        del c_arr
                    return out_tensor, elapsed_ms
                tmp = bytearray(nb)
                c_tmp = (ctypes.c_uint8 * nb).from_buffer(tmp)
                try:
                    actual, elapsed_ms = self._recv_ptr(
                        ctypes.addressof(c_tmp),
                        nb,
                        int(src_rank),
                        cuda_stream=int(cuda_stream or 0),
                        sync_stream=sync_stream,
                    )
                finally:
                    del c_tmp
                got = min(nb, actual)
                if len(out_tensor) < got:
                    raise ValueError(f"out_tensor len {len(out_tensor)} < recv nbytes {got}")
                out_tensor[:got] = tmp[:got]
                return out_tensor, elapsed_ms
            finally:
                out_mv.release()
        if nb == 0:
            _, elapsed_ms = self._recv_ptr(0, 0, int(src_rank), cuda_stream=int(cuda_stream or 0), sync_stream=sync_stream)
            return b"", elapsed_ms
        buf = bytearray(nb)
        c_buf = (ctypes.c_uint8 * nb).from_buffer(buf)
        try:
            actual, elapsed_ms = self._recv_ptr(
                ctypes.addressof(c_buf),
                nb,
                int(src_rank),
                cuda_stream=int(cuda_stream or 0),
                sync_stream=sync_stream,
            )
        finally:
            del c_buf
        got = min(nb, actual)
        return (bytes(buf[:got]) if got > 0 else b""), elapsed_ms

    def wait_cuda_event(self, event: Any, cuda_stream: int | None = None) -> bool:
        """Enqueue GPU-side `cuStreamWaitEvent` on the transport stream; returns False if host fallback needed."""
        if event is None:
            return True
        raw_ev = int(getattr(event, "cuda_event", 0) or 0)
        if raw_ev == 0 or not hasattr(self._lib, "ms_transport_wait_event"):
            return False
        with self._use_handle(err_cls=self._send_error_cls) as h:
            rc = int(
                self._lib.ms_transport_wait_event(
                    ctypes.c_void_p(h), ctypes.c_void_p(raw_ev), ctypes.c_void_p(int(cuda_stream or 0))
                )
            )
        if rc != 0:
            raise self._send_error_cls(f"ms_transport_wait_event({self._transport_kind}) failed: {last_error(self._lib)}")
        return True

    def record_cuda_event(self, event: Any, cuda_stream: int | None = None) -> bool:
        """Record `event` onto the transport CUDA stream (`cuEventRecord`); returns False if unavailable."""
        if event is None:
            return False
        raw_ev = int(getattr(event, "cuda_event", 0) or 0)
        if raw_ev == 0 or not hasattr(self._lib, "ms_transport_record_event"):
            return False
        with self._use_handle(err_cls=self._send_error_cls) as h:
            rc = int(
                self._lib.ms_transport_record_event(
                    ctypes.c_void_p(h), ctypes.c_void_p(raw_ev), ctypes.c_void_p(int(cuda_stream or 0))
                )
            )
        if rc != 0:
            raise self._send_error_cls(f"ms_transport_record_event({self._transport_kind}) failed: {last_error(self._lib)}")
        return True

    def sync_transfer_stream(self, cuda_stream: int | None = None) -> None:
        """Synchronize the transport CUDA stream once after async double-buffered chunks."""
        if not hasattr(self._lib, "ms_transport_sync_stream"):
            return
        with self._use_handle(err_cls=self._send_error_cls) as h:
            rc = int(self._lib.ms_transport_sync_stream(ctypes.c_void_p(h), ctypes.c_void_p(int(cuda_stream or 0))))
        if rc != 0:
            raise self._send_error_cls(f"ms_transport_sync_stream({self._transport_kind}) failed: {last_error(self._lib)}")

    def close(self) -> None:
        mu = getattr(self, "_mu", None)
        if mu is None:
            h = getattr(self, "_handle", 0)
            if h:
                self._handle = 0
                self._lib.ms_transport_close(ctypes.c_void_p(h))
                self._lib.ms_transport_destroy(ctypes.c_void_p(h))
            return
        with mu:
            h = getattr(self, "_handle", 0)
            if not h or getattr(self, "_closing", False):
                return
            self._closing = True
        try:
            self._lib.ms_transport_close(ctypes.c_void_p(h))
        finally:
            with mu:
                while self._active_ops > 0:
                    self._op_cv.wait(timeout=0.5)
                self._handle = 0
            self._lib.ms_transport_destroy(ctypes.c_void_p(h))


class NcclPeerAdapter(PeerByteTransport):
    """Multi-rank NCCL P2P byte communicator backed by C++17 `NcclPeerAdapter` & its internal CUDA transfer stream."""

    _transport_kind = "nccl"

    def __init__(self, rank: int, world_size: int, uid_bytes: bytes, device_index: int, *, hint_lib_path: str | Path | None = None) -> None:
        import torch

        if len(uid_bytes) != 128:
            raise ValueError(f"expected 128-byte ncclUniqueId, got {len(uid_bytes)}")
        self.device_index = int(device_index)
        self.device = torch.device(f"cuda:{self.device_index}")
        torch.cuda.set_device(self.device)
        L = get_core_lib()
        uid_arr = (ctypes.c_uint8 * 128).from_buffer_copy(uid_bytes)
        h = int(L.ms_nccl_create(ctypes.c_int(int(rank)), ctypes.c_int(int(world_size)), uid_arr, ctypes.c_int(self.device_index), _nccl_hint_path(hint_lib_path)) or 0)
        if h == 0:
            raise RuntimeError(f"ms_nccl_create failed: {last_error(L)}")
        super().__init__(rank=rank, world_size=world_size, handle=h, lib=L)

    @staticmethod
    def generate_unique_id_bytes(hint_lib_path: str | Path | None = None) -> bytes:
        return generate_nccl_unique_id(hint_lib_path=hint_lib_path)

    def alloc_recv_u8(self, nbytes: int) -> Any:
        import torch

        torch.cuda.set_device(self.device)
        return torch.empty((max(0, int(nbytes)),), dtype=torch.uint8, device=self.device)

    def send_u8(
        self,
        tensor_u8: Any,
        dst_rank: int,
        sync_stream: bool = True,
        *,
        ready_event: Any = None,
        cuda_stream: int | None = None,
        use_gpu_wait: bool = False,
    ) -> float:
        import torch

        torch.cuda.set_device(self.device)
        nbytes = int(tensor_u8.numel()) * (int(tensor_u8.element_size()) if hasattr(tensor_u8, "element_size") else 1)
        if nbytes <= 0:
            return 0.0
        stream_ptr = int(cuda_stream) if cuda_stream is not None else 0
        if ready_event is not None:
            if not (use_gpu_wait and self.wait_cuda_event(ready_event, cuda_stream=stream_ptr)):
                ready_event.synchronize()
        elif stream_ptr == 0 and getattr(tensor_u8, "is_cuda", False):
            torch.cuda.current_stream(self.device).synchronize()
        return self._send_ptr(int(tensor_u8.data_ptr()), nbytes, int(dst_rank), cuda_stream=stream_ptr, sync_stream=sync_stream)

    def recv_u8(
        self,
        nbytes: int,
        src_rank: int,
        sync_stream: bool = True,
        *,
        out_tensor: Any = None,
        ready_event: Any = None,
        cuda_stream: int | None = None,
        use_gpu_wait: bool = False,
    ) -> tuple[Any, float]:
        import torch

        torch.cuda.set_device(self.device)
        nb = max(0, int(nbytes))
        if out_tensor is not None:
            if int(out_tensor.numel()) < nb:
                raise ValueError(f"out_tensor numel {int(out_tensor.numel())} < requested recv nbytes {nb}")
            flat = out_tensor
        else:
            flat = torch.empty((nb,), dtype=torch.uint8, device=self.device)
        if nb <= 0:
            return flat, 0.0
        stream_ptr = int(cuda_stream) if cuda_stream is not None else 0
        if ready_event is not None:
            if not (use_gpu_wait and self.wait_cuda_event(ready_event, cuda_stream=stream_ptr)):
                ready_event.synchronize()
        elif stream_ptr == 0 and getattr(flat, "is_cuda", False):
            torch.cuda.default_stream(self.device).synchronize()
        _, elapsed_ms = self._recv_ptr(int(flat.data_ptr()), nb, int(src_rank), cuda_stream=stream_ptr, sync_stream=sync_stream)
        return flat, elapsed_ms

    def send_tensor(self, tensor: Any, dst_rank: int, sync_stream: bool = True, *, ready_event: Any = None, cuda_stream: int | None = None) -> float:
        import torch

        flat_u8 = tensor.to(self.device).contiguous().view(torch.uint8).reshape(-1)
        return self.send_u8(flat_u8, dst_rank=dst_rank, sync_stream=sync_stream, ready_event=ready_event, cuda_stream=cuda_stream)

    def recv_tensor(self, shape: Sequence[int], dtype: Any, src_rank: int, sync_stream: bool = True, *, cuda_stream: int | None = None) -> tuple[Any, float]:
        import torch

        out = torch.empty(tuple(int(d) for d in shape), dtype=dtype, device=self.device)
        nbytes = int(out.numel() * out.element_size())
        if nbytes <= 0:
            return out, 0.0
        _, elapsed_ms = self.recv_u8(nbytes, src_rank=src_rank, sync_stream=sync_stream, out_tensor=out.view(torch.uint8).reshape(-1), cuda_stream=cuda_stream)
        return out, elapsed_ms


DirectNcclMesh = NcclPeerAdapter


class TcpPeerEndpoint(PeerByteTransport):
    """Full-duplex POSIX `TCP_NODELAY` P2P byte endpoint backed by C++17 `TcpPeerAdapter`."""

    _transport_kind = "tcp"
    _send_error_cls = ConnectionError
    _recv_error_cls = ConnectionError

    def __init__(self, rank: int, world_size: int, bind_host: str = "127.0.0.1") -> None:
        self.bind_host = str(bind_host)
        L = get_core_lib()
        h = int(L.ms_tcp_create(ctypes.c_int(int(rank)), ctypes.c_int(int(world_size)), self.bind_host.encode("utf-8")) or 0)
        if h == 0:
            raise OSError(f"ms_tcp_create failed: {last_error(L)}")
        super().__init__(rank=rank, world_size=world_size, handle=h, lib=L)
        self.bound_port = int(L.ms_tcp_bound_port(ctypes.c_void_p(h)))

    def set_directory(self, directory: Mapping[int | str, Any]) -> None:
        with self._use_handle(err_cls=self._send_error_cls) as h:
            for r, hp in directory.items():
                rk = int(r)
                if rk != self.rank and int(self._lib.ms_tcp_set_peer(ctypes.c_void_p(h), ctypes.c_int(rk), str(hp[0]).encode("utf-8"), ctypes.c_int(int(hp[1])))) != 0:
                    raise OSError(f"ms_tcp_set_peer({rk}) failed: {last_error(self._lib)}")


class TcpByteMesh:
    """Convenience N-rank `TcpPeerEndpoint` full mesh for single-host TCP transport tests."""

    def __init__(self, world_size: int, bind_host: str = "127.0.0.1") -> None:
        self.world_size = int(world_size)
        self.endpoints = [TcpPeerEndpoint(r, self.world_size, bind_host=bind_host) for r in range(self.world_size)]
        directory = {r: (bind_host, ep.bound_port) for r, ep in enumerate(self.endpoints)}
        for ep in self.endpoints:
            ep.set_directory(directory)

    def __enter__(self) -> "TcpByteMesh":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def endpoint_for(self, rank: int) -> TcpPeerEndpoint:
        return self.endpoints[int(rank)]

    def close(self) -> None:
        for ep in self.endpoints:
            ep.close()


class InMemoryByteBus:
    """Thread-safe pairwise FIFO byte bus and named SHM store backed by C++17 `InMemoryTransportBus`."""

    def __init__(self, world_size: int) -> None:
        self.world_size = max(2, int(world_size))
        self._lib = get_core_lib()
        h = int(self._lib.ms_mem_bus_create(ctypes.c_int(self.world_size)) or 0)
        if h == 0:
            raise RuntimeError(f"ms_mem_bus_create failed: {last_error(self._lib)}")
        self._handle = h

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "InMemoryByteBus":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def endpoint_for(self, rank: int) -> "InMemoryPeerMesh":
        return InMemoryPeerMesh(self, rank)

    def put_shm(self, name: str, data: bytes) -> None:
        addr, nb, _keepalive = _readonly_buffer_ptr(data)
        rc = int(self._lib.ms_mem_bus_put_shm(ctypes.c_void_p(self._handle), name.encode("utf-8"), ctypes.c_void_p(addr), ctypes.c_size_t(nb)))
        if rc != 0:
            raise RuntimeError(f"ms_mem_bus_put_shm failed: {last_error(self._lib)}")

    def pop_shm(self, name: str) -> bytes:
        out_ptr = ctypes.c_void_p(0)
        sz = int(self._lib.ms_mem_bus_pop_shm_size(ctypes.c_void_p(self._handle), name.encode("utf-8"), ctypes.byref(out_ptr)))
        if sz <= 0 or not out_ptr.value:
            return b""
        try:
            return ctypes.string_at(out_ptr.value, sz)
        finally:
            self._lib.ms_free_bytes(out_ptr)

    def close(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            self._lib.ms_mem_bus_destroy(ctypes.c_void_p(h))


class InMemoryPeerMesh(PeerByteTransport):
    """In-process pairwise byte endpoint backed by C++17 `InMemoryPeerAdapter`."""

    _transport_kind = "mem"
    _recv_error_cls = TimeoutError

    def __init__(self, bus: InMemoryByteBus, rank: int) -> None:
        self.bus = bus
        L = bus._lib
        h = int(L.ms_mem_bus_endpoint(ctypes.c_void_p(bus._handle), ctypes.c_int(int(rank))) or 0)
        if h == 0:
            raise RuntimeError(f"ms_mem_bus_endpoint failed: {last_error(L)}")
        super().__init__(rank=rank, world_size=bus.world_size, handle=h, lib=L)


__all__ = [
    "DirectNcclMesh",
    "InMemoryByteBus",
    "InMemoryPeerMesh",
    "NcclPeerAdapter",
    "PeerByteTransport",
    "TcpByteMesh",
    "TcpPeerEndpoint",
    "find_free_tcp_port",
    "generate_nccl_unique_id",
]
