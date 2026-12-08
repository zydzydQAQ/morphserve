"""Worker fleet abstraction (`WorkerFleet`) and 3 execution adapters: InMemory, LocalMp, MultiNodeTcp."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import ctypes
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import socket
import struct
import threading
import time
import traceback
from typing import Any, Protocol

from ._ffi import CF_OK, check_runtime_rc, runtime_lib
from .config import ClusterConfig, TopologySpec
from .telemetry import read_shmem_kib

AckCallback = Callable[[dict[str, Any]], None]
FaultCallback = Callable[[list[int], str], None]
WorkerFactory = Callable[[int, ClusterConfig, Any, AckCallback], Any]


class WorkerFleet(Protocol):
    """Narrow transport seam separating `CrossfadeOrchestrator` from worker execution topology."""

    def start(self, on_ack: AckCallback, on_fault: FaultCallback | None = None) -> dict[str, Any]:
        """Start all ranks and return cluster readiness metadata keyed by rank."""

    def send(self, rank: int, payload: dict[str, Any]) -> None:
        """Deliver one wire command dict to global `rank`."""

    def shutdown(self) -> None:
        """Stop all ranks and release transport/process resources."""


def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = sock.recv(nbytes - len(buf))
        if not chunk:
            raise ConnectionError("unexpected EOF on multi-node TCP stream")
        buf.extend(chunk)
    return bytes(buf)


class _FramedJsonChannel:
    """Thread-safe full-duplex length-prefixed JSON over TCP (`TCP_NODELAY=1`)."""

    def __init__(self, sock: socket.socket, *, timeout_s: float | None = None) -> None:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(timeout_s)
        self.sock = sock
        self._write_lock = threading.Lock()
        self._closed = False

    def set_timeout(self, timeout_s: float | None) -> None:
        self.sock.settimeout(timeout_s)

    def send_json(self, obj: Mapping[str, Any]) -> None:
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        pkt = struct.pack("!I", len(raw)) + raw
        with self._write_lock:
            if self._closed:
                raise ConnectionError("TCP JSON channel closed")
            self.sock.sendall(pkt)

    def recv_json(self) -> dict[str, Any]:
        (nbytes,) = struct.unpack("!I", _recv_exact(self.sock, 4))
        return json.loads(_recv_exact(self.sock, nbytes).decode("utf-8"))

    def close(self) -> None:
        with self._write_lock:
            if self._closed:
                return
            self._closed = True
            for fn in (lambda: self.sock.shutdown(socket.SHUT_RDWR), self.sock.close):
                try:
                    fn()
                except OSError:
                    pass


def _generate_nccl_uid() -> bytes:
    lib = runtime_lib()
    uid = (ctypes.c_uint8 * 128)()
    rc = int(lib.cf_nccl_generate_uid(None, uid))
    check_runtime_rc(rc, "cf_nccl_generate_uid", lib)
    return bytes(uid)


def _resolve_cuda_device(parent_vis: str, local_slot: int) -> str:
    entries = [tok.strip() for tok in str(parent_vis or "").strip().split(",") if tok.strip()]
    slot = max(0, int(local_slot))
    if 0 <= slot < len(entries):
        return entries[slot]
    return entries[0] if len(entries) == 1 else str(slot)


def should_use_lazy_host_mirror(cfg: ClusterConfig) -> bool:
    """Defer 24.6 GiB host memfd mirror on unconstrained 40 GB (`allow_overflow=True`, all `alpha=1.0`)."""
    if not cfg.vmm.use_expert_pager:
        return False
    if cfg.vmm.lazy_host_mirror is not None:
        return bool(cfg.vmm.lazy_host_mirror)
    if not cfg.vmm.allow_overflow or (cfg.vmm.gpu_memory_quota_mib or 0.0) > 0.0:
        return False
    if cfg.model_family == "synthetic":
        return False
    alphas = cfg.initial_alphas_map
    return all(float(alphas.get(r, 1.0)) >= 0.999 for r in range(max(1, cfg.num_gpus)))


def _default_worker_factory(
    rank: int,
    cfg: ClusterConfig,
    transport: Any,
    ack_sink: AckCallback,
    *,
    model_dir: Path,
    bench_root: Path,
    device_index: int = 0,
    numa_node: int = 0,
    pacer: Any = None,
    defer_expert_bind: bool = False,
) -> Any:
    """Instantiate `ModelWorker` wrapping the requested `ModelBackend`."""
    from .models import build_model_backend
    from .runtime.worker import ModelWorker

    backend = build_model_backend(
        rank=rank,
        config=cfg,
        model_dir=model_dir,
        bench_root=bench_root,
        device_index=device_index,
        numa_node=numa_node,
    )
    return ModelWorker(
        rank=rank,
        config=cfg,
        backend=backend,
        transport=transport,
        ack_sink=ack_sink,
        pacer=pacer,
        defer_expert_bind=defer_expert_bind,
    )


# ==================== Adapter 1: InMemoryFleet ====================


class InMemoryFleet:
    """In-process threaded fleet backed by C++ `InMemoryByteBus` (for fast tests & synthetic runs)."""

    def __init__(
        self,
        config: ClusterConfig,
        *,
        model_dir: Path | None = None,
        bench_root: Path | None = None,
        worker_factory: WorkerFactory | None = None,
        use_mem_bus: bool = True,
    ) -> None:
        self.config = config
        self.model_dir = Path(model_dir) if model_dir is not None else Path(".")
        self.bench_root = Path(bench_root) if bench_root is not None else Path(".")
        self._worker_factory = worker_factory
        self._use_mem_bus = bool(use_mem_bus)
        self._bus_handle: Any = None
        self._workers: dict[int, Any] = {}
        self._threads: dict[int, threading.Thread] = {}
        self._started = False

    def start(self, on_ack: AckCallback, on_fault: FaultCallback | None = None) -> dict[str, Any]:
        del on_fault
        n = int(self.config.num_gpus)
        if self._use_mem_bus:
            lib = runtime_lib()
            self._bus_handle = lib.cf_mem_bus_create(n)

        ready_workers: dict[int, dict[str, Any]] = {}
        for rank in range(n):
            transport = None
            if self._bus_handle:
                from .runtime.vmm import PeerTransport

                ep = runtime_lib().cf_mem_bus_endpoint(self._bus_handle, rank)
                transport = PeerTransport(ep, rank=rank, world_size=n, mem_bus_handle=self._bus_handle)
            if self._worker_factory is not None:
                worker = self._worker_factory(rank, self.config, transport, on_ack)
            else:
                worker = _default_worker_factory(
                    rank,
                    self.config,
                    transport,
                    on_ack,
                    model_dir=self.model_dir,
                    bench_root=self.bench_root,
                    device_index=0,
                    numa_node=0,
                )
            ready_info = worker.warmup_and_snapshot()
            self._workers[rank] = worker
            ready_workers[rank] = ready_info
            th = threading.Thread(target=worker.serve_forever, name=f"cf-worker-r{rank}", daemon=True)
            th.start()
            self._threads[rank] = th

        self._started = True
        return {
            "num_gpus": n,
            "num_nodes": 1,
            "gpus_per_node": n,
            "policy": self.config.name,
            "host_shmem_delta_gib": 0.0,
            "workers": ready_workers,
        }

    def send(self, rank: int, payload: dict[str, Any]) -> None:
        worker = self._workers.get(int(rank))
        if worker is None:
            raise RuntimeError(f"rank {rank} is not running")
        worker.enqueue(payload)

    def shutdown(self) -> None:
        if not self._started and not self._workers:
            return
        for worker in self._workers.values():
            try:
                worker.enqueue({"channel": "main", "op": "SHUTDOWN"})
            except Exception:
                pass
        for th in self._threads.values():
            th.join(timeout=5.0)
        for worker in self._workers.values():
            try:
                worker.close()
            except Exception:
                pass
        self._workers.clear()
        self._threads.clear()
        if self._bus_handle:
            try:
                runtime_lib().cf_mem_bus_destroy(self._bus_handle)
            except Exception:
                pass
            self._bus_handle = None
        self._started = False


# ==================== Adapter 2: LocalMpFleet ====================


def _run_mp_worker(
    rank: int,
    cfg_dict: dict[str, Any],
    topo_dict: dict[str, Any],
    model_dir_str: str,
    bench_root_str: str,
    cmd_q: Any,
    ack_q: Any,
    h2d_lock_dir: str = "",
) -> None:
    """Persistent GPU worker process managed by `LocalMpFleet` / `LocalNodeHost`."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    cfg = ClusterConfig.from_dict(cfg_dict)
    topo = TopologySpec.from_dict(topo_dict)

    import torch

    has_cuda = torch.cuda.is_available()
    dev_cnt = max(1, torch.cuda.device_count()) if has_cuda else max(1, topo.gpus_per_node)
    local_dev = (0 if dev_cnt == 1 else (rank % dev_cnt)) if has_cuda else (rank % max(1, topo.gpus_per_node))
    if has_cuda:
        torch.cuda.set_device(local_dev)

    numa_node = topo.numa_node_of(rank)
    grp_id = topo.half_group_id(rank)
    grp_gpus = topo.half_group_gpus(rank)

    from .runtime.vmm import H2dLock, NumaMirror, PeerTransport

    eff_lock_dir = h2d_lock_dir or str(Path(os.environ.get("KAIROS_TRANSFER_DIR", "/tmp")) / "crossfade_h2d_locks")
    pacer = H2dLock(topo, max_concurrent_per_half=1, lock_dir=eff_lock_dir, cross_process=True) if cfg.use_h2d_pacer else None
    mirror: NumaMirror | None = None
    transport: PeerTransport | None = None
    worker: Any = None
    stop_inbox = threading.Event()
    inbox_thread: threading.Thread | None = None

    try:
        defer_bind = bool(cfg.vmm.use_vmm and cfg.vmm.use_expert_pager)
        worker = _default_worker_factory(
            rank,
            cfg,
            None,
            ack_q.put,
            model_dir=Path(model_dir_str),
            bench_root=Path(bench_root_str),
            device_index=local_dev,
            numa_node=numa_node,
            pacer=pacer,
            defer_expert_bind=defer_bind,
        )

        lazy_mirror = should_use_lazy_host_mirror(cfg)
        if defer_bind and worker.total_mirror_bytes > 0:
            if lazy_mirror:
                worker.attach_expert_mirror(None, populate=False)
            elif cfg.vmm.use_shared_numa_mirror and len(grp_gpus) >= 2:
                is_leader = rank == grp_gpus[0]
                if is_leader:
                    mirror = NumaMirror.create(
                        nbytes=worker.total_mirror_bytes,
                        numa_node=numa_node,
                        name=f"cf_{cfg.model_family}_g{grp_id}_{os.getpid()}",
                    )
                    worker.attach_expert_mirror(mirror, populate=True)
                    info = mirror.info()
                    ack_q.put({
                        "op": "INIT_LEADER_MIRROR",
                        "rank": rank,
                        "group_id": grp_id,
                        "pid": os.getpid(),
                        "fd": info["fd"],
                        "nbytes": info["nbytes"],
                        "inode": info["inode"],
                    })
                else:
                    ack_q.put({"op": "INIT_FOLLOWER_READY", "rank": rank, "group_id": grp_id})
                attach_msg = cmd_q.get()
                if attach_msg.get("op") != "ATTACH_SHARED_MIRROR":
                    raise RuntimeError(f"unexpected init message: {attach_msg}")
                if not is_leader:
                    info = attach_msg["leaders"][str(grp_id)]
                    mirror = NumaMirror.attach_proc_fd(
                        leader_pid=int(info["pid"]),
                        leader_fd=int(info["fd"]),
                        nbytes=int(info["nbytes"]),
                        numa_node=numa_node,
                    )
                    worker.attach_expert_mirror(mirror, populate=False)
            else:
                worker.attach_expert_mirror(None, populate=True)

        ack_q.put({"op": "READY_FOR_MESH", "rank": rank})
        mesh_msg = cmd_q.get()
        if mesh_msg.get("op") != "INIT_MESH":
            raise RuntimeError(f"expected INIT_MESH, got {mesh_msg}")
        if mesh_msg.get("uid_bytes") is not None and cfg.num_gpus >= 2:
            transport = PeerTransport.create_nccl(
                rank=rank,
                world_size=cfg.num_gpus,
                uid_bytes=mesh_msg["uid_bytes"],
                device_index=local_dev,
            )
            worker.set_transport(transport)

        snap = worker.warmup_and_snapshot()

        def _pump() -> None:
            while not stop_inbox.is_set():
                try:
                    msg = cmd_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if msg is None:
                    continue
                worker.enqueue(msg)
                if msg.get("op") == "SHUTDOWN":
                    break

        inbox_thread = threading.Thread(target=_pump, name=f"cf-inbox-r{rank}", daemon=True)
        inbox_thread.start()
        ack_q.put({"op": "WORKER_READY", **snap})
        worker.serve_forever()
    except Exception as exc:
        ack_q.put({
            "op": "WORKER_FATAL",
            "rank": rank,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-1500:],
        })
    finally:
        stop_inbox.set()
        if inbox_thread is not None:
            inbox_thread.join(timeout=1.0)
        for obj in (transport, worker, mirror, pacer):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()


class LocalNodeHost:
    """Manages `gpus_per_node` ranks on one host for either `mp_gpu` or `inproc_tcp` backends."""

    def __init__(
        self,
        *,
        node_rank: int,
        gpus_per_node: int,
        config: ClusterConfig,
        topology: TopologySpec,
        model_dir: Path,
        bench_root: Path,
        backend: str,
        on_ack: AckCallback,
        on_fault: FaultCallback | None = None,
        advertise_host: str = "127.0.0.1",
        worker_factory: WorkerFactory | None = None,
    ) -> None:
        self.node_rank = int(node_rank)
        self.gpus_per_node = int(gpus_per_node)
        self.rank_offset = self.node_rank * self.gpus_per_node
        self.global_ranks = tuple(range(self.rank_offset, self.rank_offset + self.gpus_per_node))
        self.config = config
        self.topology = topology
        self.model_dir = Path(model_dir)
        self.bench_root = Path(bench_root)
        self.backend = str(backend)
        self.on_ack = on_ack
        self.on_fault = on_fault
        self.advertise_host = str(advertise_host)
        self._worker_factory = worker_factory

        self._procs: dict[int, Any] = {}
        self._cmd_qs: dict[int, Any] = {}
        self._ack_q: Any = None
        self._ack_thread: threading.Thread | None = None
        self._stop_ev = threading.Event()
        self._shmem_before_kib = read_shmem_kib()

        # In-process TCP mode state.
        self._workers: dict[int, Any] = {}
        self._threads: dict[int, threading.Thread] = {}
        self._tcp_transports: dict[int, Any] = {}

    def prepare_until_mesh(self) -> dict[str, Any]:
        """Spawn workers, finish shared-mirror handshake, and return TCP directory if applicable."""
        if self.backend == "inproc_tcp":
            from .runtime.vmm import PeerTransport

            tcp_dir: dict[str, dict[str, Any]] = {}
            for r in self.global_ranks:
                tr = PeerTransport.create_tcp(rank=r, world_size=self.config.num_gpus, bind_host="0.0.0.0")
                self._tcp_transports[r] = tr
                tcp_dir[str(r)] = {"host": self.advertise_host, "port": tr.bound_port}
            return {"tcp_endpoints": tcp_dir}

        ctx = mp.get_context("spawn")
        self._ack_q = ctx.Queue()
        parent_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        cfg_dict = self.config.to_dict()
        topo_dict = self.topology.to_dict()
        h2d_lock_dir = str(
            Path(os.environ.get("KAIROS_TRANSFER_DIR", "/tmp"))
            / f"cf_h2d_locks_{os.getpid()}_n{self.node_rank}"
        )

        for slot, r in enumerate(self.global_ranks):
            cq = ctx.Queue()
            self._cmd_qs[r] = cq
            prev_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
            try:
                if parent_vis:
                    os.environ["CUDA_VISIBLE_DEVICES"] = _resolve_cuda_device(parent_vis, slot)
                proc = ctx.Process(
                    target=_run_mp_worker,
                    args=(r, cfg_dict, topo_dict, str(self.model_dir), str(self.bench_root), cq, self._ack_q, h2d_lock_dir),
                    name=f"cf-gpu-r{r}",
                )
                proc.start()
                self._procs[r] = proc
            finally:
                if prev_vis is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = prev_vis

        leaders: dict[str, dict[str, Any]] = {}
        sent_mirror_attach = False
        ready_mesh: set[int] = set()
        mirror_pending = set(self.global_ranks)
        deadline = time.monotonic() + 900.0
        while len(ready_mesh) < len(self.global_ranks):
            rem = max(0.1, deadline - time.monotonic())
            msg = self._ack_q.get(timeout=rem)
            op = msg.get("op")
            if op == "WORKER_FATAL":
                raise RuntimeError(f"rank {msg.get('rank')} fatal: {msg.get('error')}\n{msg.get('traceback', '')}")
            if op == "INIT_LEADER_MIRROR":
                leaders[str(msg["group_id"])] = msg
                mirror_pending.discard(int(msg["rank"]))
            elif op == "INIT_FOLLOWER_READY":
                mirror_pending.discard(int(msg["rank"]))
            elif op == "READY_FOR_MESH":
                ready_mesh.add(int(msg["rank"]))
            if not sent_mirror_attach and not mirror_pending and leaders:
                # Snapshot before clearing: mp.Queue.put() pickles asynchronously on a feeder thread.
                leaders_snap = dict(leaders)
                sent_mirror_attach = True
                for r in self.global_ranks:
                    self._cmd_qs[r].put({"op": "ATTACH_SHARED_MIRROR", "leaders": leaders_snap})
                leaders.clear()
        return {"tcp_endpoints": {}}

    def finalize_mesh_and_start(
        self,
        *,
        uid_bytes: bytes | None = None,
        tcp_directory: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Connect peer mesh across all ranks and start command dispatch."""
        if self.backend == "inproc_tcp":
            ready_workers: dict[int, dict[str, Any]] = {}
            for r, tr in self._tcp_transports.items():
                for peer_str, ep in (tcp_directory or {}).items():
                    pr = int(peer_str)
                    if pr != r:
                        tr.set_peer(pr, str(ep["host"]), int(ep["port"]))
                if self._worker_factory is not None:
                    worker = self._worker_factory(r, self.config, tr, self.on_ack)
                else:
                    worker = _default_worker_factory(
                        r,
                        self.config,
                        tr,
                        self.on_ack,
                        model_dir=self.model_dir,
                        bench_root=self.bench_root,
                    )
                ready_workers[r] = worker.warmup_and_snapshot()
                self._workers[r] = worker
                th = threading.Thread(target=worker.serve_forever, name=f"cf-tcp-r{r}", daemon=True)
                th.start()
                self._threads[r] = th
            return {"workers": ready_workers, "host_shmem_delta_gib": 0.0}

        for r in self.global_ranks:
            self._cmd_qs[r].put({"op": "INIT_MESH", "uid_bytes": uid_bytes})

        ready_workers = {}
        deadline = time.monotonic() + 900.0
        while len(ready_workers) < len(self.global_ranks):
            rem = max(0.1, deadline - time.monotonic())
            msg = self._ack_q.get(timeout=rem)
            op = msg.get("op")
            if op == "WORKER_FATAL":
                raise RuntimeError(f"rank {msg.get('rank')} fatal: {msg.get('error')}\n{msg.get('traceback', '')}")
            if op == "WORKER_READY":
                ready_workers[int(msg["rank"])] = msg

        def _ack_pump() -> None:
            while not self._stop_ev.is_set():
                try:
                    msg = self._ack_q.get(timeout=0.05)
                except queue.Empty:
                    dead = [r for r, p in self._procs.items() if p.exitcode not in (None, 0)]
                    if dead and self.on_fault is not None:
                        self.on_fault(dead, f"worker process exited unexpectedly on ranks {dead}")
                        break
                    continue
                if msg.get("op") == "WORKER_FATAL":
                    if self.on_fault is not None:
                        self.on_fault([int(msg.get("rank", -1))], str(msg.get("error", "worker fatal")))
                else:
                    self.on_ack(msg)

        self._ack_thread = threading.Thread(target=_ack_pump, name=f"cf-ack-n{self.node_rank}", daemon=True)
        self._ack_thread.start()
        shmem_delta = max(0.0, (read_shmem_kib() - self._shmem_before_kib) / float(1024**2))
        return {"workers": ready_workers, "host_shmem_delta_gib": round(shmem_delta, 3)}

    def send(self, rank: int, payload: dict[str, Any]) -> None:
        r = int(rank)
        if self.backend == "inproc_tcp":
            self._workers[r].enqueue(payload)
        else:
            self._cmd_qs[r].put(payload)

    def shutdown(self) -> None:
        self._stop_ev.set()
        if self.backend == "inproc_tcp":
            for w in self._workers.values():
                try:
                    w.enqueue({"channel": "main", "op": "SHUTDOWN"})
                except Exception:
                    pass
            for th in self._threads.values():
                th.join(timeout=5.0)
            for w in self._workers.values():
                try:
                    w.close()
                except Exception:
                    pass
            for tr in self._tcp_transports.values():
                try:
                    tr.close()
                except Exception:
                    pass
            self._workers.clear()
            self._threads.clear()
            self._tcp_transports.clear()
            return

        for cq in self._cmd_qs.values():
            try:
                cq.put({"channel": "main", "op": "SHUTDOWN"})
            except Exception:
                pass
        for proc in self._procs.values():
            proc.join(timeout=15.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5.0)
        if self._ack_thread is not None:
            self._ack_thread.join(timeout=2.0)
        self._procs.clear()
        self._cmd_qs.clear()


class LocalMpFleet:
    """Single-node multi-GPU fleet spawning one persistent OS process per GPU."""

    def __init__(
        self,
        config: ClusterConfig,
        *,
        model_dir: Path,
        bench_root: Path,
        topology: TopologySpec | None = None,
    ) -> None:
        self.config = config
        self.model_dir = Path(model_dir)
        self.bench_root = Path(bench_root)
        self.topology = topology or TopologySpec.a100_default(config.num_gpus, config.gpus_per_node)
        self._host: LocalNodeHost | None = None

    def start(self, on_ack: AckCallback, on_fault: FaultCallback | None = None) -> dict[str, Any]:
        uid = _generate_nccl_uid() if self.config.num_gpus >= 2 else None
        self._host = LocalNodeHost(
            node_rank=0,
            gpus_per_node=self.config.num_gpus,
            config=self.config,
            topology=self.topology,
            model_dir=self.model_dir,
            bench_root=self.bench_root,
            backend="mp_gpu",
            on_ack=on_ack,
            on_fault=on_fault,
        )
        try:
            self._host.prepare_until_mesh()
            ready = self._host.finalize_mesh_and_start(uid_bytes=uid)
        except BaseException:
            self.shutdown()
            raise
        return {
            "num_gpus": self.config.num_gpus,
            "num_nodes": 1,
            "gpus_per_node": self.config.num_gpus,
            "policy": self.config.name,
            **ready,
        }

    def send(self, rank: int, payload: dict[str, Any]) -> None:
        assert self._host is not None
        self._host.send(rank, payload)

    def shutdown(self) -> None:
        if self._host is not None:
            self._host.shutdown()
            self._host = None


# ==================== Adapter 3: MultiNodeTcpFleet ====================


class MultinodeHub:
    """Persistent TCP coordinator hub on Node 0 managing remote daemons (`node_rank = 1..N-1`)."""

    def __init__(
        self,
        *,
        num_nodes: int,
        gpus_per_node: int,
        bind_host: str = "0.0.0.0",
        port: int = 29521,
        advertise_host: str = "127.0.0.1",
        backend: str = "mp_gpu",
        connect_timeout_s: float = 240.0,
        worker_factory: WorkerFactory | None = None,
    ) -> None:
        self.num_nodes = max(1, int(num_nodes))
        self.gpus_per_node = max(1, int(gpus_per_node))
        self.world_size = self.num_nodes * self.gpus_per_node
        self.bind_host = str(bind_host)
        self.advertise_host = str(advertise_host)
        self.backend = str(backend)
        self.connect_timeout_s = float(connect_timeout_s)
        self.worker_factory = worker_factory

        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind((self.bind_host, int(port)))
        self.bound_port = int(self._srv.getsockname()[1])
        self._srv.listen(max(4, self.num_nodes * 2))

        self._remote_channels: dict[int, _FramedJsonChannel] = {}
        self._ctrl_queues: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._cb_lock = threading.Lock()
        self._on_ack: AckCallback | None = None
        self._on_fault: FaultCallback | None = None
        self._connected = False
        self._closed = False

    def wait_for_remote_nodes(self) -> None:
        if self._connected or self.num_nodes <= 1:
            self._connected = True
            return
        deadline = time.monotonic() + self.connect_timeout_s
        while len(self._remote_channels) < (self.num_nodes - 1):
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError(f"timed out waiting for remote nodes; got {sorted(self._remote_channels)}")
            self._srv.settimeout(max(0.05, rem))
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            ch = _FramedJsonChannel(conn, timeout_s=max(0.05, deadline - time.monotonic()))
            try:
                hello = ch.recv_json()
                nr = int(hello["node_rank"])
            except Exception:
                ch.close()
                continue
            if hello.get("op") != "HELLO_NODE" or nr < 1 or nr >= self.num_nodes or nr in self._remote_channels:
                ch.close()
                continue
            ch.set_timeout(None)
            self._remote_channels[nr] = ch
            self._ctrl_queues[nr] = queue.Queue()
            threading.Thread(
                target=self._reader_loop, args=(nr, ch), name=f"cf-hub-n{nr}", daemon=True
            ).start()
        self._connected = True

    def _reader_loop(self, node_rank: int, ch: _FramedJsonChannel) -> None:
        while not self._closed:
            try:
                msg = ch.recv_json()
            except (ConnectionError, OSError) as exc:
                if not self._closed:
                    reason = f"remote TCP connection lost on node {node_rank}: {exc}"
                    self._ctrl_queues[node_rank].put({"op": "NODE_ERROR", "error": reason})
                    with self._cb_lock:
                        cb = self._on_fault
                    if cb is not None:
                        cb(list(range(node_rank * self.gpus_per_node, (node_rank + 1) * self.gpus_per_node)), reason)
                break
            op = msg.get("op")
            if op == "WORKER_ACK":
                with self._cb_lock:
                    cb = self._on_ack
                if cb is not None:
                    cb(msg["ack"])
            elif op == "WORKER_FAULT":
                with self._cb_lock:
                    fcb = self._on_fault
                if fcb is not None:
                    fcb([int(r) for r in (msg.get("ranks") or ())], str(msg.get("error", "worker fault")))
            else:
                self._ctrl_queues[node_rank].put(msg)

    def set_callbacks(self, on_ack: AckCallback | None, on_fault: FaultCallback | None) -> None:
        with self._cb_lock:
            self._on_ack = on_ack
            self._on_fault = on_fault

    def send_remote(self, node_rank: int, msg: Mapping[str, Any]) -> None:
        self._remote_channels[int(node_rank)].send_json(msg)

    def recv_ctrl(self, node_rank: int, expected_op: str, timeout_s: float = 900.0) -> dict[str, Any]:
        msg = self._ctrl_queues[int(node_rank)].get(timeout=float(timeout_s))
        if msg.get("op") == "NODE_ERROR":
            raise RuntimeError(f"remote node {node_rank} error: {msg.get('error')}")
        if msg.get("op") != expected_op:
            raise RuntimeError(f"remote node {node_rank} expected {expected_op}, got {msg}")
        return msg

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for ch in list(self._remote_channels.values()):
            try:
                ch.send_json({"op": "EXIT_DAEMON"})
            except Exception:
                pass
            ch.close()
        self._remote_channels.clear()
        try:
            self._srv.close()
        except OSError:
            pass


class MultiNodeTcpFleet:
    """Distributed `WorkerFleet` spanning `num_nodes x gpus_per_node` over TCP + NCCL/TCP mesh."""

    def __init__(
        self,
        config: ClusterConfig,
        *,
        hub: MultinodeHub,
        model_dir: Path | None = None,
        bench_root: Path | None = None,
        topology: TopologySpec | None = None,
    ) -> None:
        if config.num_gpus != hub.world_size:
            raise ValueError(f"config.num_gpus={config.num_gpus} != hub.world_size={hub.world_size}")
        self.config = config
        self.hub = hub
        self.model_dir = Path(model_dir) if model_dir is not None else Path(".")
        self.bench_root = Path(bench_root) if bench_root is not None else Path(".")
        self.topology = topology or TopologySpec.a100_default(config.num_gpus, hub.gpus_per_node)
        self._local_host: LocalNodeHost | None = None
        self._started = False

    def start(self, on_ack: AckCallback, on_fault: FaultCallback | None = None) -> dict[str, Any]:
        self.hub.wait_for_remote_nodes()
        self.hub.set_callbacks(on_ack, on_fault)

        start_msg = {
            "op": "START_FLEET",
            "config": self.config.to_dict(),
            "topology": self.topology.to_dict(),
            "model_dir": str(self.model_dir),
            "bench_root": str(self.bench_root),
            "gpus_per_node": self.hub.gpus_per_node,
            "backend": self.hub.backend,
        }
        try:
            for nr in range(1, self.hub.num_nodes):
                self.hub.send_remote(nr, start_msg)

            self._local_host = LocalNodeHost(
                node_rank=0,
                gpus_per_node=self.hub.gpus_per_node,
                config=self.config,
                topology=self.topology,
                model_dir=self.model_dir,
                bench_root=self.bench_root,
                backend=self.hub.backend,
                on_ack=on_ack,
                on_fault=on_fault,
                advertise_host=self.hub.advertise_host,
                worker_factory=self.hub.worker_factory,
            )
            merged_tcp = dict(self._local_host.prepare_until_mesh().get("tcp_endpoints") or {})
            for nr in range(1, self.hub.num_nodes):
                merged_tcp.update(self.hub.recv_ctrl(nr, "NODE_READY_FOR_MESH").get("tcp_endpoints") or {})

            uid_bytes = _generate_nccl_uid() if (self.hub.backend == "mp_gpu" and self.config.num_gpus >= 2) else None
            init_msg = {
                "op": "INIT_MESH",
                "uid_hex": uid_bytes.hex() if uid_bytes is not None else None,
                "tcp_directory": merged_tcp,
            }
            for nr in range(1, self.hub.num_nodes):
                self.hub.send_remote(nr, init_msg)

            local_ready = self._local_host.finalize_mesh_and_start(uid_bytes=uid_bytes, tcp_directory=merged_tcp)
            merged_workers = {int(r): info for r, info in (local_ready.get("workers") or {}).items()}
            max_shmem = float(local_ready.get("host_shmem_delta_gib", 0.0))
            for nr in range(1, self.hub.num_nodes):
                rem_ready = self.hub.recv_ctrl(nr, "NODE_WORKERS_READY")
                merged_workers.update({int(r): info for r, info in (rem_ready.get("workers") or {}).items()})
                max_shmem = max(max_shmem, float(rem_ready.get("host_shmem_delta_gib", 0.0)))

            self._started = True
            return {
                "num_gpus": self.config.num_gpus,
                "num_nodes": self.hub.num_nodes,
                "gpus_per_node": self.hub.gpus_per_node,
                "policy": self.config.name,
                "host_shmem_delta_gib": max_shmem,
                "workers": {r: merged_workers[r] for r in sorted(merged_workers)},
            }
        except BaseException:
            self.shutdown()
            raise

    def send(self, rank: int, payload: dict[str, Any]) -> None:
        r = int(rank)
        node = r // self.hub.gpus_per_node
        if node == 0:
            assert self._local_host is not None
            self._local_host.send(r, payload)
        else:
            self.hub.send_remote(node, {"op": "WORKER_CMD", "rank": r, "payload": payload})

    def shutdown(self) -> None:
        if not self._started and self._local_host is None:
            return
        for nr in range(1, self.hub.num_nodes):
            try:
                self.hub.send_remote(nr, {"op": "STOP_FLEET"})
            except Exception:
                pass
        if self._local_host is not None:
            try:
                self._local_host.shutdown()
            finally:
                self._local_host = None
        for nr in range(1, self.hub.num_nodes):
            try:
                self.hub.recv_ctrl(nr, "STOP_FLEET_DONE", timeout_s=30.0)
            except Exception:
                pass
        self.hub.set_callbacks(None, None)
        self._started = False


def run_worker_daemon(
    *,
    master_addr: str,
    port: int,
    node_rank: int,
    num_nodes: int,
    gpus_per_node: int = 8,
    advertise_host: str | None = None,
    connect_timeout_s: float = 240.0,
    worker_factory: WorkerFactory | None = None,
) -> dict[str, Any]:
    """Remote node daemon (`node_rank >= 1`) serving sequential `MultiNodeTcpFleet` sessions."""
    if int(node_rank) < 1:
        raise ValueError("run_worker_daemon expects node_rank >= 1")
    deadline, sock, last_err = time.monotonic() + float(connect_timeout_s), None, None
    while time.monotonic() < deadline:
        try:
            sock = socket.create_connection((str(master_addr), int(port)), timeout=5.0)
            break
        except OSError as exc:
            last_err = exc
            time.sleep(0.25)
    if sock is None:
        raise TimeoutError(f"node_rank {node_rank} could not connect to {master_addr}:{port}: {last_err}")

    adv_host = advertise_host or str(sock.getsockname()[0]) or "127.0.0.1"
    ch = _FramedJsonChannel(sock)
    ch.send_json({"op": "HELLO_NODE", "node_rank": int(node_rank), "num_nodes": int(num_nodes), "host": adv_host})

    host_rt: LocalNodeHost | None = None
    fleets_served = 0

    def _safe_send(payload: Mapping[str, Any]) -> None:
        try:
            ch.send_json(payload)
        except Exception:
            pass

    try:
        while True:
            try:
                msg = ch.recv_json()
            except (ConnectionError, OSError):
                break
            op = msg.get("op")
            if op == "EXIT_DAEMON":
                break
            try:
                if op == "START_FLEET":
                    if host_rt is not None:
                        host_rt.shutdown()
                    host_rt = LocalNodeHost(
                        node_rank=int(node_rank),
                        gpus_per_node=int(msg.get("gpus_per_node", gpus_per_node)),
                        config=ClusterConfig.from_dict(msg["config"]),
                        topology=TopologySpec.from_dict(msg["topology"]),
                        model_dir=Path(str(msg["model_dir"])),
                        bench_root=Path(str(msg["bench_root"])),
                        backend=str(msg.get("backend", "mp_gpu")),
                        on_ack=lambda ack: _safe_send({"op": "WORKER_ACK", "ack": ack}),
                        on_fault=lambda ranks, err: _safe_send(
                            {"op": "WORKER_FAULT", "node_rank": int(node_rank), "ranks": ranks, "error": err}
                        ),
                        advertise_host=adv_host,
                        worker_factory=worker_factory,
                    )
                    ch.send_json({"op": "NODE_READY_FOR_MESH", **host_rt.prepare_until_mesh()})
                elif op == "INIT_MESH":
                    assert host_rt is not None
                    uid_hex = msg.get("uid_hex")
                    ready = host_rt.finalize_mesh_and_start(
                        uid_bytes=bytes.fromhex(uid_hex) if uid_hex else None,
                        tcp_directory=msg.get("tcp_directory"),
                    )
                    fleets_served += 1
                    ch.send_json({"op": "NODE_WORKERS_READY", **ready})
                elif op == "WORKER_CMD":
                    assert host_rt is not None
                    host_rt.send(int(msg["rank"]), msg["payload"])
                elif op == "STOP_FLEET":
                    if host_rt is not None:
                        host_rt.shutdown()
                        host_rt = None
                    ch.send_json({"op": "STOP_FLEET_DONE", "node_rank": int(node_rank)})
            except Exception as exc:
                _safe_send({"op": "NODE_ERROR", "error": f"{type(exc).__name__}: {exc}"})
    finally:
        if host_rt is not None:
            host_rt.shutdown()
        ch.close()
    return {"status": "ok", "node_rank": int(node_rank), "fleets_served": fleets_served}
