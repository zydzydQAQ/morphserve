"""Standalone multi-node TCP RPC pool for strictly isolated baselines (`baselines/`).

Enables faithful 2x8 (16-GPU) multi-node evaluation for standalone baselines
(`mono_kvswap`, `prism`, `tetriserve`, `static_fission_kvswap`) with ZERO imports from
Crossfade's engine (`crossfade.fleet`, `crossfade.orchestrator`, `crossfade.runtime.*`).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
import json
import multiprocessing as mp
import os
import queue
import socket
import struct
import threading
import time
import traceback
from typing import Any

from crossfade.telemetry import read_shmem_kib

from .cluster_harness import resolve_cuda_visible_slot

_HDR_STRUCT = struct.Struct("!Q")


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv(n - got)
        if not chunk:
            raise ConnectionError("peer closed TCP stream")
        view[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


class _JsonTcpChannel:
    """Length-prefixed UTF-8 JSON framing over TCP with thread-safe writes."""

    def __init__(self, sock: socket.socket, *, timeout_s: float | None = None) -> None:
        self._sock = sock
        try:
            self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        if timeout_s is not None:
            self._sock.settimeout(float(timeout_s))
        self._send_lock = threading.Lock()
        self._closed = False

    def set_timeout(self, timeout_s: float | None) -> None:
        self._sock.settimeout(None if timeout_s is None else float(timeout_s))

    def send_json(self, obj: Mapping[str, Any]) -> None:
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        frame = _HDR_STRUCT.pack(len(raw)) + raw
        with self._send_lock:
            self._sock.sendall(frame)

    def recv_json(self) -> dict[str, Any]:
        hdr = _recv_exact(self._sock, _HDR_STRUCT.size)
        (length,) = _HDR_STRUCT.unpack(hdr)
        if length == 0:
            return {}
        data = _recv_exact(self._sock, length)
        return dict(json.loads(data.decode("utf-8")))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass


def _resolve_worker_fn(worker_kind: str) -> Callable[..., None]:
    kind = str(worker_kind).strip().lower()
    if kind == "monolithic":
        from ..monolithic.driver import _monolithic_worker_main

        return _monolithic_worker_main
    if kind == "prism":
        from ..prism.driver import _prism_worker_main

        return _prism_worker_main
    if kind == "static_fission":
        from ..static_fission.driver import _static_fission_worker_main

        return _static_fission_worker_main
    if kind == "tetriserve":
        from ..tetriserve.driver import _tetriserve_worker_main

        return _tetriserve_worker_main
    raise ValueError(f"unsupported baseline worker_kind={worker_kind!r}")


class BaselineMultinodeHub:
    """Persistent TCP hub on Node 0 managing remote baseline daemons (`node_rank = 1..N-1`)."""

    def __init__(
        self,
        *,
        num_nodes: int,
        gpus_per_node: int,
        bind_host: str = "0.0.0.0",
        port: int = 29525,
        advertise_host: str = "127.0.0.1",
        connect_timeout_s: float = 300.0,
    ) -> None:
        self.num_nodes = max(1, int(num_nodes))
        self.gpus_per_node = max(1, int(gpus_per_node))
        self.world_size = self.num_nodes * self.gpus_per_node
        self.bind_host = str(bind_host)
        self.advertise_host = str(advertise_host)
        self.connect_timeout_s = float(connect_timeout_s)

        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind((self.bind_host, int(port)))
        self.bound_port = int(self._srv.getsockname()[1])
        self._srv.listen(max(4, self.num_nodes * 2))

        self._remote_channels: dict[int, _JsonTcpChannel] = {}
        self._ctrl_queues: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._cb_lock = threading.Lock()
        self._on_ack: Callable[[dict[str, Any]], None] | None = None
        self._on_fault: Callable[[list[int], str], None] | None = None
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
                raise TimeoutError(
                    f"BaselineMultinodeHub timed out waiting for remote nodes; got {sorted(self._remote_channels)}"
                )
            self._srv.settimeout(max(0.05, rem))
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            ch = _JsonTcpChannel(conn, timeout_s=max(0.05, deadline - time.monotonic()))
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
                target=self._reader_loop, args=(nr, ch), name=f"bl-hub-n{nr}", daemon=True
            ).start()
        self._connected = True

    def _reader_loop(self, node_rank: int, ch: _JsonTcpChannel) -> None:
        while not self._closed:
            try:
                msg = ch.recv_json()
            except (ConnectionError, OSError) as exc:
                if not self._closed:
                    reason = f"baseline remote TCP connection lost on node {node_rank}: {exc}"
                    self._ctrl_queues[node_rank].put({"op": "NODE_ERROR", "error": reason})
                    with self._cb_lock:
                        cb = self._on_fault
                        ack_cb = self._on_ack
                    ranks = list(range(node_rank * self.gpus_per_node, (node_rank + 1) * self.gpus_per_node))
                    if ack_cb is not None:
                        ack_cb({"op": "FATAL", "rank": ranks[0], "error": reason})
                    if cb is not None:
                        cb(ranks, reason)
                break
            op = msg.get("op")
            if op == "WORKER_ACK":
                with self._cb_lock:
                    ack_cb = self._on_ack
                if ack_cb is not None:
                    ack_cb(msg["ack"])
            elif op == "WORKER_FAULT":
                with self._cb_lock:
                    fault_cb = self._on_fault
                    ack_cb = self._on_ack
                ranks = [int(r) for r in (msg.get("ranks") or ())]
                err = str(msg.get("error", "worker fault"))
                if ack_cb is not None:
                    ack_cb({"op": "FATAL", "rank": ranks[0] if ranks else -1, "error": err})
                if fault_cb is not None:
                    fault_cb(ranks, err)
            elif op == "NODE_ERROR":
                self._ctrl_queues[node_rank].put(msg)
                with self._cb_lock:
                    ack_cb = self._on_ack
                if ack_cb is not None:
                    ack_cb({
                        "op": "FATAL",
                        "rank": node_rank * self.gpus_per_node,
                        "error": str(msg.get("error", "remote node error")),
                    })
            else:
                self._ctrl_queues[node_rank].put(msg)

    def set_callbacks(
        self,
        on_ack: Callable[[dict[str, Any]], None] | None,
        on_fault: Callable[[list[int], str], None] | None,
    ) -> None:
        with self._cb_lock:
            self._on_ack = on_ack
            self._on_fault = on_fault

    def send_remote(self, node_rank: int, msg: Mapping[str, Any]) -> None:
        self._remote_channels[int(node_rank)].send_json(msg)

    def recv_ctrl(self, node_rank: int, expected_op: str, timeout_s: float = 900.0) -> dict[str, Any]:
        msg = self._ctrl_queues[int(node_rank)].get(timeout=float(timeout_s))
        if msg.get("op") == "NODE_ERROR":
            raise RuntimeError(f"baseline remote node {node_rank} error: {msg.get('error')}")
        if msg.get("op") != expected_op:
            raise RuntimeError(f"baseline remote node {node_rank} expected {expected_op}, got {msg}")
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


class _LocalBaselineNodeRuntime:
    """Hosts `gpus_per_node` local GPU (or thread) baseline workers for one node."""

    def __init__(
        self,
        *,
        node_rank: int,
        gpus_per_node: int,
        worker_kind: str,
        worker_kwargs: dict[str, Any],
        dual_queue: bool = False,
        in_memory: bool = False,
        on_ack: Callable[[dict[str, Any]], None],
        on_fault: Callable[[list[int], str], None],
    ) -> None:
        self.node_rank = int(node_rank)
        self.gpus_per_node = int(gpus_per_node)
        self.worker_kind = str(worker_kind)
        self.worker_kwargs = dict(worker_kwargs)
        self.dual_queue = bool(dual_queue)
        self.in_memory = bool(in_memory)
        self._on_ack = on_ack
        self._on_fault = on_fault

        self._cmd_qs: dict[int, Any] = {}
        self._ar_qs: dict[int, Any] = {}
        self._ack_q: Any = None
        self._procs: dict[int, Any] = {}
        self._threads: dict[int, threading.Thread] = {}
        self._ack_thread: threading.Thread | None = None
        self._stop_ev = threading.Event()
        self._shmem_before_kib = read_shmem_kib()
        self.host_shmem_delta_gib: float = 0.0

    def start(self) -> None:
        worker_fn = _resolve_worker_fn(self.worker_kind)
        rank_base = self.node_rank * self.gpus_per_node

        if self.in_memory:
            self._ack_q = queue.Queue()
            for local_slot in range(self.gpus_per_node):
                r = rank_base + local_slot
                cq: queue.Queue[dict[str, Any]] = queue.Queue()
                self._cmd_qs[r] = cq
                if self.dual_queue:
                    aq: queue.Queue[dict[str, Any]] = queue.Queue()
                    self._ar_qs[r] = aq
                    args: tuple[Any, ...] = (r, cq, aq, self._ack_q, self.worker_kwargs)
                else:
                    args = (r, cq, self._ack_q, self.worker_kwargs)
                th = threading.Thread(
                    target=worker_fn,
                    args=args,
                    name=f"bl-n{self.node_rank}-mem-r{r}",
                    daemon=True,
                )
                th.start()
                self._threads[r] = th
        else:
            ctx = mp.get_context("spawn")
            self._ack_q = ctx.Queue()
            parent_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            for local_slot in range(self.gpus_per_node):
                r = rank_base + local_slot
                cq = ctx.Queue()
                self._cmd_qs[r] = cq
                if self.dual_queue:
                    aq = ctx.Queue()
                    self._ar_qs[r] = aq
                    args = (r, cq, aq, self._ack_q, self.worker_kwargs)
                else:
                    args = (r, cq, self._ack_q, self.worker_kwargs)
                prev_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
                try:
                    if parent_vis:
                        os.environ["CUDA_VISIBLE_DEVICES"] = resolve_cuda_visible_slot(parent_vis, local_slot)
                    else:
                        os.environ["CUDA_VISIBLE_DEVICES"] = str(local_slot)
                    p = ctx.Process(
                        target=worker_fn,
                        args=args,
                        name=f"bl-n{self.node_rank}-gpu-r{r}",
                    )
                    p.start()
                    self._procs[r] = p
                finally:
                    if prev_vis is None:
                        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                    else:
                        os.environ["CUDA_VISIBLE_DEVICES"] = prev_vis

        def _pump() -> None:
            while not self._stop_ev.is_set():
                try:
                    msg = self._ack_q.get(timeout=0.05)
                except queue.Empty:
                    if not self.in_memory:
                        dead = [r for r, p in self._procs.items() if p.exitcode not in (None, 0)]
                        if dead:
                            self._on_fault(dead, f"baseline worker exited unexpectedly on node {self.node_rank} ranks {dead}")
                            break
                    continue
                self._on_ack(msg)

        self._ack_thread = threading.Thread(
            target=_pump, name=f"bl-n{self.node_rank}-ack-pump", daemon=True
        )
        self._ack_thread.start()

    def send(self, rank: int, payload: dict[str, Any], *, urgent_ar: bool = False) -> None:
        r = int(rank)
        if urgent_ar and r in self._ar_qs:
            self._ar_qs[r].put(payload)
        else:
            self._cmd_qs[r].put(payload)

    def snapshot_shmem_delta_gib(self) -> float:
        self.host_shmem_delta_gib = round(
            max(0.0, (read_shmem_kib() - self._shmem_before_kib) / float(1024**2)), 3
        )
        return self.host_shmem_delta_gib

    def shutdown(self) -> None:
        self._stop_ev.set()
        for cq in self._cmd_qs.values():
            try:
                cq.put({"op": "SHUTDOWN"})
            except Exception:
                pass
        for th in self._threads.values():
            th.join(timeout=5.0)
        for p in self._procs.values():
            p.join(timeout=15.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5.0)
        if self._ack_thread is not None:
            self._ack_thread.join(timeout=2.0)
        self._procs.clear()
        self._threads.clear()
        self._cmd_qs.clear()
        self._ar_qs.clear()


class DistributedBaselineRpcPool:
    """Drop-in multi-node replacement for `BaselineRpcPool` and `_TetriServeRpcPool`."""

    def __init__(
        self,
        hub: BaselineMultinodeHub,
        *,
        worker_kind: str,
        worker_kwargs: dict[str, Any],
        dual_queue: bool = False,
        in_memory: bool = False,
    ) -> None:
        self.hub = hub
        self.num_workers = hub.world_size
        self._worker_kind = str(worker_kind)
        self._worker_kwargs = dict(worker_kwargs)
        self._dual_queue = bool(dual_queue)
        self._in_memory = bool(in_memory)

        self._local: _LocalBaselineNodeRuntime | None = None
        self._ready_q: queue.Queue[dict[str, Any]] = queue.Queue()
        self._fut_lock = threading.Lock()
        self._pending: dict[str, tuple[int, asyncio.AbstractEventLoop, asyncio.Future[dict[str, Any]]]] = {}
        self._faulted: dict[int, str] = {}
        self._seq = 0
        self._started = False
        self.ready_info: dict[int, dict[str, Any]] = {}
        self.host_shmem_delta_gib: float = 0.0

    def next_cmd_id(self) -> str:
        self._seq += 1
        return f"blm_{self._seq}"

    def _handle_ack(self, msg: dict[str, Any]) -> None:
        op = msg.get("op")
        if op in ("READY", "FATAL"):
            self._ready_q.put(msg)
            if op == "FATAL":
                self._mark_fault([int(msg.get("rank", -1))], str(msg.get("error", "fatal")))
            return
        cid = msg.get("cmd_id")
        if cid is None:
            return
        with self._fut_lock:
            ent = self._pending.pop(str(cid), None)
        if ent is not None and not ent[1].is_closed():
            ent[1].call_soon_threadsafe(lambda f=ent[2], m=msg: None if f.done() else f.set_result(m))

    def _mark_fault(self, ranks: list[int], reason: str) -> None:
        dead = {int(r) for r in ranks}
        victims: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[dict[str, Any]]]] = []
        with self._fut_lock:
            for r in dead:
                self._faulted[r] = reason
            for k, (rk, lp, fut) in list(self._pending.items()):
                if rk in dead:
                    self._pending.pop(k, None)
                    victims.append((lp, fut))
        err = {"status": "error", "error": reason}
        for lp, fut in victims:
            if not lp.is_closed():
                lp.call_soon_threadsafe(lambda f=fut, m=err: None if f.done() else f.set_result(m))

    def start(self, *, ready_timeout_s: float = 900.0) -> dict[int, dict[str, Any]]:
        self.hub.wait_for_remote_nodes()
        self.hub.set_callbacks(self._handle_ack, self._mark_fault)

        # Strip non-JSON-serializable local-only kwargs (None in real multi-node runs).
        wire_kwargs = {k: v for k, v in self._worker_kwargs.items() if k not in ("pipeline_factory", "mem_bus")}
        start_msg = {
            "op": "START_POOL",
            "worker_kind": self._worker_kind,
            "worker_kwargs": wire_kwargs,
            "dual_queue": self._dual_queue,
            "in_memory": self._in_memory,
        }
        try:
            for nr in range(1, self.hub.num_nodes):
                self.hub.send_remote(nr, start_msg)

            self._local = _LocalBaselineNodeRuntime(
                node_rank=0,
                gpus_per_node=self.hub.gpus_per_node,
                worker_kind=self._worker_kind,
                worker_kwargs=self._worker_kwargs,
                dual_queue=self._dual_queue,
                in_memory=self._in_memory,
                on_ack=self._handle_ack,
                on_fault=self._mark_fault,
            )
            self._local.start()

            deadline = time.monotonic() + float(ready_timeout_s)
            while len(self.ready_info) < self.num_workers:
                rem = max(0.1, deadline - time.monotonic())
                msg = self._ready_q.get(timeout=rem)
                if msg.get("op") == "FATAL":
                    raise RuntimeError(
                        f"baseline worker rank={msg.get('rank')} fatal: {msg.get('error')}\n{msg.get('traceback', '')}"
                    )
                if msg.get("op") == "READY":
                    self.ready_info[int(msg["rank"])] = msg

            self.host_shmem_delta_gib = self._local.snapshot_shmem_delta_gib()
            self._started = True
            return self.ready_info
        except BaseException:
            self.shutdown()
            raise

    def send_nowait(self, rank: int, payload: dict[str, Any], *, urgent_ar: bool = False) -> None:
        r = int(rank)
        node = r // self.hub.gpus_per_node
        if node == 0:
            assert self._local is not None
            self._local.send(r, payload, urgent_ar=urgent_ar)
        else:
            self.hub.send_remote(
                node,
                {"op": "WORKER_CMD", "rank": r, "urgent_ar": bool(urgent_ar), "payload": payload},
            )

    async def rpc(
        self,
        rank: int,
        payload: dict[str, Any],
        *,
        urgent_ar: bool = False,
        timeout_s: float = 600.0,
    ) -> dict[str, Any]:
        with self._fut_lock:
            if int(rank) in self._faulted:
                return {"status": "error", "error": self._faulted[int(rank)]}
        cid = str(payload.get("cmd_id") or self.next_cmd_id())
        payload = {**payload, "cmd_id": cid}
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        with self._fut_lock:
            self._pending[cid] = (int(rank), loop, fut)
        try:
            self.send_nowait(int(rank), payload, urgent_ar=urgent_ar)
            return await asyncio.wait_for(fut, timeout=timeout_s)
        except asyncio.TimeoutError:
            with self._fut_lock:
                self._pending.pop(cid, None)
            return {"status": "error", "error": f"RPC timeout on rank {rank} op={payload.get('op')}"}
        except BaseException:
            with self._fut_lock:
                self._pending.pop(cid, None)
            raise

    def shutdown(self) -> None:
        if not self._started and self._local is None:
            return
        for nr in range(1, self.hub.num_nodes):
            try:
                self.hub.send_remote(nr, {"op": "STOP_POOL"})
            except Exception:
                pass
        if self._local is not None:
            try:
                self._local.shutdown()
            finally:
                self._local = None
        for nr in range(1, self.hub.num_nodes):
            try:
                self.hub.recv_ctrl(nr, "STOP_POOL_DONE", timeout_s=60.0)
            except Exception:
                pass
        self.hub.set_callbacks(None, None)
        self._started = False


def run_baseline_worker_daemon(
    *,
    master_addr: str,
    port: int,
    node_rank: int,
    num_nodes: int,
    gpus_per_node: int = 8,
    connect_timeout_s: float = 300.0,
    pipeline_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Remote node daemon (`node_rank >= 1`) serving sequential baseline pools over TCP."""
    if int(node_rank) < 1:
        raise ValueError("run_baseline_worker_daemon expects node_rank >= 1")
    deadline = time.monotonic() + float(connect_timeout_s)
    sock: socket.socket | None = None
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            sock = socket.create_connection((str(master_addr), int(port)), timeout=5.0)
            break
        except OSError as exc:
            last_err = exc
            time.sleep(0.25)
    if sock is None:
        raise TimeoutError(
            f"baseline worker daemon node_rank={node_rank} could not connect to {master_addr}:{port}: {last_err}"
        )

    ch = _JsonTcpChannel(sock)
    ch.send_json({"op": "HELLO_NODE", "node_rank": int(node_rank), "num_nodes": int(num_nodes)})

    local_rt: _LocalBaselineNodeRuntime | None = None
    pools_served = 0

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
                if op == "START_POOL":
                    if local_rt is not None:
                        local_rt.shutdown()
                    w_kw = dict(msg.get("worker_kwargs") or {})
                    if pipeline_factory is not None:
                        w_kw["pipeline_factory"] = pipeline_factory
                    local_rt = _LocalBaselineNodeRuntime(
                        node_rank=int(node_rank),
                        gpus_per_node=int(gpus_per_node),
                        worker_kind=str(msg["worker_kind"]),
                        worker_kwargs=w_kw,
                        dual_queue=bool(msg.get("dual_queue", False)),
                        in_memory=bool(msg.get("in_memory", False)),
                        on_ack=lambda ack: _safe_send({"op": "WORKER_ACK", "ack": ack}),
                        on_fault=lambda ranks, err: _safe_send(
                            {"op": "WORKER_FAULT", "node_rank": int(node_rank), "ranks": ranks, "error": err}
                        ),
                    )
                    local_rt.start()
                    pools_served += 1
                elif op == "WORKER_CMD":
                    assert local_rt is not None
                    payload = dict(msg["payload"])
                    # Replace node-0 monotonic enqueue timestamp with local monotonic clock
                    # so remote TetriServe step-boundary TTFT has zero cross-node clock skew.
                    if payload.get("enq_s") is not None:
                        payload["enq_s"] = time.perf_counter()
                    local_rt.send(
                        int(msg["rank"]),
                        payload,
                        urgent_ar=bool(msg.get("urgent_ar", False)),
                    )
                elif op == "STOP_POOL":
                    if local_rt is not None:
                        local_rt.shutdown()
                        local_rt = None
                    ch.send_json({"op": "STOP_POOL_DONE", "node_rank": int(node_rank)})
            except Exception as exc:
                _safe_send(
                    {
                        "op": "NODE_ERROR",
                        "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-800:]}",
                    }
                )
    finally:
        if local_rt is not None:
            local_rt.shutdown()
        ch.close()

    return {"status": "ok", "node_rank": int(node_rank), "pools_served": pools_served}
