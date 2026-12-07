"""Distributed TCP Coordinator + Multi-Node `WorkerFleet` (`2x8 = 16` GPUs or N-node TCP synthetic)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import socket
import struct
import threading
import time
import traceback
from typing import Any, Callable, Mapping

from morphserve.models import CPTGModelAdapter
from morphserve.runtime.peer_transport import NcclPeerAdapter, TcpByteMesh, TcpPeerEndpoint

from .config import EnginePolicyConfig
from .worker_proc import LocalNodeWorkerHost
from .worker_runtime import WorkerFleet


def serialize_policy_config(policy: EnginePolicyConfig) -> dict[str, Any]:
    return policy.to_dict()


def deserialize_policy_config(data: Mapping[str, Any]) -> EnginePolicyConfig:
    return EnginePolicyConfig.from_dict(data)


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

    def __init__(self, sock: socket.socket) -> None:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(None)
        self.sock, self._write_lock, self._closed = sock, threading.Lock(), False

    def send_json(self, obj: Mapping[str, Any]) -> None:
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        pkt = struct.pack("!I", len(raw)) + raw
        with self._write_lock:
            if self._closed:
                raise ConnectionError("TCP JSON channel already closed")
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


class MultinodeCoordinatorHub:
    """Persistent TCP control hub on Node 0 managing remote worker daemons (`node_rank = 1 .. num_nodes-1`)."""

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
        adapter_factory: Callable[[int, EnginePolicyConfig], CPTGModelAdapter] | None = None,
    ) -> None:
        self.num_nodes, self.gpus_per_node = max(1, int(num_nodes)), max(1, int(gpus_per_node))
        self.world_size = self.num_nodes * self.gpus_per_node
        self.bind_host, self.advertise_host = str(bind_host), str(advertise_host)
        self.backend = "inproc_tcp" if str(backend) == "inproc_synthetic" else str(backend)
        self.connect_timeout_s, self.adapter_factory = float(connect_timeout_s), adapter_factory

        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind((self.bind_host, int(port)))
        self.bound_port = int(self._srv.getsockname()[1])
        self._srv.listen(max(4, self.num_nodes * 2))

        self._remote_channels: dict[int, _FramedJsonChannel] = {}
        self._ctrl_queues: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._reader_threads: list[threading.Thread] = []
        self._cb_lock = threading.Lock()
        self._active_on_ack: Callable[[dict[str, Any]], None] | None = None
        self._active_on_fault: Callable[[list[int], str], None] | None = None
        self._connected = self._closed = False

    def wait_for_remote_nodes(self) -> None:
        if self._connected or self.num_nodes <= 1:
            self._connected = True
            return
        deadline = time.monotonic() + self.connect_timeout_s
        while len(self._remote_channels) < (self.num_nodes - 1):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for remote nodes; got {sorted(self._remote_channels.keys())} of 1..{self.num_nodes - 1}")
            self._srv.settimeout(max(0.5, deadline - time.monotonic()))
            ch = _FramedJsonChannel(self._srv.accept()[0])
            hello = ch.recv_json()
            if hello.get("op") != "HELLO_NODE":
                ch.close()
                raise RuntimeError(f"expected HELLO_NODE, got {hello}")
            nr = int(hello["node_rank"])
            self._remote_channels[nr], self._ctrl_queues[nr] = ch, queue.Queue()
            th = threading.Thread(target=self._remote_reader_loop, args=(nr, ch), name=f"ms_hub_reader_n{nr}", daemon=True)
            th.start()
            self._reader_threads.append(th)
        self._connected = True

    def _remote_reader_loop(self, node_rank: int, ch: _FramedJsonChannel) -> None:
        while not self._closed:
            try:
                msg = ch.recv_json()
            except (ConnectionError, OSError) as exc:
                if not self._closed:
                    reason = f"remote TCP connection lost on node {node_rank}: {exc}"
                    self._ctrl_queues[node_rank].put({"op": "NODE_ERROR", "node_rank": node_rank, "error": reason})
                    with self._cb_lock:
                        fault_cb = self._active_on_fault
                    if fault_cb is not None:
                        fault_cb(list(range(node_rank * self.gpus_per_node, (node_rank + 1) * self.gpus_per_node)), reason)
                break
            op = msg.get("op")
            if op == "WORKER_ACK":
                with self._cb_lock:
                    cb = self._active_on_ack
                if cb is not None:
                    cb(msg["ack"])
            elif op == "WORKER_FAULT":
                with self._cb_lock:
                    fault_cb = self._active_on_fault
                if fault_cb is not None:
                    fault_cb([int(r) for r in (msg.get("ranks") or ())], str(msg.get("error", f"worker fault on node {node_rank}")))
            else:
                self._ctrl_queues[node_rank].put(msg)

    def set_ack_callback(self, on_ack: Callable[[dict[str, Any]], None] | None) -> None:
        with self._cb_lock:
            self._active_on_ack = on_ack

    def set_fault_callback(self, on_worker_fault: Callable[[list[int], str], None] | None) -> None:
        with self._cb_lock:
            self._active_on_fault = on_worker_fault

    def send_to_remote(self, node_rank: int, msg: Mapping[str, Any]) -> None:
        self._remote_channels[int(node_rank)].send_json(msg)

    def recv_ctrl_from_remote(self, node_rank: int, expected_op: str, timeout_s: float | None = None) -> dict[str, Any]:
        if timeout_s is None:
            raw = os.environ.get("MORPHSERVE_WORKER_INIT_TIMEOUT_S", "").strip()
            try:
                eff_timeout = max(60.0, float(raw)) if raw else 900.0
            except ValueError:
                eff_timeout = 900.0
        else:
            eff_timeout = float(timeout_s)
        msg = self._ctrl_queues[int(node_rank)].get(timeout=eff_timeout)
        if msg.get("op") == "NODE_ERROR":
            raise RuntimeError(f"remote node {node_rank} error: {msg.get('error')}\n{msg.get('traceback', '')}")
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


class TcpMultinodeWorkerFleet(WorkerFleet):
    """Distributed `WorkerFleet` spanning `num_nodes x gpus_per_node` over TCP + N-rank `NcclPeerAdapter`."""

    def __init__(self, policy: EnginePolicyConfig, model_dir: Path, bench_root: Path, *, hub: MultinodeCoordinatorHub) -> None:
        if policy.num_gpus != hub.world_size:
            raise ValueError(f"policy.num_gpus={policy.num_gpus} != hub.world_size={hub.world_size}")
        self.policy, self.model_dir, self.bench_root, self.hub = policy, Path(model_dir), Path(bench_root), hub
        self._local_host: LocalNodeWorkerHost | None = None
        self._started = False

    def start(self, on_ack: Callable[[dict[str, Any]], None], on_worker_fault: Callable[[list[int], str], None] | None = None) -> dict[str, Any]:
        self.hub.wait_for_remote_nodes()
        self.hub.set_ack_callback(on_ack)
        self.hub.set_fault_callback(on_worker_fault)

        start_msg = {
            "op": "START_FLEET", "policy": self.policy.to_dict(), "model_dir": str(self.model_dir),
            "bench_root": str(self.bench_root), "gpus_per_node": self.hub.gpus_per_node, "backend": self.hub.backend,
        }
        for nr in range(1, self.hub.num_nodes):
            self.hub.send_to_remote(nr, start_msg)

        self._local_host = LocalNodeWorkerHost(
            node_rank=0, gpus_per_node=self.hub.gpus_per_node, policy=self.policy,
            model_dir=self.model_dir, bench_root=self.bench_root, backend=self.hub.backend,
            on_ack=on_ack, on_worker_fault=on_worker_fault,
            advertise_host=self.hub.advertise_host, adapter_factory=self.hub.adapter_factory,
        )
        merged_tcp_dir = dict(self._local_host.prepare_until_mesh().get("tcp_endpoints") or {})
        for nr in range(1, self.hub.num_nodes):
            merged_tcp_dir.update(self.hub.recv_ctrl_from_remote(nr, "NODE_READY_FOR_MESH").get("tcp_endpoints") or {})

        uid_bytes = NcclPeerAdapter.generate_unique_id_bytes() if (self.hub.backend == "mp_gpu" and self.policy.num_gpus >= 2) else None
        init_msg = {"op": "INIT_MESH", "uid_hex": uid_bytes.hex() if uid_bytes is not None else None, "tcp_directory": merged_tcp_dir}
        for nr in range(1, self.hub.num_nodes):
            self.hub.send_to_remote(nr, init_msg)

        local_ready = self._local_host.finalize_mesh_and_start(uid_bytes=uid_bytes, tcp_directory=merged_tcp_dir)
        merged_workers = {int(r): info for r, info in (local_ready.get("workers") or {}).items()}
        max_shmem = float(local_ready.get("host_shmem_delta_gib", 0.0))
        for nr in range(1, self.hub.num_nodes):
            r_ready = self.hub.recv_ctrl_from_remote(nr, "NODE_WORKERS_READY")
            merged_workers.update({int(r): info for r, info in (r_ready.get("workers") or {}).items()})
            max_shmem = max(max_shmem, float(r_ready.get("host_shmem_delta_gib", 0.0)))

        self._started = True
        return {
            "num_gpus": self.policy.num_gpus, "num_nodes": self.hub.num_nodes, "gpus_per_node": self.hub.gpus_per_node,
            "policy": self.policy.policy_name, "host_shmem_delta_gib": max_shmem,
            "workers": {r: merged_workers[r] for r in sorted(merged_workers)},
        }

    def send(self, rank: int, payload: dict[str, Any]) -> None:
        r, target_node = int(rank), int(rank) // self.hub.gpus_per_node
        if target_node == 0:
            assert self._local_host is not None
            self._local_host.send(r, payload)
        else:
            self.hub.send_to_remote(target_node, {"op": "WORKER_CMD", "rank": r, "payload": payload})

    def shutdown(self) -> None:
        if not self._started:
            return
        for nr in range(1, self.hub.num_nodes):
            try:
                self.hub.send_to_remote(nr, {"op": "STOP_FLEET"})
            except Exception:
                pass
        if self._local_host is not None:
            self._local_host.shutdown()
            self._local_host = None
        for nr in range(1, self.hub.num_nodes):
            try:
                self.hub.recv_ctrl_from_remote(nr, "STOP_FLEET_DONE", timeout_s=60.0)
            except Exception:
                pass
        self.hub.set_ack_callback(None)
        self.hub.set_fault_callback(None)
        self._started = False


def run_multinode_worker_daemon(
    *,
    master_addr: str,
    port: int,
    node_rank: int,
    num_nodes: int,
    gpus_per_node: int = 8,
    advertise_host: str | None = None,
    connect_timeout_s: float = 240.0,
    adapter_factory: Callable[[int, EnginePolicyConfig], CPTGModelAdapter] | None = None,
) -> dict[str, Any]:
    """Entry point for remote worker nodes (`node_rank >= 1`) serving 1..K sequential `MorphServeClusterEngine` runs."""
    if int(node_rank) < 1:
        raise ValueError("run_multinode_worker_daemon expects node_rank >= 1")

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

    host_runtime: LocalNodeWorkerHost | None = None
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
                    if host_runtime is not None:
                        host_runtime.shutdown()
                    host_runtime = LocalNodeWorkerHost(
                        node_rank=int(node_rank), gpus_per_node=int(msg.get("gpus_per_node", gpus_per_node)),
                        policy=EnginePolicyConfig.from_dict(msg["policy"]),
                        model_dir=Path(str(msg["model_dir"])), bench_root=Path(str(msg["bench_root"])),
                        backend=str(msg.get("backend", "mp_gpu")),
                        on_ack=lambda ack: _safe_send({"op": "WORKER_ACK", "ack": ack}),
                        on_worker_fault=lambda ranks, err: _safe_send({"op": "WORKER_FAULT", "node_rank": int(node_rank), "ranks": [int(r) for r in ranks], "error": err}),
                        advertise_host=adv_host, adapter_factory=adapter_factory,
                    )
                    ch.send_json({"op": "NODE_READY_FOR_MESH", **host_runtime.prepare_until_mesh()})
                elif op == "INIT_MESH":
                    assert host_runtime is not None
                    uid_hex = msg.get("uid_hex")
                    ready = host_runtime.finalize_mesh_and_start(uid_bytes=bytes.fromhex(uid_hex) if uid_hex else None, tcp_directory=msg.get("tcp_directory"))
                    fleets_served += 1
                    ch.send_json({"op": "NODE_WORKERS_READY", **ready})
                elif op == "WORKER_CMD":
                    assert host_runtime is not None
                    host_runtime.send(int(msg["rank"]), msg["payload"])
                elif op == "STOP_FLEET":
                    if host_runtime is not None:
                        host_runtime.shutdown()
                        host_runtime = None
                    ch.send_json({"op": "STOP_FLEET_DONE", "node_rank": int(node_rank)})
                else:
                    ch.send_json({"op": "NODE_ERROR", "node_rank": int(node_rank), "error": f"unknown daemon op: {op}"})
            except BaseException as exc:
                ch.send_json({"op": "NODE_ERROR", "node_rank": int(node_rank), "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-1500:]})
    finally:
        if host_runtime is not None:
            host_runtime.shutdown()
        ch.close()
    return {"status": "ok", "node_rank": int(node_rank), "fleets_served": fleets_served}


__all__ = [
    "MultinodeCoordinatorHub",
    "TcpByteMesh",
    "TcpMultinodeWorkerFleet",
    "TcpPeerEndpoint",
    "deserialize_policy_config",
    "run_multinode_worker_daemon",
    "serialize_policy_config",
]
