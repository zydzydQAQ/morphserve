"""Unified `LocalNodeWorkerHost`, `_SingleNodeHostFleet`, `InProcessWorkerFleet`, `MpSpawnGpuWorkerFleet`, and worker bootstrap."""

from __future__ import annotations

import gc
import os
from pathlib import Path
import queue
import threading
import time
import traceback
from typing import Any, Callable, Mapping, Sequence

from morphserve.models import (
    CPTGModelAdapter,
    ModelBuildRequest,
    build_worker_adapter,
    resolve_use_unified_runtime,
)
from morphserve.router import ClusterTopologyProfile, HalfNodeH2DPacer, PcieHalfGroup, resolve_runtime_topology
from morphserve.runtime.peer_transport import InMemoryByteBus, NcclPeerAdapter, TcpPeerEndpoint
from morphserve.telemetry import read_shmem_kib
from morphserve.vmm import NumaMemfdMirror

from .config import EnginePolicyConfig
from .worker_runtime import (
    WorkerFleet,
    WorkerRuntime,
    adapter_kv_free_bytes,
    adapter_pt_free_bytes,
)

# Backwards-compatible private aliases imported by existing unit tests.
_adapter_kv_free_bytes = adapter_kv_free_bytes
_adapter_pt_free_bytes = adapter_pt_free_bytes


def _resolve_worker_cuda_visible_device(parent_vis: str, local_slot: int) -> str:
    """Select the single physical GPU entry for `local_slot` from parent `CUDA_VISIBLE_DEVICES`."""
    slot = max(0, int(local_slot))
    entries = [tok.strip() for tok in str(parent_vis or "").strip().split(",") if tok.strip()]
    if 0 <= slot < len(entries):
        return entries[slot]
    return entries[0] if len(entries) == 1 else str(slot)


def _build_local_pacer_topology(
    global_topo: ClusterTopologyProfile,
    global_rank: int,
    eff_gpn: int,
    dev_cnt: int,
) -> ClusterTopologyProfile:
    """Build a device-index-keyed topology mapping each local CUDA device on this node to its global PCIe half-group."""
    if int(dev_cnt) <= 1:
        grp = global_topo.half_group_of(int(global_rank))
        local_groups = [
            PcieHalfGroup(
                group_id=grp.group_id,
                numa_node=grp.numa_node,
                gpu_ids=(0,),
                aggregate_h2d_gbps=grp.aggregate_h2d_gbps,
                solo_h2d_gbps=grp.solo_h2d_gbps,
            )
        ]
        n_local = 1
    else:
        gpn = max(1, int(eff_gpn))
        node_start = (int(global_rank) // gpn) * gpn
        by_gid: dict[int, tuple[int, list[int], float, float]] = {}
        for gr in range(node_start, min(int(global_topo.num_gpus), node_start + gpn)):
            grp, ldev = global_topo.half_group_of(gr), gr % max(1, int(dev_cnt))
            entry = by_gid.get(grp.group_id)
            if entry is None:
                by_gid[grp.group_id] = (grp.numa_node, [ldev], grp.aggregate_h2d_gbps, grp.solo_h2d_gbps)
            elif ldev not in entry[1]:
                entry[1].append(ldev)
        local_groups = [
            PcieHalfGroup(
                group_id=gid,
                numa_node=numa,
                gpu_ids=tuple(sorted(devs)),
                aggregate_h2d_gbps=agg,
                solo_h2d_gbps=solo,
            )
            for gid, (numa, devs, agg, solo) in sorted(by_gid.items())
        ]
        n_local = max(1, max((max(g.gpu_ids) + 1 for g in local_groups if g.gpu_ids), default=1))
    gpu_name = global_topo.gpu_names[0] if global_topo.gpu_names else "NVIDIA A100-PCIE-40GB"
    return ClusterTopologyProfile(
        num_gpus=n_local,
        gpu_names=[gpu_name] * n_local,
        half_groups=local_groups,
        p2p_bw_gbps=[[0.0] * n_local for _ in range(n_local)],
        intra_half_p2p_cap_gbps=global_topo.intra_half_p2p_cap_gbps,
        cross_half_p2p_cap_gbps=global_topo.cross_half_p2p_cap_gbps,
        inter_node_p2p_cap_gbps=global_topo.inter_node_p2p_cap_gbps,
        gpus_per_node=n_local,
        intra_node_handoff_ms=global_topo.intra_node_handoff_ms,
        inter_node_handoff_ms=global_topo.inter_node_handoff_ms,
    )


def _instantiate_gpu_adapter(
    rank: int,
    policy: EnginePolicyConfig,
    model_dir: Path,
    bench_root: Path,
    numa_node: int,
    *,
    device_index: int | None = None,
    use_unified_runtime: bool | None = None,
) -> CPTGModelAdapter:
    req = ModelBuildRequest(
        rank=rank,
        policy=policy,
        model_dir=model_dir,
        bench_root=bench_root,
        numa_node=numa_node,
        device_index=device_index,
        use_unified_runtime=resolve_use_unified_runtime(use_unified_runtime),
    )
    return build_worker_adapter(req)


def _build_worker_ready_payload(
    rank: int,
    adapter: CPTGModelAdapter,
    *,
    op: str | None = None,
    resident_alpha: float | None = None,
    reserved_mib: float = 0.0,
    mirror_inode: int | None = None,
) -> dict[str, Any]:
    """Canonical worker-ready telemetry payload shared by `mp_gpu` and `inproc_*` worker paths."""
    payload: dict[str, Any] = {
        "rank": int(rank),
        "resident_alpha": float(adapter.resident_alpha()) if resident_alpha is None else float(resident_alpha),
        "kv_free_bytes": adapter_kv_free_bytes(adapter),
        "pt_free_bytes": adapter_pt_free_bytes(adapter),
        "reserved_mib": float(reserved_mib),
        "mirror_inode": mirror_inode,
        "supports_stream_transfer": (
            bool(adapter.supports_stream_transfer())
            if callable(getattr(adapter, "supports_stream_transfer", None))
            else False
        ),
    }
    if op is not None:
        payload["op"] = str(op)
    return payload


def should_use_lazy_host_mirror(
    policy: EnginePolicyConfig,
    *,
    lazy_host_mirror: bool | None = None,
) -> bool:
    """Defer 24.6 GiB host memfd mirror on native 40 GB (`allow_vmm_overflow=True`, `initial_alpha=1.0`)."""
    if not bool(getattr(policy, "use_expert_pager", False)):
        return False
    if lazy_host_mirror is not None:
        return bool(lazy_host_mirror)
    raw_env = os.environ.get("MORPHSERVE_LAZY_HOST_MIRROR", "").strip().lower()
    if raw_env in ("0", "false", "no", "off"):
        return False
    if raw_env in ("1", "true", "yes", "on"):
        return True
    explicit = getattr(policy, "lazy_host_mirror", None)
    if explicit is not None:
        return bool(explicit)
    if not bool(getattr(policy, "allow_vmm_overflow", True)):
        return False
    if (getattr(policy, "gpu_memory_quota_mib", None) or 0.0) > 0.0:
        return False
    raw_frac = getattr(policy, "gpu_memory_fraction", None)
    if raw_frac is not None and float(raw_frac) < 0.999:
        return False
    # If caller explicitly opted into 40 GB Arena-2 VAE eviction, keep shared NUMA mirror eager (2x vs 8x).
    if ((os.environ.get("MORPHSERVE_40GB_ARENA2_VAE") or "").strip().lower()) in ("1", "true", "yes"):
        return False
    if str(getattr(policy, "model_family", "")) == "synthetic":
        return False
    alphas = getattr(policy, "initial_alphas", None) or {}
    for r in range(max(1, int(getattr(policy, "num_gpus", 1)))):
        val = alphas.get(r, alphas.get(str(r), 1.0))
        if float(val) < 0.999:
            return False
    return True


def run_worker_process(
    rank: int,
    policy: EnginePolicyConfig,
    model_dir_str: str,
    bench_root_str: str,
    cmd_q: Any,
    ack_q: Any,
    gpus_per_node: int | None = None,
    use_unified_runtime: bool | None = None,
    topology_dict: Mapping[str, Any] | None = None,
    lazy_host_mirror: bool | None = None,
) -> None:
    """Entry point for each persistent GPU worker process managed by `LocalNodeWorkerHost`."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import torch

    has_cuda = torch.cuda.is_available()
    dev_cnt = max(1, torch.cuda.device_count()) if has_cuda else max(1, gpus_per_node or policy.num_gpus)
    eff_gpn = int(gpus_per_node) if gpus_per_node is not None else min(8, max(1, min(policy.num_gpus, dev_cnt)))
    local_dev = (0 if dev_cnt == 1 else (rank % dev_cnt)) if has_cuda else (rank % eff_gpn)
    if has_cuda:
        torch.cuda.set_device(local_dev)

    topo = (
        ClusterTopologyProfile.from_dict(topology_dict)
        if topology_dict is not None
        else resolve_runtime_topology(policy.num_gpus, gpus_per_node=eff_gpn)
    )
    grp = topo.half_group_of(rank)
    numa_node = grp.numa_node
    pacer = HalfNodeH2DPacer(topo, max_concurrent_per_half=1) if policy.use_h2d_pacer else None

    adapter: CPTGModelAdapter | None = None
    shared_mirror: NumaMemfdMirror | None = None
    mesh: NcclPeerAdapter | None = None
    stop_inbox = threading.Event()
    inbox_thread: threading.Thread | None = None

    try:
        adapter = _instantiate_gpu_adapter(
            rank=rank,
            policy=policy,
            model_dir=Path(model_dir_str),
            bench_root=Path(bench_root_str),
            numa_node=numa_node,
            device_index=local_dev,
            use_unified_runtime=use_unified_runtime,
        )

        lazy_mirror = should_use_lazy_host_mirror(policy, lazy_host_mirror=lazy_host_mirror)
        if policy.use_expert_pager and not lazy_mirror:
            if policy.use_shared_numa_mirror and len(grp.gpu_ids) >= 2:
                is_leader = rank == grp.gpu_ids[0]
                if is_leader:
                    shared_mirror = NumaMemfdMirror.create(
                        nbytes=adapter.total_mirror_bytes,
                        numa_node=numa_node,
                        name=f"ms_eng_{policy.model_family}_grp{grp.group_id}_{os.getpid()}",
                    )
                    adapter.attach_expert_mirror(shared_mirror, populate=True)
                    ack_q.put(
                        {
                            "op": "INIT_LEADER_MIRROR",
                            "rank": rank,
                            "group_id": grp.group_id,
                            "numa_node": numa_node,
                            "pid": os.getpid(),
                            "fd": shared_mirror.fd,
                            "nbytes": shared_mirror.nbytes,
                            "inode": shared_mirror.inode,
                        }
                    )
                else:
                    ack_q.put(
                        {
                            "op": "INIT_FOLLOWER_READY",
                            "rank": rank,
                            "group_id": grp.group_id,
                            "numa_node": numa_node,
                        }
                    )
                attach_msg = cmd_q.get()
                if attach_msg.get("op") != "ATTACH_SHARED_MIRROR":
                    raise RuntimeError(f"unexpected init message: {attach_msg}")
                if not is_leader:
                    info = attach_msg["leaders"].get(str(grp.group_id)) or attach_msg["leaders"][str(numa_node)]
                    shared_mirror = NumaMemfdMirror.attach_proc_fd(
                        leader_pid=int(info["pid"]),
                        leader_fd=int(info["fd"]),
                        nbytes=int(info["nbytes"]),
                        numa_node=numa_node,
                    )
                    adapter.attach_expert_mirror(shared_mirror, populate=False)
            else:
                adapter.attach_expert_mirror(None, populate=True)

        bind_info = adapter.bind_runtime_resources(pacer=pacer)
        ack_q.put({"op": "READY_FOR_NCCL", "rank": rank})
        nccl_msg = cmd_q.get()
        if nccl_msg.get("op") != "INIT_NCCL_MESH":
            raise RuntimeError(f"expected INIT_NCCL_MESH, got {nccl_msg}")
        if nccl_msg.get("uid_bytes") is not None and policy.num_gpus >= 2:
            mesh = NcclPeerAdapter(
                rank=rank,
                world_size=policy.num_gpus,
                uid_bytes=nccl_msg["uid_bytes"],
                device_index=local_dev,
            )

        adapter.warmup()
        st = adapter.memory_and_vmm_stats()
        runtime = WorkerRuntime(
            rank=rank,
            policy=policy,
            adapter=adapter,
            peer_mesh=mesh,
            ack_sink=ack_q.put,
            max_ar_batch_size=max(1, int(getattr(policy, "max_ar_batch_size", 8))),
        )

        def _inbox_pump() -> None:
            while not stop_inbox.is_set():
                try:
                    msg = cmd_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if msg is None:
                    continue
                runtime.enqueue_command(msg)
                if msg.get("op") == "SHUTDOWN":
                    break

        inbox_thread = threading.Thread(target=_inbox_pump, name=f"ms_inbox_r{rank}", daemon=True)
        inbox_thread.start()
        ack_q.put(
            _build_worker_ready_payload(
                rank,
                adapter,
                op="WORKER_READY",
                reserved_mib=st.get("peak_reserved_mib", bind_info.get("reserved_mib", 0.0)),
                mirror_inode=shared_mirror.inode if shared_mirror is not None else None,
            )
        )
        runtime.serve_forever()
    except Exception as exc:
        ack_q.put(
            {
                "op": "WORKER_FATAL",
                "rank": rank,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-1500:],
            }
        )
    finally:
        stop_inbox.set()
        if inbox_thread is not None:
            try:
                inbox_thread.join(timeout=1.0)
            except Exception:
                pass
        for obj in (mesh, adapter, shared_mirror, pacer):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        gc.collect()
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass
        if has_cuda:
            torch.cuda.empty_cache()


class LocalNodeWorkerHost:
    """Single canonical host managing `gpus_per_node` global ranks across `mp_gpu`, `inproc_mem`, and `inproc_tcp`."""

    def __init__(
        self,
        *,
        node_rank: int,
        gpus_per_node: int,
        policy: EnginePolicyConfig,
        model_dir: Path,
        bench_root: Path,
        backend: str,
        on_ack: Callable[[dict[str, Any]], None],
        on_worker_fault: Callable[[list[int], str], None] | None = None,
        advertise_host: str = "127.0.0.1",
        topology: ClusterTopologyProfile | None = None,
        adapter_factory: Callable[[int, EnginePolicyConfig], CPTGModelAdapter] | None = None,
        use_unified_runtime: bool | None = None,
        lazy_host_mirror: bool | None = None,
    ) -> None:
        self.node_rank, self.gpus_per_node = int(node_rank), int(gpus_per_node)
        self.rank_offset = self.node_rank * self.gpus_per_node
        self.global_ranks = tuple(range(self.rank_offset, self.rank_offset + self.gpus_per_node))
        self.policy, self.model_dir, self.bench_root = policy, Path(model_dir), Path(bench_root)
        self.backend = "inproc_tcp" if str(backend) == "inproc_synthetic" else str(backend)
        if self.backend not in ("mp_gpu", "inproc_mem", "inproc_tcp"):
            raise ValueError(f"unsupported LocalNodeWorkerHost backend: {backend!r}")
        self.on_ack, self.on_worker_fault, self.advertise_host = on_ack, on_worker_fault, str(advertise_host)
        self.topology = topology or resolve_runtime_topology(int(policy.num_gpus), gpus_per_node=self.gpus_per_node)
        self.adapter_factory = adapter_factory
        self.use_unified_runtime = resolve_use_unified_runtime(use_unified_runtime)
        self.lazy_host_mirror = lazy_host_mirror

        self._shmem_before_kib = 0
        self._mp_ctx: Any = None
        self._procs: dict[int, Any] = {}
        self._cmd_qs: dict[int, Any] = {}
        self._ack_q: Any = None
        self._ack_thread: threading.Thread | None = None
        self._stop_ack, self._shutting_down = threading.Event(), threading.Event()
        self._reported_dead_ranks: set[int] = set()
        self._fault_lock = threading.Lock()

        self._mem_bus: InMemoryByteBus | None = None
        self._tcp_endpoints: dict[int, TcpPeerEndpoint] = {}
        self._runtimes: dict[int, WorkerRuntime] = {}
        self._threads: list[threading.Thread] = []
        self._adapters: list[CPTGModelAdapter] = []
        self._shared_mirrors: dict[int, NumaMemfdMirror] = {}
        self._pacer: HalfNodeH2DPacer | None = None
        self._ready_by_rank: dict[int, dict[str, Any]] = {}

    def _emit_fault(self, ranks: list[int], reason: str) -> None:
        with self._fault_lock:
            fresh = [int(r) for r in ranks if int(r) not in self._reported_dead_ranks]
            self._reported_dead_ranks.update(fresh)
        if fresh and self.on_worker_fault is not None:
            self.on_worker_fault(fresh, reason)

    def check_worker_liveness(self) -> list[int]:
        if self._shutting_down.is_set() or not self._procs:
            return []
        with self._fault_lock:
            dead_info = [
                (gr, proc.exitcode)
                for gr, proc in sorted(self._procs.items())
                if gr not in self._reported_dead_ranks and not proc.is_alive()
            ]
        if not dead_info:
            return []
        dead_ranks = [gr for gr, _ in dead_info]
        detail = ", ".join(f"rank {gr} (exitcode={code})" for gr, code in dead_info)
        self._emit_fault(dead_ranks, f"node {self.node_rank} worker process exited unexpectedly: {detail}")
        return dead_ranks

    @staticmethod
    def _default_init_timeout_s() -> float:
        raw = os.environ.get("MORPHSERVE_WORKER_INIT_TIMEOUT_S", "").strip()
        if raw:
            try:
                return max(30.0, float(raw))
            except ValueError:
                pass
        return 900.0

    def _drain_local_mp_acks(
        self,
        expected_desc: str,
        timeout_s: float | None = None,
        *,
        expected_ranks: Sequence[int] | None = None,
        expected_ops: frozenset[str] | None = None,
        stashed_msgs: dict[int, dict[str, Any]] | None = None,
        pre_collected: Mapping[int, dict[str, Any]] | None = None,
    ) -> dict[int, dict[str, Any]]:
        target_ranks = set(int(r) for r in (self.global_ranks if expected_ranks is None else expected_ranks))
        collected: dict[int, dict[str, Any]] = {
            int(r): msg for r, msg in (pre_collected or {}).items() if int(r) in target_ranks
        }
        eff_timeout = self._default_init_timeout_s() if timeout_s is None else float(timeout_s)
        deadline = time.monotonic() + eff_timeout
        while len(collected) < len(target_ranks):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"node {self.node_rank} timed out waiting for {expected_desc}; got {sorted(collected.keys())} of {sorted(target_ranks)}"
                )
            try:
                msg = self._ack_q.get(timeout=min(2.0, max(0.1, deadline - time.monotonic())))
            except queue.Empty:
                for gr, proc in self._procs.items():
                    if gr in target_ranks and (not proc.is_alive()) and gr not in collected:
                        raise RuntimeError(
                            f"node {self.node_rank} worker global_rank {gr} exited prematurely (exitcode={proc.exitcode})"
                        )
                continue
            if msg.get("op") == "WORKER_FATAL":
                raise RuntimeError(
                    f"node {self.node_rank} worker {msg.get('rank')} fatal: {msg.get('error')}\n{msg.get('traceback', '')}"
                )
            rk = int(msg["rank"])
            op = str(msg.get("op", ""))
            if rk in target_ranks and (expected_ops is None or op in expected_ops):
                collected[rk] = msg
            elif stashed_msgs is not None:
                stashed_msgs[rk] = msg
            else:
                collected[rk] = msg
        return collected

    def _setup_inproc_mirror(self, adapter: CPTGModelAdapter, grp: PcieHalfGroup) -> int | None:
        if not self.policy.use_expert_pager or should_use_lazy_host_mirror(self.policy, lazy_host_mirror=self.lazy_host_mirror):
            return None
        if self.policy.use_shared_numa_mirror and len(grp.gpu_ids) >= 2:
            shared_m = self._shared_mirrors.get(grp.group_id)
            is_first = shared_m is None
            if is_first:
                shared_m = NumaMemfdMirror.create(
                    nbytes=max(4096, adapter.total_mirror_bytes),
                    numa_node=grp.numa_node,
                    name=f"ms_host_n{self.node_rank}_grp{grp.group_id}",
                )
                self._shared_mirrors[grp.group_id] = shared_m
            adapter.attach_expert_mirror(shared_m, populate=is_first)
            return int(shared_m.inode)
        adapter.attach_expert_mirror(None, populate=True)
        return None

    def _build_default_inproc_adapter(self, rank: int, policy: EnginePolicyConfig) -> CPTGModelAdapter:
        grp = self.topology.half_group_of(rank)
        req = ModelBuildRequest(
            rank=rank,
            policy=policy,
            model_dir=self.model_dir,
            bench_root=self.bench_root,
            numa_node=grp.numa_node,
            use_unified_runtime=self.use_unified_runtime,
        )
        return build_worker_adapter(req, family_override="synthetic")

    def prepare_until_mesh(self) -> dict[str, Any]:
        self._shmem_before_kib = read_shmem_kib()
        self._shutting_down.clear()
        with self._fault_lock:
            self._reported_dead_ranks.clear()

        if self.backend == "mp_gpu":
            import torch
            import torch.multiprocessing as mp

            has_cuda = bool(torch.cuda.is_available())
            if has_cuda and torch.cuda.device_count() < self.gpus_per_node:
                raise RuntimeError(
                    f"node {self.node_rank} requires {self.gpus_per_node} GPUs, saw {torch.cuda.device_count()}"
                )
            self._mp_ctx = mp.get_context("spawn")
            self._ack_q = self._mp_ctx.Queue()
            parent_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            isolate_gpu = has_cuda and os.environ.get("MORPHSERVE_ISOLATE_WORKER_GPU", "1").strip().lower() not in (
                "0",
                "false",
                "no",
            )
            topo_dict = self.topology.to_dict()
            for gr in self.global_ranks:
                q = self._mp_ctx.Queue()
                self._cmd_qs[gr] = q
                proc = self._mp_ctx.Process(
                    target=run_worker_process,
                    args=(
                        gr,
                        self.policy,
                        str(self.model_dir),
                        str(self.bench_root),
                        q,
                        self._ack_q,
                        self.gpus_per_node,
                        self.use_unified_runtime,
                        topo_dict,
                        self.lazy_host_mirror,
                    ),
                    daemon=False,
                )
                prev_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
                if isolate_gpu:
                    os.environ["CUDA_VISIBLE_DEVICES"] = _resolve_worker_cuda_visible_device(
                        parent_vis,
                        int(gr) % max(1, int(self.gpus_per_node)),
                    )
                try:
                    proc.start()
                finally:
                    if isolate_gpu:
                        if prev_vis is None:
                            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                        else:
                            os.environ["CUDA_VISIBLE_DEVICES"] = prev_vis
                self._procs[gr] = proc

            try:
                self._run_mp_shared_mirror_and_nccl_barrier()
            except BaseException:
                self.shutdown()
                raise
            return {"node_rank": self.node_rank, "tcp_endpoints": {}}

        world_n = int(self.policy.num_gpus)
        self._pacer = HalfNodeH2DPacer(self.topology, max_concurrent_per_half=1) if self.policy.use_h2d_pacer else None
        self._mem_bus = InMemoryByteBus(max(2, world_n))
        factory = self.adapter_factory or self._build_default_inproc_adapter
        tcp_eps: dict[str, list[Any]] = {}
        for gr in self.global_ranks:
            adapter = factory(gr, self.policy)
            mirror_inode = self._setup_inproc_mirror(adapter, self.topology.half_group_of(gr))
            info = adapter.bind_runtime_resources(pacer=self._pacer)
            adapter.warmup()
            peer_mesh: Any = None
            if world_n >= 2:
                if self.backend == "inproc_tcp":
                    ep = TcpPeerEndpoint(gr, world_n, bind_host=self.advertise_host)
                    self._tcp_endpoints[gr] = ep
                    tcp_eps[str(gr)] = [self.advertise_host, ep.bound_port]
                    peer_mesh = ep
                else:
                    peer_mesh = self._mem_bus.endpoint_for(gr)
            self._adapters.append(adapter)
            self._runtimes[gr] = WorkerRuntime(
                rank=gr,
                policy=self.policy,
                adapter=adapter,
                peer_mesh=peer_mesh,
                ack_sink=self.on_ack,
                shm_bus=self._mem_bus,
                max_ar_batch_size=max(1, int(getattr(self.policy, "max_ar_batch_size", 8))),
            )
            self._ready_by_rank[gr] = _build_worker_ready_payload(
                gr,
                adapter,
                resident_alpha=info.get("resident_alpha", self.policy.initial_alphas.get(gr, 1.0)),
                reserved_mib=info.get("reserved_mib", 0.0),
                mirror_inode=mirror_inode,
            )
        return {"node_rank": self.node_rank, "tcp_endpoints": tcp_eps}

    def finalize_mesh_and_start(
        self,
        *,
        uid_bytes: bytes | None = None,
        tcp_directory: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.backend == "mp_gpu":
            for gr in self.global_ranks:
                self._cmd_qs[gr].put({"op": "INIT_NCCL_MESH", "uid_bytes": uid_bytes})
            ready_msgs = self._drain_local_mp_acks("WORKER_READY")
            shmem_delta = round(max(0.0, (read_shmem_kib() - self._shmem_before_kib) / (1024**2)), 2)
            self._stop_ack.clear()
            self._ack_thread = threading.Thread(
                target=self._mp_ack_pump,
                name=f"ms_host_acks_n{self.node_rank}",
                daemon=True,
            )
            self._ack_thread.start()
            return {
                "node_rank": self.node_rank,
                "host_shmem_delta_gib": shmem_delta,
                "workers": {str(r): ready_msgs[r] for r in sorted(ready_msgs)},
            }

        if self.backend == "inproc_tcp" and tcp_directory:
            for ep in self._tcp_endpoints.values():
                ep.set_directory(tcp_directory)
        for gr, rt in sorted(self._runtimes.items()):
            th = threading.Thread(target=rt.serve_forever, name=f"ms_host_w{gr}", daemon=True)
            th.start()
            self._threads.append(th)
        return {
            "node_rank": self.node_rank,
            "host_shmem_delta_gib": 0.01 if self._shared_mirrors else 0.0,
            "workers": {str(r): self._ready_by_rank[r] for r in sorted(self._ready_by_rank)},
        }

    def _shared_mirror_ranks(self) -> list[int]:
        """Return the per-rank subset participating in shared NUMA mirror handshake (supports 5/7-GPU asymmetric groups)."""
        use_shared_base = bool(
            (not should_use_lazy_host_mirror(self.policy, lazy_host_mirror=self.lazy_host_mirror))
            and self.policy.use_shared_numa_mirror
            and self.policy.use_expert_pager
        )
        if not use_shared_base:
            return []
        return [
            gr for gr in self.global_ranks
            if len(self.topology.half_group_of(gr).gpu_ids) >= 2
        ]

    def _run_mp_shared_mirror_and_nccl_barrier(self) -> dict[int, dict[str, Any]]:
        """Run per-rank shared-mirror handshake for multi-GPU half-groups, stashing early `READY_FOR_NCCL` from solo ranks."""
        shared_ranks = self._shared_mirror_ranks()
        stashed_ready: dict[int, dict[str, Any]] = {}
        if shared_ranks:
            leaders: dict[str, dict[str, Any]] = {}
            mirror_msgs = self._drain_local_mp_acks(
                "INIT_LEADER_MIRROR/FOLLOWER",
                expected_ranks=shared_ranks,
                expected_ops=frozenset({"INIT_LEADER_MIRROR", "INIT_FOLLOWER_READY"}),
                stashed_msgs=stashed_ready,
            )
            for m in mirror_msgs.values():
                if m.get("op") == "INIT_LEADER_MIRROR":
                    info = {k: m[k] for k in ("pid", "fd", "nbytes", "inode")}
                    if "group_id" in m:
                        leaders[str(m["group_id"])] = info
                    leaders[str(m["numa_node"])] = info
            for gr in shared_ranks:
                self._cmd_qs[gr].put({"op": "ATTACH_SHARED_MIRROR", "leaders": leaders})
        return self._drain_local_mp_acks(
            "READY_FOR_NCCL",
            expected_ops=frozenset({"READY_FOR_NCCL"}),
            pre_collected={r: m for r, m in stashed_ready.items() if m.get("op") == "READY_FOR_NCCL"},
        )

    def _mp_ack_pump(self) -> None:
        last_liveness_s = time.monotonic()
        liveness_interval_s = 0.10
        while not self._stop_ack.is_set():
            try:
                msg = self._ack_q.get(timeout=0.05)
            except queue.Empty:
                now = time.monotonic()
                if (now - last_liveness_s) >= liveness_interval_s:
                    self.check_worker_liveness()
                    last_liveness_s = now
                continue
            if msg.get("op") == "WORKER_FATAL":
                rk = int(msg.get("rank", -1))
                self._emit_fault([rk], f"worker rank {rk} fatal: {msg.get('error', 'unknown')}")
            else:
                self.on_ack(msg)
            now = time.monotonic()
            if (now - last_liveness_s) >= liveness_interval_s:
                self.check_worker_liveness()
                last_liveness_s = now

    def send(self, global_rank: int, payload: dict[str, Any]) -> None:
        r = int(global_rank)
        if self.backend == "mp_gpu":
            self._cmd_qs[r].put(payload)
        else:
            self._runtimes[r].enqueue_command(payload)

    def shutdown(self) -> None:
        self._shutting_down.set()
        if self.backend == "mp_gpu":
            for gr, q in self._cmd_qs.items():
                try:
                    q.put({"op": "SHUTDOWN", "cmd_id": f"shut_{gr}"})
                except Exception:
                    pass
            join_deadline = time.monotonic() + 25.0
            for proc in self._procs.values():
                proc.join(timeout=max(0.05, join_deadline - time.monotonic()))
            alive = [proc for proc in self._procs.values() if proc.is_alive()]
            for proc in alive:
                try:
                    proc.terminate()
                except Exception:
                    pass
            term_deadline = time.monotonic() + 5.0
            for proc in alive:
                proc.join(timeout=max(0.05, term_deadline - time.monotonic()))
            killed_any = False
            for proc in alive:
                if proc.is_alive():
                    killed_any = True
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    proc.join(timeout=2.0)
            self._stop_ack.set()
            if self._ack_thread is not None:
                self._ack_thread.join(timeout=2.0)
                self._ack_thread = None
            for q in (*self._cmd_qs.values(), self._ack_q):
                if q is not None:
                    if killed_any and hasattr(q, "cancel_join_thread"):
                        try:
                            q.cancel_join_thread()
                        except Exception:
                            pass
                    try:
                        q.close()
                    except Exception:
                        pass
            self._ack_q = None
            self._procs.clear()
            self._cmd_qs.clear()
            return

        for gr, rt in self._runtimes.items():
            try:
                rt.enqueue_command({"op": "SHUTDOWN", "cmd_id": f"shut_{gr}"})
            except Exception:
                pass
        for th in self._threads:
            try:
                th.join(timeout=5.0)
            except Exception:
                pass
        for obj in (
            *self._tcp_endpoints.values(),
            *self._adapters,
            *self._shared_mirrors.values(),
            self._mem_bus,
            self._pacer,
        ):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        self._mem_bus = self._pacer = None
        for c in (
            self._tcp_endpoints,
            self._runtimes,
            self._threads,
            self._adapters,
            self._shared_mirrors,
            self._ready_by_rank,
        ):
            c.clear()


class _SingleNodeHostFleet(WorkerFleet):
    """Shared single-node `WorkerFleet` lifecycle over `LocalNodeWorkerHost`."""

    def __init__(
        self,
        policy: Any,
        *,
        backend: str,
        model_dir: Path = Path("."),
        bench_root: Path = Path("."),
        topology: ClusterTopologyProfile | None = None,
        adapter_factory: Callable[[int, Any], CPTGModelAdapter] | None = None,
        use_unified_runtime: bool | None = None,
        lazy_host_mirror: bool | None = None,
    ) -> None:
        self.policy = policy
        self.backend = str(backend)
        self.model_dir = Path(model_dir)
        self.bench_root = Path(bench_root)
        self.topology = topology or resolve_runtime_topology(
            int(policy.num_gpus),
            gpus_per_node=min(8, max(1, int(policy.num_gpus))),
        )
        self.adapter_factory = adapter_factory
        self.use_unified_runtime = resolve_use_unified_runtime(use_unified_runtime)
        self.lazy_host_mirror = lazy_host_mirror
        self._host: LocalNodeWorkerHost | None = None

    def start(
        self,
        on_ack: Callable[[dict[str, Any]], None],
        on_worker_fault: Callable[[list[int], str], None] | None = None,
    ) -> dict[str, Any]:
        n = int(self.policy.num_gpus)
        self._host = LocalNodeWorkerHost(
            node_rank=0,
            gpus_per_node=n,
            policy=self.policy,
            model_dir=self.model_dir,
            bench_root=self.bench_root,
            backend=self.backend,
            on_ack=on_ack,
            on_worker_fault=on_worker_fault,
            topology=self.topology,
            adapter_factory=self.adapter_factory,
            use_unified_runtime=self.use_unified_runtime,
            lazy_host_mirror=self.lazy_host_mirror,
        )
        self._host.prepare_until_mesh()
        uid_bytes = NcclPeerAdapter.generate_unique_id_bytes() if (self.backend == "mp_gpu" and n >= 2) else None
        ready = self._host.finalize_mesh_and_start(uid_bytes=uid_bytes)
        runtimes = getattr(self._host, "_runtimes", None) or {}
        workers: dict[int, dict[str, Any]] = {}
        for r, info in (ready.get("workers") or {}).items():
            rk = int(r)
            w_info = dict(info) if isinstance(info, dict) else {"rank": rk}
            if "supports_stream_transfer" not in w_info and rk in runtimes:
                w_info["supports_stream_transfer"] = runtimes[rk].supports_stream_transfer()
            workers[rk] = w_info
        return {
            "num_gpus": n,
            "policy": self.policy.policy_name,
            "host_shmem_delta_gib": float(ready.get("host_shmem_delta_gib", 0.0)),
            "workers": workers,
        }

    def send(self, rank: int, payload: dict[str, Any]) -> None:
        assert self._host is not None, f"{type(self).__name__} has not been started"
        self._host.send(rank, payload)

    def shutdown(self) -> None:
        if self._host is not None:
            self._host.shutdown()
            self._host = None


class InProcessWorkerFleet(_SingleNodeHostFleet):
    """Thin 1-node in-process `WorkerFleet` built atop `LocalNodeWorkerHost(backend='inproc_mem')`."""

    def __init__(
        self,
        policy: Any,
        adapter_factory: Callable[[int, Any], CPTGModelAdapter] | None = None,
        topology: ClusterTopologyProfile | None = None,
        *,
        use_unified_runtime: bool | None = None,
        lazy_host_mirror: bool | None = None,
    ) -> None:
        super().__init__(
            policy,
            backend="inproc_mem",
            model_dir=Path("."),
            bench_root=Path("."),
            topology=topology,
            adapter_factory=adapter_factory,
            use_unified_runtime=use_unified_runtime,
            lazy_host_mirror=lazy_host_mirror,
        )


class MpSpawnGpuWorkerFleet(_SingleNodeHostFleet):
    """Thin 1-node `mp.spawn` GPU `WorkerFleet` built atop `LocalNodeWorkerHost(backend='mp_gpu')`."""

    def __init__(
        self,
        policy: EnginePolicyConfig,
        model_dir: Path,
        bench_root: Path,
        *,
        topology: ClusterTopologyProfile | None = None,
        use_unified_runtime: bool | None = None,
        lazy_host_mirror: bool | None = None,
    ) -> None:
        super().__init__(
            policy,
            backend="mp_gpu",
            model_dir=model_dir,
            bench_root=bench_root,
            topology=topology,
            use_unified_runtime=use_unified_runtime,
            lazy_host_mirror=lazy_host_mirror,
        )


__all__ = [
    "InProcessWorkerFleet",
    "LocalNodeWorkerHost",
    "MpSpawnGpuWorkerFleet",
    "run_worker_process",
]
