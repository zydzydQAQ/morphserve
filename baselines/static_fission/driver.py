"""Faithful standalone Static-Fission & Static-Fis.+Swap disaggregated baseline (Decision 7).

Strictly isolated from Crossfade:
- Genuine dormant weight unloading:
  - BAGEL Und ranks drop `moe_gen` + `vae` (~12.5 GiB freed); Gen ranks keep full DiT/VAE.
  - InternVL-U Und ranks drop `generation_decoder` + `vae`; Gen ranks drop `vlm`.
- Plain `torch.distributed` NCCL P2P (`dist.send` / `dist.recv`) for shipping stock `NaiveCache`
  or InternVL-U bridge tensors (with neutral in-process byte queue fallback for unit tests).
- Simple per-pool least-loaded routing + strict per-GPU `FCFS` (`asyncio.Lock`) + non-preemptive.
- `+Swap` variant uses pure PyTorch pinned-CPU KV swapping (`CpuKvSwapManager`, ZERO VMM).
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
from pathlib import Path
import queue
import socket
import tempfile
import threading
import time
import traceback
from typing import Any, Callable

from crossfade.protocol import SessionResult, SessionSpec, TurnMetrics
from crossfade.telemetry import GpuNvmlPoller, is_oom_exception
from eval.metrics import OperatorSloProfile, RunReport
from eval.workloads import WorkloadSuite

from ..common.cluster_harness import (
    MIB,
    BaselineRpcPool,
    BaselineRunConfig,
    apply_pytorch_memory_quota,
    build_baseline_report,
    make_think_time_fn,
    query_gpu_free_bytes,
)
from ..common.kv_cpu_swap import CpuKvSwapManager
from ..common.vanilla_models import (
    VanillaBagelExecutor,
    VanillaInternVluExecutor,
    VanillaSessionCtx,
    drop_bagel_gen_weights,
    drop_internvlu_role_weights,
    load_vanilla_bagel,
    load_vanilla_internvlu,
    pack_bridge_dict,
    pack_naive_cache,
    unpack_bridge_dict,
    unpack_naive_cache,
)


def resolve_static_fission_ranks(policy_name: str, num_gpus: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Canonical `4U:4G`, `2U:6G`, and `6U:2G` static rank partitions (per 8-GPU node when divisible by 8)."""
    n = max(2, int(num_gpus))
    name = str(policy_name).lower()
    und: list[int] = []
    gen: list[int] = []
    if "2u6g" in name or "2und_6gen" in name:
        if n >= 8 and n % 8 == 0:
            for g in range(n):
                (und if (g % 8 in (0, 4)) else gen).append(g)
        else:
            q = max(1, round(n * 0.25))
            und, gen = list(range(q)), list(range(q, n))
    elif "6u2g" in name or "6und_2gen" in name:
        if n >= 8 and n % 8 == 0:
            for g in range(n):
                (gen if (g % 8 in (3, 7)) else und).append(g)
        else:
            cut = max(1, min(n - 1, round(n * 0.75)))
            und, gen = list(range(cut)), list(range(cut, n))
    else:
        # Default 50/50 split (`4U:4G` per 8-GPU node)
        if n >= 8 and n % 8 == 0:
            for g in range(n):
                (und if (g % 8 in (0, 1, 4, 5)) else gen).append(g)
        else:
            half = max(1, n // 2)
            und, gen = list(range(half)), list(range(half, n))
    return tuple(und), tuple(gen)


def _find_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("0.0.0.0", 0))
        return int(s.getsockname()[1])


class _InMemoryPeerBus:
    """Thread-safe in-memory byte queue bus used ONLY for offline synthetic unit tests."""

    def __init__(self, world_size: int) -> None:
        self._lock = threading.Lock()
        self._queues: dict[tuple[int, int], queue.Queue[bytes]] = {}
        self.world_size = int(world_size)

    def _q(self, src: int, dst: int) -> queue.Queue[bytes]:
        key = (int(src), int(dst))
        with self._lock:
            q = self._queues.get(key)
            if q is None:
                q = queue.Queue()
                self._queues[key] = q
            return q

    def send_bytes(self, src: int, dst: int, data: bytes) -> float:
        t0 = time.perf_counter()
        self._q(src, dst).put(bytes(data))
        return round((time.perf_counter() - t0) * 1000.0, 2)

    def recv_bytes(self, src: int, dst: int) -> tuple[bytes, float]:
        t0 = time.perf_counter()
        raw = self._q(src, dst).get(timeout=120.0)
        return raw, round((time.perf_counter() - t0) * 1000.0, 2)


def _static_fission_worker_main(rank: int, cmd_q: Any, ack_q: Any, kw: dict[str, Any]) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    world_size = int(kw["world_size"])
    roles_map = kw["roles"]
    role = str(roles_map.get(rank, roles_map.get(str(rank))))  # "und" | "gen"
    model_family = str(kw["model_family"])
    model_dir = Path(kw["model_dir"])
    bench_root = Path(kw["bench_root"])
    vendor_dir = Path(kw["vendor_dir"]) if kw.get("vendor_dir") else None
    quota_mib = kw.get("gpu_memory_quota_mib")
    enable_cpu_swap = bool(kw.get("enable_cpu_swap", False))
    use_nccl = bool(kw.get("use_nccl", False))
    nccl_init_method = str(kw.get("nccl_init_method", ""))
    mem_bus: _InMemoryPeerBus | None = kw.get("mem_bus")
    pipeline_factory: Callable[[int, str], Any] | None = kw.get("pipeline_factory")

    poller: GpuNvmlPoller | None = None
    pg_initialized = False
    try:
        try:
            import torch
            import torch.distributed as dist
        except ImportError:
            torch = None  # type: ignore[assignment]
            dist = None  # type: ignore[assignment]

        has_cuda = bool(torch is not None and torch.cuda.is_available() and model_family != "synthetic")
        dev_idx = 0
        device: Any = torch.device(f"cuda:{dev_idx}") if has_cuda else (torch.device("cpu") if torch is not None else "cpu")
        if has_cuda:
            torch.cuda.set_device(device)
        reserve_mib = 1280.0 if model_family == "internvl_u" else 1408.0
        quota_bytes = apply_pytorch_memory_quota(dev_idx, quota_mib, reserve_mib=reserve_mib) if has_cuda else 0

        # Plain PyTorch `torch.distributed` NCCL process group (separate from vLLM single-GPU init).
        nccl_pg = None
        if use_nccl and has_cuda and world_size >= 2:
            if not dist.is_initialized():
                dist.init_process_group(
                    backend="nccl",
                    init_method=nccl_init_method,
                    world_size=world_size,
                    rank=rank,
                )
                pg_initialized = True
            nccl_pg = dist.new_group(ranks=list(range(world_size)), backend="nccl")

        freed_dormant_bytes = 0
        if pipeline_factory is not None:
            pipe = pipeline_factory(rank, role)
        elif model_family == "internvl_u":
            pipe = load_vanilla_internvlu(
                model_dir,
                vendor_dir=vendor_dir,
                device_index=dev_idx,
                load_vlm_on_gpu=(role == "und"),
                load_dit_on_gpu=(role == "gen"),
                load_vae_on_gpu=(role == "gen"),
            )
            freed_dormant_bytes = drop_internvlu_role_weights(pipe, role)
        else:
            pipe = load_vanilla_bagel(model_dir, device_index=dev_idx)
            if role == "und":
                freed_dormant_bytes = drop_bagel_gen_weights(pipe)

        executor: Any = (
            VanillaInternVluExecutor(pipe, device=device)
            if model_family == "internvl_u"
            else VanillaBagelExecutor(pipe, bench_root=bench_root, device=device)
        )
        swapper = CpuKvSwapManager(
            device=device,
            enabled=(enable_cpu_swap and model_family != "internvl_u"),
            watermark_free_mib=float(kw.get("watermark_free_mib", 4096.0)),
        )
        sessions: dict[str, VanillaSessionCtx] = {}

        def _get_sess(cid: str) -> VanillaSessionCtx:
            s = sessions.get(cid)
            if s is None:
                s = executor.new_session()
                sessions[cid] = s
                swapper.register(cid, s)
            return s

        if has_cuda:
            poller = GpuNvmlPoller(device=dev_idx, rank=rank)
            poller.start()
            torch.cuda.reset_peak_memory_stats(device)

        ack_q.put({
            "op": "READY",
            "rank": rank,
            "role": role,
            "freed_dormant_mib": round(freed_dormant_bytes / MIB, 2),
            "free_bytes": query_gpu_free_bytes(dev_idx, quota_bytes=quota_bytes),
        })

        while True:
            msg = cmd_q.get()
            if msg is None:
                continue
            op = str(msg.get("op", ""))
            cid = str(msg.get("cmd_id", ""))
            if op == "SHUTDOWN":
                break
            if op == "RELEASE_CTX":
                ctx_id = str(msg.get("ctx_id", ""))
                sessions.pop(ctx_id, None)
                swapper.unregister(ctx_id)
                if msg.get("expect_ack", False):
                    ack_q.put({"cmd_id": cid, "rank": rank, "status": "ok"})
                continue
            if op == "MARK_THINKING":
                swapper.swap_out(str(msg.get("ctx_id", "")))
                continue
            if op == "GET_STATS":
                nv = poller.snapshot() if poller is not None else {"peak_used_mib": 0.0}
                peak_pt = round(torch.cuda.max_memory_reserved(device) / MIB, 2) if has_cuda else 0.0
                ack_q.put({
                    "cmd_id": cid,
                    "rank": rank,
                    "role": role,
                    "status": "ok",
                    "peak_reserved_mib": peak_pt,
                    "peak_nvml_mib": float(nv["peak_used_mib"]),
                    "vmm_pool_mib": 0.0,
                    "freed_dormant_mib": round(freed_dormant_bytes / MIB, 2),
                    "cpu_kv_swap_outs": swapper.swap_out_count,
                    "cpu_kv_swap_ins": swapper.swap_in_count,
                })
                continue

            if op == "SEND_STATE":
                try:
                    ctx_id = str(msg["ctx_id"])
                    dst_rank = int(msg["dst_rank"])
                    release_src = bool(msg.get("release_src", True))
                    sess = _get_sess(ctx_id)
                    swapper.pin(ctx_id)
                    try:
                        swapper.swap_in(ctx_id)
                        if model_family == "internvl_u":
                            raw, meta = pack_bridge_dict(sess.bridge_inputs)
                            meta["history"] = list(sess.history)
                            if sess.last_pil_image is not None:
                                import base64
                                import io

                                buf_im = io.BytesIO()
                                sess.last_pil_image.save(buf_im, format="PNG")
                                meta["last_pil_png_b64"] = base64.b64encode(buf_im.getvalue()).decode("ascii")
                        else:
                            raw, meta = pack_naive_cache(sess.past_key_values, sess.kv_lens, sess.ropes)
                        header = json.dumps(meta, separators=(",", ":")).encode("utf-8")
                        payload = len(header).to_bytes(8, "little") + header + raw
                        t_x0 = time.perf_counter()
                        if nccl_pg is not None:
                            sz_t = torch.tensor([len(payload)], dtype=torch.int64, device=device)
                            dist.send(sz_t, dst=dst_rank, group=nccl_pg)
                            if len(payload) > 0:
                                u8 = torch.frombuffer(bytearray(payload), dtype=torch.uint8).to(device)
                                dist.send(u8, dst=dst_rank, group=nccl_pg)
                            torch.cuda.current_stream(device).synchronize()
                            ship_ms = round((time.perf_counter() - t_x0) * 1000.0, 2)
                        elif mem_bus is not None:
                            ship_ms = mem_bus.send_bytes(rank, dst_rank, payload)
                        else:
                            raise RuntimeError("No transport configured for Static-Fission SEND_STATE")
                    finally:
                        swapper.unpin(ctx_id)
                    if release_src:
                        sessions.pop(ctx_id, None)
                        swapper.unregister(ctx_id)
                    ack_q.put({"cmd_id": cid, "rank": rank, "status": "ok", "bytes": len(raw), "ship_ms": ship_ms})
                except Exception as exc:
                    ack_q.put({
                        "cmd_id": cid,
                        "rank": rank,
                        "status": "oom" if is_oom_exception(exc) else "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                continue

            if op == "RECV_STATE":
                try:
                    new_ctx_id = str(msg["new_ctx_id"])
                    src_rank = int(msg["src_rank"])
                    t_x0 = time.perf_counter()
                    if nccl_pg is not None:
                        sz_t = torch.zeros((1,), dtype=torch.int64, device=device)
                        dist.recv(sz_t, src=src_rank, group=nccl_pg)
                        nbytes = int(sz_t.item())
                        if nbytes > 0:
                            u8 = torch.empty((nbytes,), dtype=torch.uint8, device=device)
                            dist.recv(u8, src=src_rank, group=nccl_pg)
                            torch.cuda.current_stream(device).synchronize()
                            payload = u8.cpu().numpy().tobytes()
                        else:
                            payload = b""
                        ship_ms = round((time.perf_counter() - t_x0) * 1000.0, 2)
                    elif mem_bus is not None:
                        payload, ship_ms = mem_bus.recv_bytes(src_rank, rank)
                    else:
                        raise RuntimeError("No transport configured for Static-Fission RECV_STATE")

                    hdr_len = int.from_bytes(payload[:8], "little")
                    meta = json.loads(payload[8 : 8 + hdr_len].decode("utf-8"))
                    raw = payload[8 + hdr_len :]
                    sess = _get_sess(new_ctx_id)
                    swapper.pin(new_ctx_id)
                    try:
                        swapper.check_watermark_and_reclaim(exclude_ctx_id=new_ctx_id, quota_bytes=quota_bytes)
                        if model_family == "internvl_u":
                            sess.bridge_inputs = unpack_bridge_dict(raw, meta, device=device)
                            sess.bridge_bytes = len(raw)
                            sess.history = list(meta.get("history") or ())
                            if meta.get("last_pil_png_b64"):
                                import base64
                                import io
                                from PIL import Image

                                with Image.open(io.BytesIO(base64.b64decode(str(meta["last_pil_png_b64"])))) as im_dec:
                                    sess.last_pil_image = im_dec.convert("RGB")
                        else:
                            sess.kv_lens, sess.ropes = unpack_naive_cache(
                                raw, meta, sess.past_key_values, device=device
                            )
                    finally:
                        swapper.unpin(new_ctx_id)
                    ack_q.put({"cmd_id": cid, "rank": rank, "status": "ok", "bytes": len(raw), "ship_ms": ship_ms})
                except Exception as exc:
                    if is_oom_exception(exc):
                        swapper.reclaim_lru(2048 * MIB)
                        gc.collect()
                        if has_cuda:
                            torch.cuda.empty_cache()
                    ack_q.put({
                        "cmd_id": cid,
                        "rank": rank,
                        "status": "oom" if is_oom_exception(exc) else "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                continue

            ctx_id = str(msg.get("ctx_id", ""))
            if op == "PREPARE_BRIDGE":
                try:
                    ctx_id = str(msg["ctx_id"])
                    sess = _get_sess(ctx_id)
                    t_b0 = time.perf_counter()
                    pil_in = executor._load_pil(
                        sess,
                        tuple(msg.get("image_paths") or ()),
                        bool(msg.get("use_prev_image", False)),
                    )
                    executor.prepare_bridge(
                        sess,
                        str(msg.get("prompt", "")),
                        pil_img=pil_in,
                        height=int(msg.get("height", 512)),
                        width=int(msg.get("width", 512)),
                    )
                    ack_q.put({
                        "cmd_id": cid,
                        "rank": rank,
                        "status": "ok",
                        "prep_ms": round((time.perf_counter() - t_b0) * 1000.0, 2),
                        "bridge_bytes": int(sess.bridge_bytes),
                    })
                except Exception as exc:
                    if is_oom_exception(exc):
                        gc.collect()
                        if has_cuda:
                            torch.cuda.empty_cache()
                    ack_q.put({
                        "cmd_id": cid,
                        "rank": rank,
                        "status": "oom" if is_oom_exception(exc) else "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                continue

            if op == "RUN_AR":
                try:
                    sess = _get_sess(ctx_id)
                    swapper.pin(ctx_id)
                    try:
                        swapper.check_watermark_and_reclaim(exclude_ctx_id=ctx_id, quota_bytes=quota_bytes)
                        swapper.swap_in(ctx_id)
                        res = executor.run_ar(
                            sess,
                            prompt=str(msg.get("prompt", "")),
                            image_paths=tuple(msg.get("image_paths") or ()),
                            use_prev_image=bool(msg.get("use_prev_image", False)),
                            max_tokens=int(msg.get("max_ar_tokens", 48)),
                            prepare_for_dit=bool(msg.get("prepare_for_dit", False))
                            if model_family == "internvl_u"
                            else False,
                        )
                    finally:
                        swapper.unpin(ctx_id)
                    ack_q.put({"cmd_id": cid, "rank": rank, **res})
                except Exception as exc:
                    if is_oom_exception(exc):
                        swapper.reclaim_lru(2048 * MIB, exclude_ctx_id=ctx_id)
                        gc.collect()
                        if has_cuda:
                            torch.cuda.empty_cache()
                    ack_q.put({
                        "cmd_id": cid,
                        "rank": rank,
                        "status": "oom" if is_oom_exception(exc) else "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                continue

            if op == "RUN_DIT":
                try:
                    sess = _get_sess(ctx_id)
                    swapper.pin(ctx_id)
                    try:
                        swapper.check_watermark_and_reclaim(exclude_ctx_id=ctx_id, quota_bytes=quota_bytes)
                        swapper.swap_in(ctx_id)
                        res = executor.run_dit(
                            sess,
                            prompt=str(msg.get("prompt", "")),
                            height=int(msg.get("height", 512)),
                            width=int(msg.get("width", 512)),
                            dit_steps=int(msg.get("dit_steps", 20)),
                            seed=int(msg.get("seed", 42)),
                            image_paths=tuple(msg.get("image_paths") or ()),
                            use_prev_image=bool(msg.get("use_prev_image", False)),
                        )
                        if msg.get("release_after_dit"):
                            sessions.pop(ctx_id, None)
                            swapper.unregister(ctx_id)
                    finally:
                        swapper.unpin(ctx_id)
                    ack_q.put({"cmd_id": cid, "rank": rank, **res})
                except Exception as exc:
                    if is_oom_exception(exc):
                        swapper.reclaim_lru(2048 * MIB, exclude_ctx_id=ctx_id)
                        gc.collect()
                        if has_cuda:
                            torch.cuda.empty_cache()
                    ack_q.put({
                        "cmd_id": cid,
                        "rank": rank,
                        "status": "oom" if is_oom_exception(exc) else "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                continue

            ack_q.put({"cmd_id": cid, "rank": rank, "status": "error", "error": f"unknown op={op}"})
    except Exception as exc:
        ack_q.put({
            "op": "FATAL",
            "rank": rank,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-1200:],
        })
    finally:
        if poller is not None:
            poller.stop()
        if pg_initialized:
            try:
                import torch.distributed as dist

                dist.destroy_process_group()
            except Exception:
                pass
        gc.collect()


async def _run_static_fission_async(
    cfg: BaselineRunConfig,
    suite: WorkloadSuite,
    pool: BaselineRpcPool,
    *,
    und_ranks: tuple[int, ...],
    gen_ranks: tuple[int, ...],
    enable_cpu_swap: bool,
) -> tuple[list[SessionResult], dict[str, Any]]:
    n = cfg.num_gpus
    gpu_locks = [asyncio.Lock() for _ in range(n)]
    xfer_locks = [asyncio.Lock() for _ in range(n)]
    pool_load = [0] * n
    und_rr = [0]
    gen_rr = [0]
    think_fn = make_think_time_fn(cfg)

    def _pick_from_pool(ranks: tuple[int, ...], rr_box: list[int], prefer_node_of: int | None = None) -> int:
        cur = rr_box[0]
        gpn = max(1, cfg.gpus_per_node)
        src_node = (prefer_node_of // gpn) if prefer_node_of is not None else -1

        def _key(g: int) -> tuple[int, int, int, int]:
            same_node = 0 if (src_node < 0 or (g // gpn) == src_node) else 1
            return (same_node, pool_load[g], 1 if gpu_locks[g].locked() else 0, (g - cur) % n)

        chosen = min(ranks, key=_key)
        rr_box[0] = (chosen + 1) % n
        return chosen

    async def _ship_state(src: int, dst: int, src_ctx: str, dst_ctx: str) -> dict[str, Any]:
        lo, hi = (src, dst) if src < dst else (dst, src)
        async with xfer_locks[lo], xfer_locks[hi]:
            s_task = asyncio.create_task(
                pool.rpc(src, {"op": "SEND_STATE", "ctx_id": src_ctx, "dst_rank": dst, "release_src": True})
            )
            r_task = asyncio.create_task(
                pool.rpc(dst, {"op": "RECV_STATE", "new_ctx_id": dst_ctx, "src_rank": src})
            )
            s_res, r_res = await asyncio.gather(s_task, r_task)
        if s_res.get("status") != "ok":
            return s_res
        if r_res.get("status") != "ok":
            return r_res
        return {
            "status": "ok",
            "bytes": int(r_res.get("bytes", s_res.get("bytes", 0))),
            "ship_ms": max(float(s_res.get("ship_ms", 0.0)), float(r_res.get("ship_ms", 0.0))),
        }

    t_base = time.perf_counter()

    async def _run_session(sess: SessionSpec) -> SessionResult:
        if sess.arrival_offset_s > 0.0:
            delay = float(sess.arrival_offset_s) - (time.perf_counter() - t_base)
            if delay > 0.0:
                await asyncio.sleep(delay)

        t_s0 = time.perf_counter()
        res = SessionResult(
            session_id=sess.session_id,
            quadrant=sess.quadrant,
            status="ok",
            e2e_ms=0.0,
            arrival_offset_s=float(sess.arrival_offset_s),
            phase_label=sess.phase_label,
        )
        cur_gpu: int | None = None
        ctx_id = ""
        has_state = False

        try:
            for idx, turn in enumerate(sess.turns):
                if idx > 0 and think_fn is not None and cur_gpu is not None:
                    th_s = max(0.0, float(think_fn(sess.session_id, idx)))
                    if th_s > 0.0:
                        if enable_cpu_swap:
                            pool.send_nowait(cur_gpu, {"op": "MARK_THINKING", "ctx_id": ctx_id})
                        t_th0 = time.perf_counter()
                        await asyncio.sleep(th_s)
                        res.think_time_ms += (time.perf_counter() - t_th0) * 1000.0

                plan = turn.modality_plan
                tm = TurnMetrics(
                    turn_idx=turn.turn_idx,
                    modality_plan=plan,
                    height=turn.height,
                    dit_steps=turn.dit_steps,
                    has_image=bool(turn.image_paths or turn.use_prev_image),
                    num_images=len(turn.image_paths) + (1 if turn.use_prev_image else 0),
                )
                is_last = idx == len(sess.turns) - 1

                # Step 1: Understanding / AR phase strictly on Und pool.
                if plan in ("ar_only", "cot_then_dit"):
                    target_und = (
                        cur_gpu if (cur_gpu is not None and cur_gpu in und_ranks)
                        else _pick_from_pool(und_ranks, und_rr, prefer_node_of=cur_gpu)
                    )
                    ar_ship_ms = 0.0
                    if cur_gpu is not None and cur_gpu != target_und and has_state:
                        new_cid = f"{sess.session_id}_t{idx}_u{target_und}"
                        t_sh0 = time.perf_counter()
                        ship = await _ship_state(cur_gpu, target_und, ctx_id, new_cid)
                        if ship.get("status") != "ok":
                            res.status = "oom" if ship.get("status") == "oom" else "error"
                            res.error = str(ship.get("error", "fission_ship_to_und_failed"))
                            tm.status = res.status
                            res.turns.append(tm)
                            break
                        ar_ship_ms = max(float(ship.get("ship_ms", 0.0)), (time.perf_counter() - t_sh0) * 1000.0)
                        tm.shipped = True
                        tm.kv_transfer_ms += ar_ship_ms
                        res.path_a_ships += 1
                        if (cur_gpu // max(1, cfg.gpus_per_node)) != (target_und // max(1, cfg.gpus_per_node)):
                            res.cross_node_ships += 1
                        ctx_id = new_cid
                    elif not ctx_id:
                        ctx_id = f"{sess.session_id}_u{target_und}"
                    cur_gpu = target_und

                    pool_load[cur_gpu] += 1
                    t_q0 = time.perf_counter()
                    ar_q_ms = 0.0
                    try:
                        async with gpu_locks[cur_gpu]:
                            ar_q_ms = max(0.0, (time.perf_counter() - t_q0) * 1000.0)
                            tm.queue_ms += ar_q_ms
                            ar_res = await pool.rpc(
                                cur_gpu,
                                {
                                    "op": "RUN_AR",
                                    "ctx_id": ctx_id,
                                    "prompt": turn.prompt,
                                    "image_paths": list(turn.image_paths),
                                    "use_prev_image": turn.use_prev_image,
                                    "max_ar_tokens": turn.max_ar_tokens,
                                    "prepare_for_dit": (plan == "cot_then_dit"),
                                },
                            )
                    finally:
                        pool_load[cur_gpu] = max(0, pool_load[cur_gpu] - 1)

                    if ar_res.get("status") != "ok":
                        res.status = "oom" if ar_res.get("status") == "oom" else "error"
                        res.error = str(ar_res.get("error", "ar_failed"))
                        tm.status = res.status
                        res.turns.append(tm)
                        break
                    tm.ar_ttft_ms = round(ar_ship_ms + ar_q_ms + float(ar_res.get("ttft_ms", 0.0)), 2)
                    tm.ar_tpots_ms = [float(x) for x in (ar_res.get("tpots_ms") or ())]
                    tm.kv_bytes = int(ar_res.get("kv_bytes", 0))
                    has_state = True
                    if ar_res.get("text"):
                        res.ar_texts.append(str(ar_res["text"]))

                # Step 2: Generation / DiT phase strictly on Gen pool.
                if plan in ("cot_then_dit", "dit_edit", "dit_t2i"):
                    tm.image_res = max(turn.height, turn.width)
                    dit_prep_ms = 0.0
                    # On InternVL-U Static-Fission, Gen ranks unload VLM; Und ranks must build the bridge first.
                    if cfg.model_family == "internvl_u" and plan in ("dit_t2i", "dit_edit"):
                        target_und = (
                            cur_gpu if (cur_gpu is not None and cur_gpu in und_ranks)
                            else _pick_from_pool(und_ranks, und_rr, prefer_node_of=cur_gpu)
                        )
                        if cur_gpu is not None and cur_gpu != target_und and has_state:
                            new_cid = f"{sess.session_id}_t{idx}_bu{target_und}"
                            t_sh0 = time.perf_counter()
                            ship = await _ship_state(cur_gpu, target_und, ctx_id, new_cid)
                            if ship.get("status") != "ok":
                                res.status = "oom" if ship.get("status") == "oom" else "error"
                                res.error = str(ship.get("error", "fission_ship_to_und_for_bridge_failed"))
                                tm.status = res.status
                                res.turns.append(tm)
                                break
                            sh_ms = max(float(ship.get("ship_ms", 0.0)), (time.perf_counter() - t_sh0) * 1000.0)
                            dit_prep_ms += sh_ms
                            tm.shipped = True
                            tm.kv_transfer_ms += sh_ms
                            res.path_a_ships += 1
                            ctx_id = new_cid
                        elif not ctx_id:
                            ctx_id = f"{sess.session_id}_bu{target_und}"
                        cur_gpu = target_und
                        pool_load[cur_gpu] += 1
                        t_bq0 = time.perf_counter()
                        try:
                            async with gpu_locks[cur_gpu]:
                                bq_ms = max(0.0, (time.perf_counter() - t_bq0) * 1000.0)
                                tm.queue_ms += bq_ms
                                br_res = await pool.rpc(
                                    cur_gpu,
                                    {
                                        "op": "PREPARE_BRIDGE",
                                        "ctx_id": ctx_id,
                                        "prompt": turn.prompt,
                                        "image_paths": list(turn.image_paths),
                                        "use_prev_image": turn.use_prev_image,
                                        "height": turn.height,
                                        "width": turn.width,
                                    },
                                )
                        finally:
                            pool_load[cur_gpu] = max(0, pool_load[cur_gpu] - 1)
                        if br_res.get("status") != "ok":
                            res.status = "oom" if br_res.get("status") == "oom" else "error"
                            res.error = str(br_res.get("error", "fission_prepare_bridge_failed"))
                            tm.status = res.status
                            res.turns.append(tm)
                            break
                        dit_prep_ms += bq_ms + float(br_res.get("prep_ms", 0.0))
                        has_state = True

                    target_gen = (
                        cur_gpu if (cur_gpu is not None and cur_gpu in gen_ranks)
                        else _pick_from_pool(gen_ranks, gen_rr, prefer_node_of=cur_gpu)
                    )
                    dit_ship_ms = 0.0
                    if cur_gpu is not None and cur_gpu != target_gen and has_state:
                        new_cid = f"{sess.session_id}_t{idx}_g{target_gen}"
                        t_sh0 = time.perf_counter()
                        ship = await _ship_state(cur_gpu, target_gen, ctx_id, new_cid)
                        if ship.get("status") != "ok":
                            res.status = "oom" if ship.get("status") == "oom" else "error"
                            res.error = str(ship.get("error", "fission_ship_to_gen_failed"))
                            tm.status = res.status
                            res.turns.append(tm)
                            break
                        dit_ship_ms = max(float(ship.get("ship_ms", 0.0)), (time.perf_counter() - t_sh0) * 1000.0)
                        tm.shipped = True
                        tm.kv_transfer_ms += dit_ship_ms
                        res.path_a_ships += 1
                        if (cur_gpu // max(1, cfg.gpus_per_node)) != (target_gen // max(1, cfg.gpus_per_node)):
                            res.cross_node_ships += 1
                        ctx_id = new_cid
                    elif not ctx_id:
                        ctx_id = f"{sess.session_id}_g{target_gen}"
                    cur_gpu = target_gen

                    pool_load[cur_gpu] += 1
                    t_q0 = time.perf_counter()
                    dit_q_ms = 0.0
                    try:
                        async with gpu_locks[cur_gpu]:
                            dit_q_ms = max(0.0, (time.perf_counter() - t_q0) * 1000.0)
                            tm.queue_ms += dit_q_ms
                            dit_res = await pool.rpc(
                                cur_gpu,
                                {
                                    "op": "RUN_DIT",
                                    "ctx_id": ctx_id,
                                    "prompt": turn.prompt,
                                    "height": turn.height,
                                    "width": turn.width,
                                    "dit_steps": turn.dit_steps,
                                    "seed": int(getattr(turn, "seed", 42 + turn.turn_idx)),
                                    "image_paths": list(turn.image_paths),
                                    "use_prev_image": turn.use_prev_image,
                                    "release_after_dit": is_last,
                                },
                            )
                    finally:
                        pool_load[cur_gpu] = max(0, pool_load[cur_gpu] - 1)

                    if dit_res.get("status") != "ok":
                        res.status = "oom" if dit_res.get("status") == "oom" else "error"
                        res.error = str(dit_res.get("error", "dit_failed"))
                        tm.status = res.status
                        res.turns.append(tm)
                        break
                    tm.dit_ms = round(dit_prep_ms + dit_ship_ms + dit_q_ms + float(dit_res.get("dit_ms", 0.0)), 2)
                    tm.vae_ms = float(dit_res.get("vae_ms", 0.0))
                    tm.kv_bytes = int(dit_res.get("kv_bytes", tm.kv_bytes))
                    has_state = not is_last

                res.turns.append(tm)
        finally:
            if cur_gpu is not None and ctx_id:
                pool.send_nowait(cur_gpu, {"op": "RELEASE_CTX", "ctx_id": ctx_id, "expect_ack": False})

        res.e2e_ms = round((time.perf_counter() - t_s0) * 1000.0, 2)
        res.active_jct_ms = round(max(0.0, res.e2e_ms - res.think_time_ms), 2)
        res.completed_offset_s = round(time.perf_counter() - t_base, 4)
        return res

    outcomes = list(await asyncio.gather(*(_run_session(s) for s in suite.sessions)))
    wall_s = max(1e-6, time.perf_counter() - t_base)
    w_stats = list(await asyncio.gather(*(pool.rpc(g, {"op": "GET_STATS"}) for g in range(n))))
    extra_meta = {
        "wall_seconds": round(wall_s, 3),
        "host_shmem_delta_gib": pool.host_shmem_delta_gib,
        "und_ranks": list(und_ranks),
        "gen_ranks": list(gen_ranks),
        "state_ships_total": sum(int(o.path_a_ships) for o in outcomes),
        "state_ship_mib_total": round(
            sum(int(tm.kv_bytes) for o in outcomes for tm in o.turns if tm.shipped) / MIB, 2
        ),
        "cpu_kv_swap_outs_total": sum(int(w.get("cpu_kv_swap_outs", 0)) for w in w_stats),
        "cpu_kv_swap_ins_total": sum(int(w.get("cpu_kv_swap_ins", 0)) for w in w_stats),
        "worker_stats": w_stats,
    }
    return outcomes, extra_meta


def run_static_fission_baseline(
    cfg: BaselineRunConfig,
    suite: WorkloadSuite,
    *,
    enable_cpu_swap: bool = True,
    in_memory: bool = False,
    pipeline_factory: Callable[[int, str], Any] | None = None,
    profile: OperatorSloProfile | None = None,
    multinode_hub: Any | None = None,
) -> RunReport:
    """Execute standalone Static-Fission (`4U:4G`, `2U:6G`, `6U:2G`) with genuine weight unloading."""
    und_ranks, gen_ranks = resolve_static_fission_ranks(cfg.policy_name, cfg.num_gpus)
    roles = {str(r): ("und" if r in und_ranks else "gen") for r in range(cfg.num_gpus)}
    is_mem = bool(in_memory or cfg.model_family == "synthetic")
    mem_bus = _InMemoryPeerBus(cfg.num_gpus) if is_mem else None
    nccl_port = _find_free_tcp_port() if not is_mem else 0
    nccl_host = str(multinode_hub.advertise_host) if multinode_hub is not None else "127.0.0.1"
    nccl_init = f"tcp://{nccl_host}:{nccl_port}" if not is_mem else ""

    w_kwargs = {
        "world_size": cfg.num_gpus,
        "roles": roles,
        "model_family": cfg.model_family,
        "model_dir": cfg.model_dir,
        "bench_root": cfg.bench_root,
        "vendor_dir": cfg.vendor_dir,
        "gpu_memory_quota_mib": cfg.gpu_memory_quota_mib,
        "enable_cpu_swap": bool(enable_cpu_swap),
        "use_nccl": not is_mem,
        "nccl_init_method": nccl_init,
        "mem_bus": mem_bus,
        "pipeline_factory": pipeline_factory,
    }
    if multinode_hub is not None:
        from ..common.multinode_pool import DistributedBaselineRpcPool

        pool: Any = DistributedBaselineRpcPool(
            multinode_hub, worker_kind="static_fission", worker_kwargs=w_kwargs, in_memory=is_mem
        )
    else:
        pool = BaselineRpcPool(
            cfg.num_gpus,
            worker_fn=_static_fission_worker_main,
            worker_kwargs=w_kwargs,
            in_memory=is_mem,
        )
    pool.start()
    try:
        outcomes, meta = asyncio.run(
            _run_static_fission_async(
                cfg, suite, pool, und_ranks=und_ranks, gen_ranks=gen_ranks, enable_cpu_swap=enable_cpu_swap
            )
        )
    finally:
        pool.shutdown()

    return build_baseline_report(
        outcomes,
        cfg=cfg,
        suite=suite,
        wall_s=float(meta["wall_seconds"]),
        worker_stats=meta["worker_stats"],
        extra_meta=meta,
        profile=profile,
    )
