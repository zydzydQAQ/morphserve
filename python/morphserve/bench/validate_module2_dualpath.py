"""Phase-1 Module 2 live 8xA100 validation: Shared NUMA memfd, Half-Node H2D Pacer, and Dual-Path Router."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import time
from typing import Any

from morphserve.bench.exactness import MIB, pil_sha256, read_shmem_kib
from morphserve.bench.harness import (
    bagel_prepare_text_ctx,
    bagel_run_dit_generate,
    bagel_update_image_ctx_cpu_pil,
    bagel_update_text_ctx,
    destroy_dist_if_initialized,
    write_json_report,
)
from morphserve.models import (
    bagel_ctx_nbytes,
    build_bagel_expert_partition,
    load_bagel_pipeline,
    pack_bagel_kv_context,
    unpack_bagel_kv_context,
)
from morphserve.router import (
    CPTGRequestSpec,
    ClusterTopologyProfile,
    DualPathMorphRouter,
    HalfNodeH2DPacer,
    WorkerState,
    probe_live_topology,
)
from morphserve.runtime.peer_transport import DirectNcclMesh, find_free_tcp_port
from morphserve.vmm import LayerExpertPager, NumaMemfdMirror, TriPoolVMM

GIB = 1024**3


def _test1_worker(rank: int, world_size: int, master_port: int, payload_bytes: int, out_file: str) -> None:
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(master_port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    mirror: NumaMemfdMirror | None = None
    try:
        topo = probe_live_topology()
        numa_node = topo.numa_node_of(rank)
        is_leader = rank in (0, 4)
        sentinel = f"NUMA{numa_node}_EXPERT_MIRROR_VERIFY_V1".encode("utf-8")

        dist.barrier()
        shmem_before_kib = read_shmem_kib() if rank == 0 else 0
        dist.barrier()

        my_meta = None
        if is_leader:
            mirror = NumaMemfdMirror.create(
                nbytes=payload_bytes, numa_node=numa_node, name=f"morphserve_m2_numa{numa_node}", populate_bytes=sentinel
            )
            my_meta = {"rank": rank, "pid": os.getpid(), "fd": mirror.fd, "inode": mirror.inode, "numa": numa_node}
        all_leaders: list[Any] = [None] * world_size
        dist.all_gather_object(all_leaders, my_meta)
        leader_map = {m["numa"]: m for m in all_leaders if m is not None}
        if not is_leader:
            lm = leader_map[numa_node]
            mirror = NumaMemfdMirror.attach_proc_fd(
                leader_pid=lm["pid"], leader_fd=lm["fd"], nbytes=payload_bytes, numa_node=numa_node
            )
        assert mirror is not None
        inode_match = mirror.inode == leader_map[numa_node]["inode"]
        sentinel_match = bytes(mirror.mm[: len(sentinel)]) == sentinel
        mirror.pin_cuda()

        dist.barrier()
        shmem_after_kib = read_shmem_kib() if rank == 0 else 0
        dist.barrier()

        dst_buf = torch.empty((min(payload_bytes, 4480 * MIB),), dtype=torch.uint8, device=device)
        _ = mirror.stream_h2d_chunks(dst_buf[: 128 * MIB])
        pacer = HalfNodeH2DPacer(topo, max_concurrent_per_half=1)

        def _timed_h2d(active: bool, *, paced: bool = False) -> tuple[float, float, float]:
            dist.barrier()
            bw = dma_ms = slot_ms = 0.0
            if active:
                t_w0 = time.perf_counter()
                if paced:
                    with pacer.acquire_process_slot(rank):
                        t_d0 = time.perf_counter()
                        bw = mirror.stream_h2d_chunks(dst_buf)
                        dma_ms = (time.perf_counter() - t_d0) * 1000.0
                    slot_ms = (time.perf_counter() - t_w0) * 1000.0
                else:
                    bw = mirror.stream_h2d_chunks(dst_buf)
                    dma_ms = slot_ms = (time.perf_counter() - t_w0) * 1000.0
            dist.barrier()
            return bw, dma_ms, slot_ms

        unpaced_bw, t_unpaced_ms, _ = _timed_h2d(rank < 4)
        unpaced_2r_bw, t_unpaced_2r_ms, _ = _timed_h2d(rank in (0, 1, 4, 5))
        paced_bw, t_paced_ms, total_slot_ms = _timed_h2d(rank in (0, 1, 4, 5), paced=True)
        paced_1r_bw, t_paced_1r_ms, paced_1r_slot_ms = _timed_h2d(rank < 4, paced=True)

        row = {
            "rank": rank, "numa_node": numa_node, "inode_match": inode_match, "sentinel_match": sentinel_match,
            "unpaced_half0_bw_gbps": round(unpaced_bw, 2), "unpaced_half0_ms": round(t_unpaced_ms, 2),
            "unpaced_2root_bw_gbps": round(unpaced_2r_bw, 2), "unpaced_2root_ms": round(t_unpaced_2r_ms, 2),
            "paced_bw_gbps": round(paced_bw, 2), "paced_dma_ms": round(t_paced_ms, 2),
            "paced_wait_plus_dma_ms": round(total_slot_ms, 2),
            "paced_1root_bw_gbps": round(paced_1r_bw, 2), "paced_1root_dma_ms": round(t_paced_1r_ms, 2),
            "paced_1root_wait_plus_dma_ms": round(paced_1r_slot_ms, 2),
        }
        gathered = [None] * world_size if rank == 0 else None
        dist.gather_object(row, gathered, dst=0)

        if rank == 0 and gathered is not None:
            h0 = [r for r in gathered if r["rank"] < 4]
            dual = [r for r in gathered if r["rank"] in (0, 1, 4, 5)]
            h0_bws = [r["unpaced_half0_bw_gbps"] for r in h0]
            u2_bws = [r["unpaced_2root_bw_gbps"] for r in dual]
            p_bws = [r["paced_bw_gbps"] for r in dual]
            p1_bws = [r["paced_1root_bw_gbps"] for r in h0]
            mirror_gib = payload_bytes / GIB
            naive_gib, shared_gib = round(8.0 * mirror_gib, 2), round(2.0 * mirror_gib, 2)
            mean_u, mean_u2 = sum(h0_bws) / len(h0_bws), sum(u2_bws) / len(u2_bws)
            mean_p, mean_p1 = sum(p_bws) / len(p_bws), sum(p1_bws) / len(p1_bws)
            write_json_report(Path(out_file), {
                "world_size": world_size, "payload_per_mirror_gib": round(mirror_gib, 2),
                "naive_8gpu_host_ram_gib": naive_gib, "shared_2socket_host_ram_gib": shared_gib,
                "observed_shmem_delta_gib": round(max(0.0, (shmem_after_kib - shmem_before_kib) / (1024**2)), 2),
                "host_ram_savings_x": round(naive_gib / shared_gib, 2),
                "all_inodes_matched": all(r["inode_match"] for r in gathered),
                "all_sentinels_matched": all(r["sentinel_match"] for r in gathered),
                "unpaced_4gpu_half0_agg_gbps": round(sum(h0_bws), 2),
                "unpaced_4gpu_half0_per_gpu_gbps": round(mean_u, 2),
                "unpaced_4gpu_half0_wall_ms": round(max(r["unpaced_half0_ms"] for r in h0), 2),
                "unpaced_2root_4gpu_agg_gbps": round(sum(u2_bws), 2),
                "unpaced_2root_4gpu_per_gpu_gbps": round(mean_u2, 2),
                "unpaced_2root_4gpu_wall_ms": round(max(r["unpaced_2root_ms"] for r in dual), 2),
                "paced_1root_half0_per_gpu_gbps": round(mean_p1, 2),
                "paced_1root_half0_4req_wall_ms": round(max(r["paced_1root_wait_plus_dma_ms"] for r in h0), 2),
                "paced_dual_half_per_gpu_gbps": round(mean_p, 2),
                "paced_dual_half_4req_wall_ms": round(max(r["paced_wait_plus_dma_ms"] for r in dual), 2),
                "same_root_1root_per_gpu_speedup_x": round(mean_p1 / max(mean_u, 1e-6), 2),
                "same_root_2root_per_gpu_speedup_x": round(mean_p / max(mean_u2, 1e-6), 2),
                "h2d_per_gpu_speedup_x": round(mean_p / max(mean_u, 1e-6), 2),
                "ranks": gathered,
            })
        dst_buf = None
        dist.barrier()
    finally:
        if mirror is not None:
            mirror.close()
        destroy_dist_if_initialized()


def _test2_dualpath_worker(rank: int, world_size: int, master_port: int, model_dir_str: str, steps: int, out_file: str) -> None:
    import torch
    import torch.distributed as dist
    from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    mesh: DirectNcclMesh | None = None
    pager = vmm = None
    try:
        pipeline = load_bagel_pipeline(Path(model_dir_str), device_index=rank)
        store = dist.TCPStore("127.0.0.1", master_port, world_size, is_master=(rank == 0))
        if rank == 0:
            uid_bytes = DirectNcclMesh.generate_unique_id_bytes()
            store.set("nccl_uid", uid_bytes)
        else:
            uid_bytes = bytes(store.get("nccl_uid"))
        mesh = DirectNcclMesh(rank=rank, world_size=world_size, uid_bytes=uid_bytes, device_index=rank)
        bar_seq = 0

        def _barrier() -> None:
            nonlocal bar_seq
            bar_seq += 1
            store.set(f"bar_{bar_seq}_{rank}", b"1")
            for peer_r in range(world_size):
                if peer_r != rank:
                    store.get(f"bar_{bar_seq}_{peer_r}")

        def _ship_ctx(ctx: dict[str, Any], dst_rank: int, tag: str) -> tuple[float, float]:
            meta, flat_u8 = pack_bagel_kv_context(ctx, device=device)
            store.set(f"meta_{tag}", json.dumps(meta).encode("utf-8"))
            ms = mesh.send_u8(flat_u8, dst_rank)
            gbps = round((int(flat_u8.numel()) / 1e9) / max(ms / 1000.0, 1e-6), 2)
            return ms, gbps

        def _recv_ctx(src_rank: int, tag: str) -> tuple[dict[str, Any], float, float]:
            meta = json.loads(store.get(f"meta_{tag}").decode("utf-8"))
            flat_u8, ms = mesh.recv_u8(int(meta["total_bytes"]), src_rank)
            gbps = round((int(flat_u8.numel()) / 1e9) / max(ms / 1000.0, 1e-6), 2)
            return unpack_bagel_kv_context(meta, flat_u8, NaiveCache), ms, gbps

        def _dit(main_c: Any, ct: Any, ci: Any, p: str, *, st: int = steps, sd: int = 52) -> tuple[Any, float]:
            img, ms, _ = bagel_run_dit_generate(pipeline, main_c, ct, ci, p, steps=st, seed=sd, height=512, width=512)
            return img, ms

        prompt0 = "A serene wooden cabin beside an alpine lake at golden hour, realistic photography."
        edit_p = "Add a warm lantern near the cabin door and gentle ripples on the lake."
        ctx_t0_main, ctx_t0_img = bagel_prepare_text_ctx(pipeline, prompt0), bagel_prepare_text_ctx(pipeline, prompt0)
        _ = _dit(ctx_t0_main, None, ctx_t0_img, prompt0, st=2, sd=52)
        _barrier()

        ref_t0_img = None
        ref_t0_sha = ref_t3_sha = ""
        stock_t0_gen_ms = stock_t3_gen_ms = 0.0
        if rank == 1:
            ref_t0_img, stock_t0_gen_ms = _dit(ctx_t0_main, None, ctx_t0_img, prompt0)
            ref_t0_sha = pil_sha256(ref_t0_img)

        ctx_long_main = deepcopy(ctx_t0_main)
        img_for_hist = _dit(ctx_t0_main, None, ctx_t0_img, prompt0)[0] if rank == 0 else ref_t0_img
        for k_turn in range(3):
            bagel_update_image_ctx_cpu_pil(pipeline, ctx_long_main, img_for_hist)
            bagel_update_text_ctx(pipeline, ctx_long_main, f"{edit_p} (turn {k_turn})")
        ctx_long_text = deepcopy(ctx_long_main)
        ctx_long_img = bagel_prepare_text_ctx(pipeline, f"{edit_p} (turn 3)")
        bagel_update_image_ctx_cpu_pil(pipeline, ctx_long_main, img_for_hist)
        bagel_update_text_ctx(pipeline, ctx_long_main, f"{edit_p} (turn 3)")
        if rank == 1:
            ref_t3_img, stock_t3_gen_ms = _dit(ctx_long_main, ctx_long_text, ctx_long_img, f"{edit_p} (turn 3)", sd=61)
            ref_t3_sha = pil_sha256(ref_t3_img)
            del ref_t0_img, ref_t3_img

        _barrier()
        if rank == 0:
            _ship_ctx(ctx_t0_main, 1, "warm")
        else:
            _recv_ctx(0, "warm")

        # Regime 1: Turn-0 Short KV Path A
        _barrier()
        if rank == 0:
            m_t0_ms, m_t0_gbps = _ship_ctx(ctx_t0_main, 1, "t0")
            _barrier()
        else:
            recv_t0, m_t0_ms, m_t0_gbps = _recv_ctx(0, "t0")
            img_a_t0, gen_a_t0_ms = _dit(recv_t0, None, ctx_t0_img, prompt0)
            sha_a_t0 = pil_sha256(img_a_t0)
            del recv_t0, img_a_t0
            _barrier()

        # Regime 2: Long 4-turn KV Path A (gamma=2)
        _barrier()
        if rank == 0:
            m_long_fwd_ms, m_long_fwd_gbps = _ship_ctx(ctx_long_main, 1, "long_fwd")
            _barrier()
            _, m_long_back_ms, _ = _recv_ctx(1, "long_back")
            _barrier()
        else:
            recv_long, m_long_fwd_ms, m_long_fwd_gbps = _recv_ctx(0, "long_fwd")
            img_a_t3, gen_a_t3_ms = _dit(recv_long, ctx_long_text, ctx_long_img, f"{edit_p} (turn 3)", sd=61)
            sha_a_t3 = pil_sha256(img_a_t3)
            del img_a_t3
            _barrier()
            m_long_back_ms, _ = _ship_ctx(recv_long, 0, "long_back")
            del recv_long
            _barrier()

        # Path B on Rank 0 via TriPool-VMM
        r0_results: dict[str, Any] = {}
        if rank == 0:
            pager = LayerExpertPager(
                build_bagel_expert_partition(pipeline, role="generation", super_handle_mib=64, wrap_vae=True),
                numa_node=0,
            )
            pager.offload_to_host_mirror()
            vmm = TriPoolVMM(
                device=0, super_pool_mib=16384, fine_kv_pool_mib=512, super_handle_mib=64,
                transient_va_gib=16, kv_va_gib=8, allow_overflow=False,
            )
            pager.bind_vmm(vmm, initial_alpha=0.75)
            pager.set_residency_alpha(1.0)
            with pager.generation_mode(prefetch_all=True):
                _ = _dit(ctx_t0_main, None, ctx_t0_img, prompt0, st=2)

            pager.set_residency_alpha(0.50)
            torch.cuda.synchronize(device)
            with pager.generation_mode(prefetch_all=True):
                img_b_t0, gen_b_t0_ms = _dit(ctx_t0_main, None, ctx_t0_img, prompt0)
            sha_b_t0 = pil_sha256(img_b_t0)
            del img_b_t0

            pager.set_residency_alpha(0.75)
            torch.cuda.synchronize(device)
            with pager.generation_mode(prefetch_all=True):
                img_b_t3, gen_b_t3_ms = _dit(ctx_long_main, ctx_long_text, ctx_long_img, f"{edit_p} (turn 3)", sd=61)
            sha_b_t3 = pil_sha256(img_b_t3)
            del img_b_t3

            pager.set_residency_alpha(1.0)
            with pager.generation_mode(prefetch_all=True):
                _, gen_local_t0_ms = _dit(ctx_t0_main, None, ctx_t0_img, prompt0)
                _, gen_local_t3_ms = _dit(ctx_long_main, ctx_long_text, ctx_long_img, f"{edit_p} (turn 3)", sd=61)

            r0_results = {
                "t0_ctx_mib": round(bagel_ctx_nbytes(ctx_t0_main) / MIB, 2),
                "long_ctx_mib": round(bagel_ctx_nbytes(ctx_long_main) / MIB, 2),
                "long_seq_len": int(ctx_long_main["past_key_values"].seq_lens),
                "path_b_t0_gen_ms": round(gen_b_t0_ms, 2),
                "path_b_t0_morph_overhead_ms": round(max(0.0, gen_b_t0_ms - gen_local_t0_ms), 2),
                "path_b_t0_sha256": sha_b_t0,
                "path_b_t3_gen_ms": round(gen_b_t3_ms, 2),
                "path_b_t3_morph_overhead_ms": round(max(0.0, gen_b_t3_ms - gen_local_t3_ms), 2),
                "path_b_t3_sha256": sha_b_t3,
                "m_t0_ship_ms": m_t0_ms, "m_t0_ship_gbps": m_t0_gbps,
                "m_long_ship_fwd_ms": m_long_fwd_ms, "m_long_ship_fwd_gbps": m_long_fwd_gbps,
                "m_long_ship_back_ms": m_long_back_ms, "m_long_ship_gamma2_ms": round(m_long_fwd_ms + m_long_back_ms, 2),
            }

        _barrier()
        if rank == 1:
            store.set("r1_info", json.dumps({
                "ref_t0_sha": ref_t0_sha, "ref_t3_sha": ref_t3_sha, "sha_a_t0": sha_a_t0, "sha_a_t3": sha_a_t3,
                "gen_a_t0_ms": round(gen_a_t0_ms, 2), "gen_a_t3_ms": round(gen_a_t3_ms, 2),
                "stock_t0_gen_ms": round(stock_t0_gen_ms, 2), "stock_t3_gen_ms": round(stock_t3_gen_ms, 2),
            }).encode("utf-8"))
        else:
            r0, r1 = r0_results, json.loads(store.get("r1_info").decode("utf-8"))
            live_topo = probe_live_topology(quick_p2p_mib=64)
            router = DualPathMorphRouter(live_topo)
            dec_short = router.decide(
                CPTGRequestSpec(
                    req_id="turn0-short", src_gpu=0, architecture="tight_mot",
                    kv_bytes=int(r0["t0_ctx_mib"] * MIB), dit_step1_ms=340.0, interleaved_roundtrip_gamma=1,
                ),
                {
                    0: WorkerState(gpu_id=0, role="und", expert_alpha=0.50, kv_free_bytes=16 * GIB),
                    1: WorkerState(gpu_id=1, role="gen", expert_alpha=1.00, kv_free_bytes=16 * GIB),
                },
            )
            dec_long = router.decide(
                CPTGRequestSpec(
                    req_id="turn3-long", src_gpu=0, architecture="tight_mot",
                    kv_bytes=int(r0["long_ctx_mib"] * MIB), dit_step1_ms=340.0, interleaved_roundtrip_gamma=2,
                ),
                {
                    0: WorkerState(gpu_id=0, role="hybrid", expert_alpha=0.75, kv_free_bytes=16 * GIB),
                    1: WorkerState(gpu_id=1, role="gen", expert_alpha=1.00, kv_free_bytes=16 * GIB),
                },
            )
            write_json_report(Path(out_file), {
                "t0_short_kv": {
                    "kv_mib": r0["t0_ctx_mib"], "router_decision": dec_short.path, "router_dst_gpu": dec_short.dst_gpu,
                    "path_a_ship_ms": r0["m_t0_ship_ms"], "path_a_bw_gbps": r0["m_t0_ship_gbps"],
                    "path_b_morph_overhead_ms": r0["path_b_t0_morph_overhead_ms"],
                    "path_a_bit_exact": r1["sha_a_t0"] == r1["ref_t0_sha"],
                    "path_b_bit_exact": r0["path_b_t0_sha256"] == r1["ref_t0_sha"],
                },
                "t3_long_interleaved_kv": {
                    "seq_len": r0["long_seq_len"], "kv_mib": r0["long_ctx_mib"],
                    "router_decision": dec_long.path, "router_dst_gpu": dec_long.dst_gpu,
                    "path_a_gamma2_ship_ms": r0["m_long_ship_gamma2_ms"], "path_a_bw_gbps": r0["m_long_ship_fwd_gbps"],
                    "path_b_morph_overhead_ms": r0["path_b_t3_morph_overhead_ms"],
                    "path_a_bit_exact": r1["sha_a_t3"] == r1["ref_t3_sha"],
                    "path_b_bit_exact": r0["path_b_t3_sha256"] == r1["ref_t3_sha"],
                },
            })
        _barrier()
    finally:
        if mesh is not None:
            mesh.close()
        if pager is not None:
            pager.close()
        if vmm is not None:
            vmm.shutdown()


def _test3_mixed_cptg_burst(topo: ClusterTopologyProfile) -> dict[str, Any]:
    router = DualPathMorphRouter(topo, pacer=HalfNodeH2DPacer(topo, max_concurrent_per_half=1))
    workers = {
        0: WorkerState(gpu_id=0, role="und", expert_alpha=0.00, kv_free_bytes=16 * GIB),
        1: WorkerState(gpu_id=1, role="gen", expert_alpha=1.00, kv_free_bytes=16 * GIB),
        2: WorkerState(gpu_id=2, role="hybrid", expert_alpha=0.75, kv_free_bytes=16 * GIB),
        3: WorkerState(gpu_id=3, role="gen", expert_alpha=1.00, kv_free_bytes=16 * GIB),
        4: WorkerState(gpu_id=4, role="und", expert_alpha=0.00, kv_free_bytes=16 * GIB),
        5: WorkerState(gpu_id=5, role="gen", expert_alpha=1.00, kv_free_bytes=16 * GIB),
        6: WorkerState(gpu_id=6, role="hybrid", expert_alpha=0.50, kv_free_bytes=16 * GIB),
        7: WorkerState(gpu_id=7, role="gen", expert_alpha=1.00, kv_free_bytes=16 * GIB),
    }
    burst = [
        CPTGRequestSpec(req_id="req0_bagel_t0_short", src_gpu=0, architecture="tight_mot", kv_bytes=4 * MIB, dit_step1_ms=287.0),
        CPTGRequestSpec(req_id="req1_internvl_u_bridge", src_gpu=0, architecture="bridge_mllm_dit", bridge_bytes=24 * MIB, kv_bytes=2 * GIB, dit_step1_ms=310.0, interleaved_roundtrip_gamma=2),
        CPTGRequestSpec(req_id="req2_bagel_t4_long", src_gpu=2, architecture="tight_mot", kv_bytes=1950 * MIB, dit_step1_ms=340.0, interleaved_roundtrip_gamma=2),
        CPTGRequestSpec(req_id="req3_bagel_1024px", src_gpu=6, architecture="tight_mot", kv_bytes=1200 * MIB, dit_step1_ms=1650.0, resolution=1024, interleaved_roundtrip_gamma=2),
        CPTGRequestSpec(req_id="req4_internvl_u_h1", src_gpu=4, architecture="bridge_mllm_dit", bridge_bytes=32 * MIB, kv_bytes=3 * GIB, dit_step1_ms=310.0, interleaved_roundtrip_gamma=2),
        CPTGRequestSpec(req_id="req6_bagel_t0_spill", src_gpu=4, architecture="tight_mot", kv_bytes=6 * MIB, dit_step1_ms=287.0),
        CPTGRequestSpec(req_id="req7_bagel_1024_h0", src_gpu=0, architecture="tight_mot", kv_bytes=1500 * MIB, dit_step1_ms=1650.0, resolution=1024, interleaved_roundtrip_gamma=2),
        CPTGRequestSpec(req_id="req5_bagel_t3_long_h1", src_gpu=4, architecture="tight_mot", kv_bytes=2100 * MIB, dit_step1_ms=340.0, interleaved_roundtrip_gamma=2),
    ]
    decs = router.route_batch(burst, workers)
    return {
        "decisions": [
            {"req_id": d.req_id, "path": d.path, "src_gpu": d.src_gpu, "dst_gpu": d.dst_gpu,
             "t_ship_ms": d.t_ship_ms, "t_morph_ms": d.t_morph_ms, "reason": d.reason}
            for d in decs
        ],
        "bridge_all_shipped": all(d.path == "state_ship" for d in decs if "internvl" in d.req_id),
        "short_all_shipped": all(d.path == "state_ship" for d in decs if "_t0_" in d.req_id),
        "long_and_1024_all_in_place": all(d.path == "in_place_morph" for d in decs if ("_long" in d.req_id or "_1024" in d.req_id)),
    }


def run_validation(model_dir: Path, output_dir: Path, steps: int = 20) -> dict[str, Any]:
    import torch
    import torch.multiprocessing as mp

    output_dir.mkdir(parents=True, exist_ok=True)
    nv_dir = Path("/proc/driver/nvidia/gpus")
    gpu_count = len(list(nv_dir.iterdir())) if nv_dir.exists() else int(torch.cuda.device_count())
    if gpu_count < 8:
        raise RuntimeError(f"Module 2 8-GPU validation requires 8 CUDA devices, saw {gpu_count}")

    test1_json, test2_json = output_dir / "_tmp_test1_8gpu.json", output_dir / "_tmp_test2_dualpath.json"
    mp.spawn(_test1_worker, args=(8, find_free_tcp_port(), 12_544 * MIB, str(test1_json)), nprocs=8, join=True)
    test1_res = json.loads(test1_json.read_text(encoding="utf-8"))
    test1_json.unlink(missing_ok=True)

    mp.spawn(_test2_dualpath_worker, args=(2, find_free_tcp_port(), str(model_dir), steps, str(test2_json)), nprocs=2, join=True)
    test2_res = json.loads(test2_json.read_text(encoding="utf-8"))
    test2_json.unlink(missing_ok=True)

    topo = probe_live_topology(quick_p2p_mib=128)
    topo.half_groups = [
        replace(
            grp,
            aggregate_h2d_gbps=float(test1_res["unpaced_4gpu_half0_agg_gbps"]),
            solo_h2d_gbps=float(test1_res["paced_dual_half_per_gpu_gbps"]),
        )
        for grp in topo.half_groups
    ]
    test3_res = _test3_mixed_cptg_burst(topo)
    t0, t3 = test2_res["t0_short_kv"], test2_res["t3_long_interleaved_kv"]
    is_nvlink = float(topo.effective_p2p_gbps(0, 1)) >= 40.0
    if is_nvlink:
        all_pass = (
            test1_res["all_inodes_matched"] and test1_res["all_sentinels_matched"]
            and test1_res["host_ram_savings_x"] == 4.0 and test1_res["paced_dual_half_per_gpu_gbps"] > 0.0
            and t0["path_a_bit_exact"] and t0["path_b_bit_exact"] and t0["router_decision"] == "state_ship"
            and t3["path_a_bit_exact"] and t3["path_b_bit_exact"]
            and t3["router_decision"] in ("state_ship", "in_place_morph")
            and test3_res["bridge_all_shipped"] and test3_res["short_all_shipped"]
        )
    else:
        all_pass = (
            test1_res["all_inodes_matched"] and test1_res["all_sentinels_matched"]
            and test1_res["host_ram_savings_x"] == 4.0 and test1_res["h2d_per_gpu_speedup_x"] >= 2.5
            and t0["path_a_bit_exact"] and t0["path_b_bit_exact"] and t0["router_decision"] == "state_ship"
            and t0["path_a_ship_ms"] < t0["path_b_morph_overhead_ms"]
            and t3["path_a_bit_exact"] and t3["path_b_bit_exact"] and t3["router_decision"] == "in_place_morph"
            and t3["path_b_morph_overhead_ms"] < t3["path_a_gamma2_ship_ms"]
            and test3_res["bridge_all_shipped"] and test3_res["short_all_shipped"] and test3_res["long_and_1024_all_in_place"]
        )
    report = {
        "schema": "morphserve.phase1.module2.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_dir": str(model_dir), "steps": steps,
        "interconnect_class": "nvlink" if is_nvlink else "pcie",
        "live_topology": topo.to_dict(),
        "test1_shared_numa_memfd_and_h2d_pacer": test1_res,
        "test2_bagel_dualpath_crossover": test2_res,
        "test3_mixed_cptg_8req_burst": test3_res,
        "status": "ok" if all_pass else "check_failed",
    }
    out_path = write_json_report(output_dir / "module2-report.json", report)
    print(f"wrote {out_path}", flush=True)
    print(
        "MODULE2_SUMMARY=" + json.dumps({
            "status": report["status"], "host_ram_savings_x": test1_res["host_ram_savings_x"],
            "unpaced_h2d_gbps": test1_res["unpaced_4gpu_half0_per_gpu_gbps"],
            "paced_h2d_gbps": test1_res["paced_dual_half_per_gpu_gbps"],
            "h2d_speedup_x": test1_res["h2d_per_gpu_speedup_x"],
            "t0_ship_ms": t0["path_a_ship_ms"], "t0_morph_ms": t0["path_b_morph_overhead_ms"],
            "t3_ship_gamma2_ms": t3["path_a_gamma2_ship_ms"], "t3_morph_ms": t3["path_b_morph_overhead_ms"],
        }, ensure_ascii=False),
        flush=True,
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MorphServe Module 2 (8-GPU Dual-Path Router) validation")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args(argv)
    return 0 if run_validation(args.model_dir, args.output_dir, steps=args.steps).get("status") == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
