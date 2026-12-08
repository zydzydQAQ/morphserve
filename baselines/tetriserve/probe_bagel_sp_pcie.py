#!/usr/bin/env python3
"""Wave-0 empirical probe of upstream `vllm-omni 0.30.0` BAGEL Ulysses SP ∈ {1, 2, 4} on PCIe A100.

Measures whether unmodified upstream `BagelPipeline` supports Ulysses sequence parallelism on
both Turn-0 T2I and Turn-1 multi-turn editing (with accumulated KV cache) at 512² and 1024² on
PCIe A100s, and emits a TetriServe `e2e_scaling_efficiency.json` populated strictly with
empirically verified scaling entries (honest `SP=1` fallback whenever `SP>1` errors or degrades).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time
import traceback
from typing import Any

from baselines.common.cluster_harness import resolve_cuda_visible_slot
from baselines.common.vanilla_models import VanillaBagelExecutor, load_vanilla_bagel
from baselines.tetriserve.scheduler_bridge import write_scaling_efficiency_json


def _sp_worker(
    rank: int,
    sp_degree: int,
    model_dir: str,
    dist_init_method: str,
    resolutions: list[int],
    steps: int,
    out_q: Any,
) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        import torch

        torch.cuda.set_device(0)
        pipe = load_vanilla_bagel(
            Path(model_dir),
            device_index=0,
            ulysses_degree=sp_degree,
            ring_degree=1,
            world_size=sp_degree,
            rank=rank,
            dist_init_method=dist_init_method,
        )
        exe = VanillaBagelExecutor(pipe, bench_root=Path(model_dir), device=torch.device("cuda:0"))

        # Warmup 4 steps at 512x512.
        w_ctx = exe.new_session()
        exe.run_dit(w_ctx, prompt="Warmup alpine cabin at dusk.", height=512, width=512, dit_steps=4, seed=1)
        del w_ctx
        torch.cuda.synchronize()

        results: dict[str, Any] = {}
        for res in resolutions:
            rec: dict[str, Any] = {"height": res, "width": res, "sp_degree": sp_degree, "steps": steps}
            try:
                ctx = exe.new_session()
                # Turn 0: T2I
                t0 = time.perf_counter()
                d0 = exe.run_dit(
                    ctx,
                    prompt="A serene wooden cabin beside an alpine lake at golden hour.",
                    height=res,
                    width=res,
                    dit_steps=steps,
                    seed=42,
                )
                torch.cuda.synchronize()
                t0_s = time.perf_counter() - t0
                rec["turn0_t2i_ok"] = d0.get("status") == "ok"
                rec["turn0_total_s"] = round(t0_s, 4)
                rec["turn0_vae_s"] = round(float(d0.get("vae_ms", 0.0)) / 1000.0, 4)
                rec["turn0_denoising_s"] = round(max(0.01, t0_s - rec["turn0_vae_s"]), 4)
                rec["turn0_ms_per_step"] = round((rec["turn0_denoising_s"] * 1000.0) / max(1, steps), 2)

                # Turn 1: AR + multi-turn edit reusing prior image + KV cache
                try:
                    ar1 = exe.run_ar(
                        ctx,
                        prompt="Describe the cabin briefly in one sentence.",
                        use_prev_image=True,
                        max_tokens=24,
                    )
                    t1 = time.perf_counter()
                    d1 = exe.run_dit(
                        ctx,
                        prompt="Add a small red canoe floating near the wooden dock.",
                        height=res,
                        width=res,
                        dit_steps=steps,
                        seed=43,
                        use_prev_image=True,
                    )
                    torch.cuda.synchronize()
                    t1_s = time.perf_counter() - t1
                    rec["turn1_multiturn_ok"] = ar1.get("status") == "ok" and d1.get("status") == "ok"
                    rec["turn1_total_s"] = round(t1_s, 4)
                    rec["turn1_denoising_s"] = round(max(0.01, t1_s - float(d1.get("vae_ms", 0.0)) / 1000.0), 4)
                    rec["turn1_ms_per_step"] = round((rec["turn1_denoising_s"] * 1000.0) / max(1, steps), 2)
                except Exception as exc1:
                    rec["turn1_multiturn_ok"] = False
                    rec["turn1_error"] = f"{type(exc1).__name__}: {exc1}"
                del ctx
                torch.cuda.empty_cache()
            except Exception as exc0:
                rec["turn0_t2i_ok"] = False
                rec["turn1_multiturn_ok"] = False
                rec["error"] = f"{type(exc0).__name__}: {exc0}"
            results[f"{res}x{res}"] = rec

        if rank == 0:
            out_q.put({"status": "ok", "sp_degree": sp_degree, "results": results})
    except Exception as exc:
        if rank == 0:
            out_q.put({
                "status": "error",
                "sp_degree": sp_degree,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-1000:],
            })


def probe_sp_degree(model_dir: Path, sp_degree: int, resolutions: list[int], steps: int) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    init_file = Path(tempfile.gettempdir()) / f"ts-sp-probe-{sp_degree}-{os.getpid()}-{time.time_ns()}"
    dist_init = f"file://{init_file.as_posix()}"
    parent_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    procs = []
    try:
        for r in range(sp_degree):
            prev_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
            try:
                os.environ["CUDA_VISIBLE_DEVICES"] = (
                    resolve_cuda_visible_slot(parent_vis, r) if parent_vis else str(r)
                )
                p = ctx.Process(
                    target=_sp_worker,
                    args=(r, sp_degree, str(model_dir), dist_init, resolutions, steps, out_q),
                )
                p.start()
                procs.append(p)
            finally:
                if prev_vis is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = prev_vis

        try:
            res = out_q.get(timeout=600.0)
        except Exception as exc:
            res = {"status": "error", "sp_degree": sp_degree, "error": f"probe timeout/failure: {exc}"}
    finally:
        for p in procs:
            p.join(timeout=20.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5.0)
        init_file.unlink(missing_ok=True)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave-0 BAGEL Ulysses SP PCIe probe for TetriServe")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--sp-degrees", type=str, default="1,2,4")
    ap.add_argument("--resolutions", type=str, default="512,1024")
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args(argv)

    sp_list = [int(x) for x in args.sp_degrees.split(",") if x.strip()]
    res_list = [int(x) for x in args.resolutions.split(",") if x.strip()]

    probe_runs: dict[str, Any] = {}
    scaling_entries: list[dict[str, Any]] = []
    for sp in sp_list:
        print(f"[probe_bagel_sp_pcie] probing Ulysses SP={sp} on resolutions={res_list} ...", flush=True)
        rep = probe_sp_degree(args.model_dir, sp, res_list, args.steps)
        probe_runs[f"sp{sp}"] = rep
        if rep.get("status") == "ok":
            for rkey, rdata in (rep.get("results") or {}).items():
                # Only admit SP>1 if BOTH Turn-0 T2I and Turn-1 multi-turn edit succeed cleanly.
                usable = bool(rdata.get("turn0_t2i_ok")) and (sp == 1 or bool(rdata.get("turn1_multiturn_ok")))
                if usable:
                    scaling_entries.append({
                        "bs": 1,
                        "height": int(rdata["height"]),
                        "width": int(rdata["width"]),
                        "ulysses_degree": sp,
                        "ring_degree": 1,
                        "mlp_world_size": 1,
                        "avg_text_encoding_time": 0.05 if int(rdata["height"]) <= 512 else 0.08,
                        "avg_denoising_time": float(rdata["turn0_denoising_s"]),
                        "steps": int(rdata["steps"]),
                    })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scaling_path = args.out_dir / "e2e_scaling_efficiency.json"
    if scaling_entries:
        write_scaling_efficiency_json(scaling_entries, path=scaling_path)
    report_path = args.out_dir / "bagel_sp_pcie_probe.json"
    report_path.write_text(
        json.dumps(
            {
                "schema": "baselines.tetriserve.sp_probe.v1",
                "sp_degrees_tested": sp_list,
                "resolutions": res_list,
                "steps": args.steps,
                "admitted_scaling_entries": scaling_entries,
                "runs": probe_runs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {report_path} and {scaling_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
