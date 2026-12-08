"""Faithful upstream `vLLM-Omni 0.30.0` serving baseline driver (Decision 3).

Spawns unmodified upstream `vllm serve <model_dir> --omni --deploy-config <yaml>` HTTP
servers across GPUs:
- `vllm_omni`: N × 1-GPU replicas using official `vllm_omni/deploy/bagel_single_stage.yaml`.
- `vllm_omni_twostage`: (N // 2) × 2-GPU disaggregated replicas using official
  `vllm_omni/deploy/bagel.yaml` (Stage 0 Thinker + Stage 1 DiT + `SharedMemoryConnector`).

An async least-loaded HTTP client sends OpenAI `/v1/chat/completions` requests (with
SSE streaming for AR TTFT/TPOT measurement and `modalities=["image"]` for DiT turns),
sleeping user `think_time` strictly client-side so think time never stalls any GPU server.

Injects ONLY a minimal temporary `sitecustomize.py` into spawned `vllm serve` processes to
apply the symmetric upstream `vllm-omni 0.30.0` ViT `nhwpqc` patchify & `post_layernorm`
crash-fix (and optional PyTorch quota cap when running constrained-HBM regimes). ZERO
Crossfade engine code is imported or executed.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from crossfade.protocol import SessionResult, SessionSpec, TurnMetrics
from crossfade.telemetry import GpuNvmlPoller, is_oom_exception
from eval.metrics import OperatorSloProfile, RunReport
from eval.workloads import WorkloadSuite

from ..common.cluster_harness import (
    MIB,
    BaselineRunConfig,
    build_baseline_report,
    make_think_time_fn,
    resolve_cuda_visible_slot,
)

_SITECUSTOMIZE_TEMPLATE = '''"""Ephemeral symmetric upstream vllm-omni 0.30.0 ViT crash-fix hook (no Crossfade)."""
import os

def _install_hooks():
    quota_mib = float(os.environ.get("BL_VLLM_OMNI_QUOTA_MIB", "0") or "0")
    reserve_mib = float(os.environ.get("BL_VLLM_OMNI_RESERVE_MIB", "1280") or "1280")
    if quota_mib > 0.0:
        try:
            import torch
            if torch.cuda.is_available():
                for idx in range(torch.cuda.device_count()):
                    total_b = int(torch.cuda.get_device_properties(idx).total_memory)
                    cap_b = max(512 * 1024 * 1024, int((quota_mib - reserve_mib) * 1024 * 1024))
                    frac = max(0.05, min(1.0, float(cap_b) / float(max(1, total_b))))
                    torch.cuda.set_per_process_memory_fraction(frac, device=idx)
        except Exception:
            pass

    try:
        import torch
        import vllm_omni.diffusion.models.bagel.bagel_transformer as bt

        if not getattr(bt, "_bl_patchify_fixed", False):
            def _patchify_pqc(imgs, p):
                is_batch = imgs.ndim == 4
                if not is_batch:
                    imgs = imgs.unsqueeze(0)
                x = imgs.reshape(imgs.shape[0], 3, imgs.shape[2] // p, p, imgs.shape[3] // p, p)
                x = torch.einsum("nchpwq->nhwpqc", x).reshape(imgs.shape[0], -1, 3 * p * p)
                return x if is_batch else x.squeeze(0)
            bt.patchify = _patchify_pqc
            bt._bl_patchify_fixed = True

        # Ensure SigLIP ViT post_layernorm is applied symmetrically after vision_model forward.
        bagel_cls = getattr(bt, "Bagel", None)
        if bagel_cls is not None and not getattr(bagel_cls, "_bl_vit_ln_fixed", False):
            orig_init = bagel_cls.__init__
            def _wrapped_init(self, *a, **kw):
                orig_init(self, *a, **kw)
                vit = getattr(self, "vit_model", None)
                post_ln = getattr(getattr(vit, "vision_model", None), "post_layernorm", None) if vit is not None else None
                if vit is not None and post_ln is not None and not getattr(vit, "_bl_post_ln_fixed", False):
                    orig_fwd = vit.forward
                    vit.forward = lambda *fa, **fkw: post_ln(orig_fwd(*fa, **fkw))
                    vit._bl_post_ln_fixed = True
            bagel_cls.__init__ = _wrapped_init
            bagel_cls._bl_vit_ln_fixed = True
    except Exception:
        pass

_install_hooks()
'''


def resolve_vllm_omni_deploy_config(filename: str) -> Path:
    """Locate an official built-in `vllm_omni/deploy/<filename>` YAML."""
    explicit = Path(filename)
    if explicit.is_file():
        return explicit
    candidates: list[Path] = []
    spec = importlib.util.find_spec("vllm_omni")
    if spec is not None and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            candidates.append(Path(loc) / "deploy" / filename)
    candidates.append(Path("/usr/local/lib/python3.12/dist-packages/vllm_omni/deploy") / filename)
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"official vllm_omni deploy config {filename!r} not found in {candidates}")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _image_path_to_data_url(path: Path) -> str:
    from PIL import Image

    with Image.open(path) as raw:
        im = raw.convert("RGB")
        im.load()
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _find_data_image_url(value: Any) -> str | None:
    if isinstance(value, dict):
        for k, v in value.items():
            if k == "url" and isinstance(v, str) and v.startswith("data:image/"):
                return v
            if k == "b64_json" and isinstance(v, str) and v:
                return "data:image/png;base64," + v
            found = _find_data_image_url(v)
            if found:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _find_data_image_url(item)
            if found:
                return found
    return None


def _extract_choice_text(body: dict[str, Any]) -> str:
    choices = body.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or choices[0].get("delta") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and item.get("text"):
                parts.append(str(item["text"]))
        return "".join(parts)
    return ""


def parse_kv_transfer_log(text: str) -> dict[str, Any]:
    """Parse official upstream `vllm-omni` SharedMemoryConnector KV transfer log lines."""
    transfers = [
        {"request_id": rid, "bytes": int(b), "seconds": float(s)}
        for rid, b, s in re.findall(r"KV transfer OK: (\S+?), (\d+) bytes across [^,]+, ([0-9.]+)s", text)
    ]
    serializes = [
        {"request_id": rid, "ms": float(ms)}
        for rid, ms in re.findall(r"KV cache serialized for (\S+) in ([0-9.]+) ms", text)
    ]
    return {
        "transfer_count": len(transfers),
        "total_transfer_mib": round(sum(x["bytes"] for x in transfers) / MIB, 2),
        "total_transfer_seconds": round(sum(x["seconds"] for x in transfers), 4),
        "total_serialize_seconds": round(sum(x["ms"] for x in serializes) / 1000.0, 4),
    }


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_post_chat_sync(
    url: str,
    payload: dict[str, Any],
    *,
    stream_sse: bool,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Send synchronous OpenAI `/v1/chat/completions` POST (run inside worker thread)."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout_s) as resp:
            ctype = str(resp.headers.get("Content-Type", "")).lower()
            if stream_sse and "text/event-stream" in ctype:
                stamps: list[float] = []
                pieces: list[str] = []
                data_img: str | None = None
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    chunk_s = line[5:].strip()
                    if chunk_s == "[DONE]":
                        break
                    try:
                        chunk = json.loads(chunk_s)
                    except json.JSONDecodeError:
                        continue
                    txt = _extract_choice_text(chunk)
                    if txt:
                        stamps.append(time.perf_counter())
                        pieces.append(txt)
                    if data_img is None:
                        data_img = _find_data_image_url(chunk)
                total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if stamps:
                    ttft_ms = round(max(0.0, (stamps[0] - t0) * 1000.0), 2)
                    tpots = [
                        round(max(0.0, (stamps[i] - stamps[i - 1]) * 1000.0), 2)
                        for i in range(1, len(stamps))
                    ]
                else:
                    ttft_ms, tpots = total_ms, []
                return {
                    "status": "ok",
                    "text": "".join(pieces),
                    "image_url": data_img,
                    "ttft_ms": ttft_ms,
                    "tpots_ms": tpots,
                    "elapsed_ms": total_ms,
                }

            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            txt = _extract_choice_text(body)
            data_img = _find_data_image_url(body)
            comp_toks = int(((body.get("usage") or {}).get("completion_tokens")) or 0)
            if comp_toks <= 0 and txt:
                comp_toks = max(1, len(txt.split()))
            # When upstream single-stage returns non-streaming JSON for text, estimate per-token cleanly.
            if stream_sse and comp_toks > 1:
                per_tok = round(total_ms / float(comp_toks), 2)
                ttft_ms = per_tok
                tpots = [per_tok] * (comp_toks - 1)
            else:
                ttft_ms = total_ms
                tpots = []
            return {
                "status": "ok",
                "text": txt,
                "image_url": data_img,
                "ttft_ms": ttft_ms,
                "tpots_ms": tpots,
                "elapsed_ms": total_ms,
                "usage": body.get("usage"),
            }
    except urllib.error.HTTPError as err:
        err_txt = err.read().decode("utf-8", errors="replace")[:1200]
        is_oom = "out of memory" in err_txt.lower() or "oom" in err_txt.lower()
        return {
            "status": "oom" if is_oom else "error",
            "error": f"HTTP {err.code}: {err_txt}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except Exception as exc:
        return {
            "status": "oom" if is_oom_exception(exc) else "error",
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


@dataclass
class _VllmServerInstance:
    instance_id: int
    gpu_slots: tuple[int, ...]
    port: int
    master_port: int
    proc: subprocess.Popen[Any]
    log_path: Path
    log_fh: Any


class VllmOmniServerCluster:
    """Manages K official `vllm serve --omni` subprocesses with isolated CUDA devices."""

    def __init__(
        self,
        *,
        model_dir: Path,
        deploy_config: Path,
        num_gpus: int,
        gpus_per_instance: int,
        quota_mib: float | None = None,
        log_dir: Path | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.deploy_config = Path(deploy_config)
        self.num_gpus = max(1, int(num_gpus))
        self.gpus_per_instance = max(1, int(gpus_per_instance))
        self.quota_mib = quota_mib
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="bl_vllm_omni_"))
        self.log_dir = Path(log_dir) if log_dir is not None else (self._tmp_dir / "logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.instances: list[_VllmServerInstance] = []
        self._pollers: list[GpuNvmlPoller] = []

    def _write_sitecustomize(self) -> Path:
        hook_dir = self._tmp_dir / "sitehook"
        hook_dir.mkdir(parents=True, exist_ok=True)
        (hook_dir / "sitecustomize.py").write_text(_SITECUSTOMIZE_TEMPLATE, encoding="utf-8")
        return hook_dir

    def _materialize_deploy_config(self) -> Path:
        """For 2-GPU `bagel.yaml`, follow official dual-GPU instructions (Stage 1 `devices: "1"`)."""
        if self.gpus_per_instance < 2:
            return self.deploy_config
        txt = self.deploy_config.read_text(encoding="utf-8")
        lines = txt.splitlines()
        cur_stage: int | None = None
        out_lines: list[str] = []
        for line in lines:
            m_stage = re.match(r"^\s*-\s*stage_id:\s*(\d+)\s*$", line)
            if m_stage:
                cur_stage = int(m_stage.group(1))
            if cur_stage == 0 and re.match(r"^\s*max_num_batched_tokens\s*:", line):
                indent = line[: len(line) - len(line.lstrip())]
                out_lines.append(f"{indent}max_num_batched_tokens: 16384")
                out_lines.append(f"{indent}max_model_len: 16384")
                continue
            if cur_stage == 0 and re.match(r"^\s*gpu_memory_utilization\s*:", line):
                indent = line[: len(line) - len(line.lstrip())]
                out_lines.append(f"{indent}gpu_memory_utilization: 0.90")
                continue
            if cur_stage == 1 and re.match(r"^\s*devices\s*:", line):
                indent = line[: len(line) - len(line.lstrip())]
                out_lines.append(f'{indent}devices: "1"')
                continue
            out_lines.append(line)
        dst = self._tmp_dir / f"dual_gpu_{self.deploy_config.name}"
        dst.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        return dst

    def start(self, *, ready_timeout_s: float = 900.0) -> list[str]:
        if self.num_gpus < self.gpus_per_instance:
            raise ValueError(
                f"need at least {self.gpus_per_instance} GPUs per vllm-omni instance, got num_gpus={self.num_gpus}"
            )
        num_inst = self.num_gpus // self.gpus_per_instance
        hook_dir = self._write_sitecustomize()
        eff_deploy_cfg = self._materialize_deploy_config()
        parent_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")

        # Start NVML pollers across all assigned GPUs.
        for g in range(num_inst * self.gpus_per_instance):
            try:
                vis_tok = resolve_cuda_visible_slot(parent_vis, g)
                dev_i = int(vis_tok) if vis_tok.isdigit() else g
                p = GpuNvmlPoller(device=dev_i, rank=g)
                p.start()
                self._pollers.append(p)
            except Exception:
                pass

        used_ports: set[int] = set()

        def _alloc_port() -> int:
            for _ in range(32):
                p = _find_free_port()
                if p not in used_ports:
                    used_ports.add(p)
                    return p
            raise RuntimeError("failed to allocate unique local port")

        for idx in range(num_inst):
            slots = tuple(range(idx * self.gpus_per_instance, (idx + 1) * self.gpus_per_instance))
            vis_str = ",".join(resolve_cuda_visible_slot(parent_vis, s) for s in slots)
            port = _alloc_port()
            mport = _alloc_port()
            dist_port = _alloc_port()
            log_path = self.log_dir / f"vllm_omni_inst{idx}.log"
            log_fh = log_path.open("w", encoding="utf-8", buffering=1)

            cmd = [
                "vllm",
                "serve",
                str(self.model_dir),
                "--omni",
                "--port",
                str(port),
                "--deploy-config",
                str(eff_deploy_cfg),
                "--omni-master-address",
                "127.0.0.1",
                "--omni-master-port",
                str(mport),
            ]
            env = os.environ.copy()
            for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
                env.pop(k, None)
            prev_pp = env.get("PYTHONPATH", "")
            env.update({
                "CUDA_VISIBLE_DEVICES": vis_str,
                "PYTHONPATH": f"{hook_dir}:{prev_pp}" if prev_pp else str(hook_dir),
                "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": str(dist_port),
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "VLLM_LOGGING_LEVEL": "INFO",
            })
            if self.quota_mib is not None and float(self.quota_mib) > 0.0:
                env["BL_VLLM_OMNI_QUOTA_MIB"] = str(float(self.quota_mib))

            proc = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            self.instances.append(
                _VllmServerInstance(
                    instance_id=idx,
                    gpu_slots=slots,
                    port=port,
                    master_port=mport,
                    proc=proc,
                    log_path=log_path,
                    log_fh=log_fh,
                )
            )

        # Wait until all instances pass /health.
        deadline = time.monotonic() + float(ready_timeout_s)
        ready_set: set[int] = set()
        while len(ready_set) < len(self.instances):
            if time.monotonic() >= deadline:
                tails = {
                    inst.instance_id: "\n".join(
                        inst.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
                    )
                    for inst in self.instances
                    if inst.instance_id not in ready_set
                }
                self.shutdown()
                raise TimeoutError(f"vllm-omni startup timed out after {ready_timeout_s}s; tails={tails}")
            for inst in self.instances:
                if inst.instance_id in ready_set:
                    continue
                if inst.proc.poll() is not None:
                    tail = "\n".join(
                        inst.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]
                    )
                    self.shutdown()
                    raise RuntimeError(
                        f"vllm-omni instance {inst.instance_id} exited rc={inst.proc.returncode}:\n{tail}"
                    )
                try:
                    with _NO_PROXY_OPENER.open(f"http://127.0.0.1:{inst.port}/health", timeout=3) as resp:
                        if resp.status == 200:
                            ready_set.add(inst.instance_id)
                except Exception:
                    pass
            if len(ready_set) < len(self.instances):
                time.sleep(2.0)

        return [f"http://127.0.0.1:{inst.port}/v1/chat/completions" for inst in self.instances]

    def collect_stats(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        worker_stats: list[dict[str, Any]] = []
        for idx, poller in enumerate(self._pollers):
            snap = poller.snapshot()
            worker_stats.append({
                "rank": idx,
                "peak_reserved_mib": 0.0,
                "peak_nvml_mib": float(snap.get("peak_used_mib", 0.0)),
                "vmm_pool_mib": 0.0,
            })
        kv_transfers: list[dict[str, Any]] = []
        for inst in self.instances:
            if inst.log_path.is_file():
                kv_transfers.append({
                    "instance_id": inst.instance_id,
                    **parse_kv_transfer_log(inst.log_path.read_text(encoding="utf-8", errors="replace")),
                })
        return worker_stats, {
            "num_vllm_instances": len(self.instances),
            "gpus_per_instance": self.gpus_per_instance,
            "deploy_config": str(self.deploy_config),
            "shm_kv_transfer_stats": kv_transfers,
        }

    def shutdown(self) -> None:
        for poller in self._pollers:
            try:
                poller.stop()
            except Exception:
                pass
        for inst in self.instances:
            try:
                if inst.proc.poll() is None:
                    os.killpg(inst.proc.pid, signal.SIGTERM)
            except Exception:
                pass
        for inst in self.instances:
            try:
                if inst.proc.poll() is None:
                    inst.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(inst.proc.pid, signal.SIGKILL)
                    inst.proc.wait(timeout=10)
                except Exception:
                    pass
            except Exception:
                pass
            try:
                inst.log_fh.close()
            except Exception:
                pass
        self.instances.clear()
        shutil.rmtree(self._tmp_dir, ignore_errors=True)


async def _dispatch_vllm_omni_async(
    cfg: BaselineRunConfig,
    suite: WorkloadSuite,
    endpoints: list[str],
    *,
    bench_root: Path,
    request_fn: Callable[[str, dict[str, Any], bool], dict[str, Any]] | None = None,
) -> tuple[list[SessionResult], float]:
    num_ep = max(1, len(endpoints))
    inflight = [0] * num_ep
    rr = [0]
    think_fn = make_think_time_fn(cfg)
    img_url_cache: dict[str, str] = {}

    def _pick_endpoint() -> int:
        cur = rr[0]
        best = min(range(num_ep), key=lambda i: (inflight[i], (i - cur) % num_ep))
        rr[0] = (best + 1) % num_ep
        return best

    def _load_img_url(rel_path: str) -> str:
        cached = img_url_cache.get(rel_path)
        if cached is not None:
            return cached
        p = Path(rel_path) if os.path.isabs(rel_path) else (bench_root / rel_path)
        url = _image_path_to_data_url(p)
        if len(img_url_cache) < 256:
            img_url_cache[rel_path] = url
        return url

    async def _send(ep_idx: int, payload: dict[str, Any], *, stream_sse: bool) -> dict[str, Any]:
        url = endpoints[ep_idx]
        inflight[ep_idx] += 1
        try:
            if request_fn is not None:
                res = await asyncio.to_thread(request_fn, url, payload, stream_sse)
            else:
                res = await asyncio.to_thread(_http_post_chat_sync, url, payload, stream_sse=stream_sse)
            return res
        finally:
            inflight[ep_idx] = max(0, inflight[ep_idx] - 1)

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
        messages: list[dict[str, Any]] = []
        last_img_url: str | None = None

        for idx, turn in enumerate(sess.turns):
            if idx > 0 and think_fn is not None:
                th_s = max(0.0, float(think_fn(sess.session_id, idx)))
                if th_s > 0.0:
                    t_th0 = time.perf_counter()
                    await asyncio.sleep(th_s)
                    res.think_time_ms += (time.perf_counter() - t_th0) * 1000.0

            plan = turn.modality_plan
            tm = TurnMetrics(
                turn_idx=turn.turn_idx,
                modality_plan=plan,
                height=turn.height,
                dit_steps=turn.dit_steps,
                has_image=bool(turn.image_paths or (turn.use_prev_image and last_img_url is not None)),
                num_images=len(turn.image_paths) + (1 if (turn.use_prev_image and last_img_url is not None) else 0),
            )
            content: list[dict[str, Any]] = [{"type": "text", "text": f"<|im_start|>{turn.prompt}<|im_end|>"}]
            if turn.use_prev_image and last_img_url is not None:
                content.append({"type": "image_url", "image_url": {"url": last_img_url}})
            for ip in turn.image_paths:
                if request_fn is not None and not (Path(ip).is_file() or (bench_root / ip).is_file()):
                    content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,mock_{ip}"}})
                else:
                    content.append({"type": "image_url", "image_url": {"url": _load_img_url(str(ip))}})
            messages.append({"role": "user", "content": content})

            if plan in ("ar_only", "cot_then_dit"):
                ep = _pick_endpoint()
                ar_payload = {
                    "messages": list(messages),
                    "modalities": ["text"],
                    "max_tokens": max(1, int(turn.max_ar_tokens)),
                    "temperature": 0.0,
                    "stream": True,
                }
                ar_out = await _send(ep, ar_payload, stream_sse=True)
                if ar_out.get("status") != "ok":
                    res.status = "oom" if ar_out.get("status") == "oom" else "error"
                    res.error = str(ar_out.get("error", "vllm_omni_ar_failed"))
                    tm.status = res.status
                    res.turns.append(tm)
                    break
                tm.ar_ttft_ms = float(ar_out.get("ttft_ms", 0.0))
                tm.ar_tpots_ms = [float(x) for x in (ar_out.get("tpots_ms") or ())]
                out_txt = str(ar_out.get("text") or "")
                res.ar_texts.append(out_txt)
                messages.append({"role": "assistant", "content": [{"type": "text", "text": out_txt or "OK."}]})

            if plan in ("cot_then_dit", "dit_edit", "dit_t2i"):
                tm.image_res = max(turn.height, turn.width)
                ep = _pick_endpoint()
                dit_payload = {
                    "messages": list(messages),
                    "modalities": ["image"],
                    "height": int(turn.height),
                    "width": int(turn.width),
                    "num_inference_steps": int(turn.dit_steps),
                    "seed": int(getattr(turn, "seed", 42 + turn.turn_idx)),
                    "cfg_text_scale": 4.0,
                    "cfg_img_scale": 1.5,
                    "cfg_interval": [0.4, 1.0],
                    "cfg_renorm_type": "global",
                    "cfg_renorm_min": 0.0,
                    "timestep_shift": 3.0,
                }
                dit_out = await _send(ep, dit_payload, stream_sse=False)
                if dit_out.get("status") != "ok":
                    res.status = "oom" if dit_out.get("status") == "oom" else "error"
                    res.error = str(dit_out.get("error", "vllm_omni_dit_failed"))
                    tm.status = res.status
                    res.turns.append(tm)
                    break
                tm.dit_ms = float(dit_out.get("elapsed_ms", 0.0))
                if dit_out.get("image_url"):
                    last_img_url = str(dit_out["image_url"])
                messages.append({"role": "assistant", "content": [{"type": "text", "text": "Generated image."}]})

            res.turns.append(tm)

        res.e2e_ms = round((time.perf_counter() - t_s0) * 1000.0, 2)
        res.active_jct_ms = round(max(0.0, res.e2e_ms - res.think_time_ms), 2)
        res.completed_offset_s = round(time.perf_counter() - t_base, 4)
        return res

    outcomes = list(await asyncio.gather(*(_run_session(s) for s in suite.sessions)))
    return outcomes, max(1e-6, time.perf_counter() - t_base)


def _run_vllm_omni_common(
    cfg: BaselineRunConfig,
    suite: WorkloadSuite,
    *,
    deploy_yaml_name: str,
    gpus_per_instance: int,
    profile: OperatorSloProfile | None = None,
    mock_request_fn: Callable[[str, dict[str, Any], bool], dict[str, Any]] | None = None,
) -> RunReport:
    if mock_request_fn is not None or cfg.model_family == "synthetic":
        num_ep = max(1, cfg.num_gpus // max(1, gpus_per_instance))
        endpoints = [f"mock://vllm-omni-{i}/v1/chat/completions" for i in range(num_ep)]

        def _default_mock(_url: str, payload: dict[str, Any], stream_sse: bool) -> dict[str, Any]:
            if stream_sse:
                n = max(1, int(payload.get("max_tokens", 8)))
                return {"status": "ok", "text": "mock_vllm_omni_text", "ttft_ms": 20.0, "tpots_ms": [12.0] * (n - 1), "elapsed_ms": 20.0 + 12.0 * (n - 1)}
            return {"status": "ok", "image_url": "data:image/png;base64,iVBORw0KGgo=", "elapsed_ms": 45.0}

        outcomes, wall_s = asyncio.run(
            _dispatch_vllm_omni_async(
                cfg,
                suite,
                endpoints,
                bench_root=Path(cfg.bench_root),
                request_fn=mock_request_fn or _default_mock,
            )
        )
        return build_baseline_report(
            outcomes,
            cfg=cfg,
            suite=suite,
            wall_s=wall_s,
            worker_stats=[{"rank": g, "peak_reserved_mib": 0.0, "peak_nvml_mib": 0.0, "vmm_pool_mib": 0.0} for g in range(cfg.num_gpus)],
            extra_meta={"num_vllm_instances": num_ep, "gpus_per_instance": gpus_per_instance, "deploy_config": deploy_yaml_name},
            profile=profile,
        )

    deploy_path = resolve_vllm_omni_deploy_config(str(cfg.extra.get("deploy_config") or deploy_yaml_name))
    cluster = VllmOmniServerCluster(
        model_dir=Path(cfg.model_dir),
        deploy_config=deploy_path,
        num_gpus=cfg.num_gpus,
        gpus_per_instance=gpus_per_instance,
        quota_mib=cfg.gpu_memory_quota_mib,
        log_dir=Path(cfg.extra["vllm_log_dir"]) if cfg.extra.get("vllm_log_dir") else None,
    )
    endpoints = cluster.start(ready_timeout_s=float(cfg.extra.get("ready_timeout_s", 900.0)))
    try:
        outcomes, wall_s = asyncio.run(
            _dispatch_vllm_omni_async(cfg, suite, endpoints, bench_root=Path(cfg.bench_root))
        )
        worker_stats, extra_meta = cluster.collect_stats()
    finally:
        cluster.shutdown()

    return build_baseline_report(
        outcomes,
        cfg=cfg,
        suite=suite,
        wall_s=wall_s,
        worker_stats=worker_stats,
        extra_meta=extra_meta,
        profile=profile,
    )


def run_vllm_omni_baseline(
    cfg: BaselineRunConfig,
    suite: WorkloadSuite,
    *,
    profile: OperatorSloProfile | None = None,
    mock_request_fn: Callable[[str, dict[str, Any], bool], dict[str, Any]] | None = None,
) -> RunReport:
    """Run official `vllm serve --omni` single-stage (`bagel_single_stage.yaml`, N × 1-GPU)."""
    return _run_vllm_omni_common(
        cfg,
        suite,
        deploy_yaml_name="bagel_single_stage.yaml",
        gpus_per_instance=1,
        profile=profile,
        mock_request_fn=mock_request_fn,
    )


def run_vllm_omni_twostage_baseline(
    cfg: BaselineRunConfig,
    suite: WorkloadSuite,
    *,
    profile: OperatorSloProfile | None = None,
    mock_request_fn: Callable[[str, dict[str, Any], bool], dict[str, Any]] | None = None,
) -> RunReport:
    """Run official `vllm serve --omni` 2-stage SHM (`bagel.yaml`, (N//2) × 2-GPU pairs)."""
    return _run_vllm_omni_common(
        cfg,
        suite,
        deploy_yaml_name="bagel.yaml",
        gpus_per_instance=2,
        profile=profile,
        mock_request_fn=mock_request_fn,
    )
