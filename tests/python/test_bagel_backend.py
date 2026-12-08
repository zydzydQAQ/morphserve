"""Interface tests for `BagelBackend` (`tight_mot`) and `vllm_quarantine` import boundary."""

from __future__ import annotations

import ast
from pathlib import Path
import torch
import torch.nn as nn

from crossfade.config import ClusterConfig, PreemptConfig, VmmConfig
from crossfade.models.bagel import (
    BagelBackend,
    build_bagel_expert_partition,
    pack_bagel_kv_context,
    unpack_bagel_kv_context,
)
from crossfade.runtime.memory import HbmBudgetManager
from crossfade.runtime.preempt import PreemptionController
from crossfade.runtime.vmm import VmmKvCache


class _FakeBagelLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.Linear(16, 16)
        self.mlp_moe_gen = nn.Linear(16, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp_moe_gen(self.attn(x))


class _FakeBagelPipeline:
    def __init__(self) -> None:
        self.bagel = type(
            "Bagel",
            (),
            {"language_model": type("LM", (), {"layers": nn.ModuleList([_FakeBagelLayer() for _ in range(4)])})()},
        )()
        self.vae = None

    def generate_text(self, prompt: str, max_new_tokens: int = 16) -> str:
        return f"bagel:{prompt[:16]}:{max_new_tokens}"

    def generate_image(self, prompt: str, height: int = 512, width: int = 512, num_inference_steps: int = 4, seed: int = 42) -> None:
        x = torch.zeros(1, 16)
        for layer in self.bagel.language_model.layers:
            x = layer(x)
        return None


def test_bagel_partition_kv_pack_roundtrip_and_execution() -> None:
    pipe = _FakeBagelPipeline()
    part = build_bagel_expert_partition(pipe, super_handle_mib=4)
    assert part.num_layers == 4
    assert all(len(p.params) == 2 for p in part.plans)  # weight + bias of mlp_moe_gen only

    src_cache = VmmKvCache(num_layers=4)
    k = torch.randn(3, 2, 8, dtype=torch.float32)
    v = torch.randn(3, 2, 8, dtype=torch.float32)
    src_cache.append_layer(0, k, v)
    src_cache.append_layer(3, k * 0.5, v * 0.5)
    raw, meta = pack_bagel_kv_context(src_cache, [3], [3])

    dst_cache = VmmKvCache(num_layers=4)
    kv_lens, ropes = unpack_bagel_kv_context(raw, meta, dst_cache)
    assert kv_lens == [3] and ropes == [3]
    assert torch.equal(dst_cache.key_cache[0], k)
    assert torch.equal(dst_cache.value_cache[3], v * 0.5)

    cfg = ClusterConfig(model_family="bagel", vmm=VmmConfig(use_vmm=False, use_expert_pager=False), preempt=PreemptConfig(mode="layer_chunk"))
    backend = BagelBackend(rank=0, config=cfg, model_dir=Path("."), bench_root=Path("."), pipeline=pipe)
    budget = HbmBudgetManager(cfg.vmm, backend.memory_profile())
    preempt = PreemptionController(cfg.preempt, num_layers=backend.num_dit_layers())
    backend.bind_runtime(vmm=None, budget=budget, preempt=preempt, pacer=None)
    try:
        ar = backend.run_ar(ctx_id="b0", prompt="hello world", max_tokens=4)
        assert ar["status"] == "ok" and "hello world" in ar["text"]
        dit = backend.run_dit(ctx_id="b0", prompt="mountain", height=512, width=512, dit_steps=2)
        assert dit["status"] == "ok"
    finally:
        backend.close()
        preempt.close()


def test_vllm_omni_imports_strictly_quarantined() -> None:
    """Ensure `vllm_quarantine.py` is the SOLE file under `python/crossfade/` importing `vllm`/`vllm_omni`."""
    pkg_root = Path(__file__).resolve().parents[2] / "python" / "crossfade"
    violators: list[str] = []
    for py_file in pkg_root.rglob("*.py"):
        if py_file.name == "vllm_quarantine.py":
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in ("vllm", "vllm_omni") or alias.name.startswith(("vllm.", "vllm_omni.")):
                        violators.append(str(py_file))
            elif (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and node.module
                and (node.module in ("vllm", "vllm_omni") or node.module.startswith(("vllm.", "vllm_omni.")))
            ):
                violators.append(str(py_file))
    assert violators == []
