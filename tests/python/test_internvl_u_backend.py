"""Interface tests for `InternVLUBackend` (`bridge_mllm_dit`) and compact 16B-aligned bridge packing."""

from __future__ import annotations

from pathlib import Path
import torch
import torch.nn as nn

from crossfade.config import ClusterConfig, PreemptConfig, VmmConfig
from crossfade.models.internvl_u import (
    InternVLUBackend,
    build_internvlu_dit_partition,
    clone_diffusers_output,
    pack_bridge_state,
    unpack_bridge_state,
)
from crossfade.runtime.memory import HbmBudgetManager
from crossfade.runtime.preempt import PreemptionController


class _FakeInternVLUPipeline:
    def __init__(self) -> None:
        self.generation_decoder = type(
            "Dec", (), {"transformer_blocks": nn.ModuleList([nn.Linear(16, 16) for _ in range(4)])}
        )()

    def chat(self, prompt: str, max_new_tokens: int = 16) -> str:
        return f"ivlu:{prompt[:16]}:{max_new_tokens}"

    def prepare_diffusion_inputs(self, prompt: str) -> dict[str, object]:
        return {
            "prompt_embeds": torch.randn(1, 8, 16, dtype=torch.bfloat16),
            "mask": torch.ones(1, 8, dtype=torch.int64),
            "cfg_scale": 4.5,
        }

    def generate_image(self, **kwargs: object) -> dict[str, torch.Tensor]:
        x = torch.zeros(1, 16)
        for blk in self.generation_decoder.transformer_blocks:
            x = blk(x)
        return {"sample": x}


def test_internvlu_bridge_pack_unpack_and_diffusers_cloner() -> None:
    bridge = {
        "embeds": torch.randn(2, 5, 16, dtype=torch.bfloat16),
        "lens": torch.tensor([3, 5], dtype=torch.int64),
        "nested": [torch.ones(4, dtype=torch.float32), None],
        "meta_tag": "ok",
    }
    raw, meta = pack_bridge_state(bridge)
    assert meta["total_bytes"] == len(raw) and len(raw) > 0
    restored = unpack_bridge_state(raw, meta)
    assert torch.equal(restored["embeds"], bridge["embeds"])
    assert torch.equal(restored["lens"], bridge["lens"])
    assert torch.equal(restored["nested"][0], bridge["nested"][0])
    assert restored["nested"][1] is None
    assert restored["meta_tag"] == "ok"

    obj = type("Out", (), {"sample": torch.ones(2, 2)})()
    cloned = clone_diffusers_output(obj)
    assert torch.equal(cloned.sample, torch.ones(2, 2))


def test_internvlu_backend_ar_to_dit_and_pack_transfer() -> None:
    pipe = _FakeInternVLUPipeline()
    part = build_internvlu_dit_partition(pipe, super_handle_mib=4)
    assert part.num_layers == 4

    cfg = ClusterConfig(
        model_family="internvl_u",
        vmm=VmmConfig(use_vmm=False, use_expert_pager=False),
        preempt=PreemptConfig(mode="layer_chunk"),
    )
    backend = InternVLUBackend(rank=0, config=cfg, model_dir=Path("."), pipeline=pipe)
    budget = HbmBudgetManager(cfg.vmm, backend.memory_profile())
    preempt = PreemptionController(cfg.preempt, num_layers=backend.num_dit_layers())
    backend.bind_runtime(vmm=None, budget=budget, preempt=preempt, pacer=None)
    try:
        ar = backend.run_ar(ctx_id="i0", prompt="tea room", max_tokens=4, prepare_for_dit=True)
        assert ar["status"] == "ok" and ar["bridge_bytes"] > 0

        blob, meta = backend.pack_context("i0", release_after_pack=True)
        backend.unpack_context("i1", blob, meta)
        dit = backend.run_dit(ctx_id="i1", prompt="tea room", height=512, width=512, dit_steps=2)
        assert dit["status"] == "ok"
    finally:
        backend.close()
        preempt.close()
