"""Interface tests for `InternVLUBackend` (`bridge_mllm_dit`) and compact 16B-aligned bridge packing."""

from __future__ import annotations

from pathlib import Path
import torch
import torch.nn as nn

from crossfade.config import ClusterConfig, PreemptConfig, VmmConfig
from crossfade.models.internvl_u import (
    InternVLUBackend,
    build_internvlu_dit_partition,
    build_internvlu_vlm_partition,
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
        "empty_ref": torch.empty((0, 16), dtype=torch.bfloat16),
        "nested": [torch.ones(4, dtype=torch.float32), None],
        "meta_tag": "ok",
    }
    raw, meta = pack_bridge_state(bridge)
    assert meta["total_bytes"] == len(raw) and len(raw) > 0
    restored = unpack_bridge_state(raw, meta)
    assert torch.equal(restored["embeds"], bridge["embeds"])
    assert torch.equal(restored["lens"], bridge["lens"])
    assert restored["empty_ref"].shape == (0, 16) and restored["empty_ref"].dtype == torch.bfloat16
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


def test_internvlu_decoder_unwrap_vlm_partition_and_real_interface(tmp_path: Path) -> None:
    """Verify real InternVL-U `.decoder.transformer_blocks` unwrap, VLM topological partition,
    `_generate` streamer AR, `_prepare_diffusion_inputs`, `scheduler.step` preemption hook, and `latents_to_pixels`."""

    class _NestedGenDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Linear(16, 16)
            self.decoder = nn.Module()
            self.decoder.transformer_blocks = nn.ModuleList([nn.Linear(16, 16) for _ in range(20)])

    class _FakeVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.model = nn.Module()
            self.language_model.model.embed_tokens = nn.Embedding(32, 16)
            self.language_model.model.layers = nn.ModuleList([nn.Linear(16, 16) for _ in range(4)])
            self.language_model.model.norm = nn.LayerNorm(16)
            self.language_model.lm_head = nn.Linear(16, 32)

        def generate_hidden_states(self, **kwargs):
            del kwargs
            return type("VOut", (), {"hidden_states": torch.randn(1, 4, 16)})()

    class _FakeScheduler:
        def __init__(self) -> None:
            self.calls = 0

        def step(self, *a, **kw):
            del a, kw
            self.calls += 1
            return None

    class _FakeImgPipe:
        def __init__(self) -> None:
            self.scheduler = _FakeScheduler()
            self.latents_to_pixels_calls = 0

        def __call__(self, **kwargs):
            steps = int(kwargs.get("num_inference_steps", 2))
            for _ in range(steps):
                self.scheduler.step()
            return type("ImgOut", (), {"images": torch.zeros(1, 3, 16, 16)})()

        def latents_to_pixels(self, lat: torch.Tensor) -> torch.Tensor:
            self.latents_to_pixels_calls += 1
            return torch.full((1, 3, 16, 16), 0.5, dtype=lat.dtype)

    class _FakeProc:
        image_gen_processor = type("IGP", (), {"merge_size": 2, "patch_size": 8})()

        def __call__(self, **kwargs):
            del kwargs
            return {
                "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
                "generation_flags": torch.tensor([[1]], dtype=torch.long),
            }

    class _FakeRealInternVLUPipe:
        def __init__(self) -> None:
            self.generation_decoder = _NestedGenDecoder()
            self.vlm = _FakeVLM()
            self.processor = _FakeProc()
            self.image_pipeline = _FakeImgPipe()
            self.tokenizer = type("Tok", (), {"decode": lambda self, ids, skip_special_tokens=True: f"decoded_{len(ids)}"})()

        def _generate(self, **kwargs):
            streamer = kwargs.get("streamer")
            if streamer is not None:
                streamer.put(torch.tensor([[1, 2, 3]]))
                streamer.put(torch.tensor([10]))
                streamer.put(torch.tensor([11]))
                streamer.end()
            return type("Out", (), {"generate_output": torch.tensor([[10, 11]], dtype=torch.long)})()

        def _prepare_diffusion_inputs(self, **kwargs):
            return {"prompt_embeds": kwargs["vlm_hidden_states"].to(torch.bfloat16)}

    pipe = _FakeRealInternVLUPipe()
    dit_part = build_internvlu_dit_partition(pipe, super_handle_mib=16)
    assert dit_part.num_layers == 20
    # Verify non-block `in_proj` params were also bucketed into layer 0.
    assert any("in_proj" in ps.name for ps in dit_part.plans[0].params)

    vlm_part = build_internvlu_vlm_partition(pipe, super_handle_mib=16, topological_variable_stride=True)
    assert vlm_part.num_layers >= 3 and len(vlm_part.hook_modules) >= 3

    cfg = ClusterConfig(
        model_family="internvl_u",
        vmm=VmmConfig(use_vmm=False, use_expert_pager=False),
        preempt=PreemptConfig(mode="step_preemptive"),
    )
    backend = InternVLUBackend(rank=0, config=cfg, model_dir=Path("."), pipeline=pipe)
    assert backend._is_real_pipeline
    budget = HbmBudgetManager(cfg.vmm, backend.memory_profile())
    preempt = PreemptionController(cfg.preempt, num_layers=backend.num_dit_layers())
    backend.bind_runtime(vmm=None, budget=budget, preempt=preempt, pacer=None)
    try:
        ar = backend.run_ar(ctx_id="ri0", prompt="autumn garden", max_tokens=2, prepare_for_dit=True)
        assert ar["status"] == "ok" and ar["text"] == "decoded_2" and ar["bridge_bytes"] > 0
        assert len(ar["tpots_ms"]) == 1

        out_png = tmp_path / "ivlu.png"
        dit = backend.run_dit(ctx_id="ri0", prompt="autumn garden", height=32, width=32, dit_steps=3, save_image_path=str(out_png))
        assert dit["status"] == "ok"
        assert pipe.image_pipeline.scheduler.calls == 3
        assert pipe.image_pipeline.latents_to_pixels_calls == 1
        assert out_png.is_file()
    finally:
        backend.close()
        preempt.close()
