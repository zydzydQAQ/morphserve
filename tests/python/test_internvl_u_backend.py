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
    preempt = PreemptionController(cfg.preempt)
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


def test_internvlu_decoder_unwrap_vlm_partition_and_per_token_kv_decode(tmp_path: Path) -> None:
    """Verify real InternVL-U `.decoder.transformer_blocks` unwrap, VLM topological partition,
    genuine per-token KV-cached AR decode (with `<IMG_CONTEXT>` fusion, `seq_len==1`, EOS stop, rollback),
    zero VMM KV demand, `_prepare_diffusion_inputs`, `scheduler.step` hook, and `latents_to_pixels`."""

    class _NestedGenDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Linear(16, 16)
            self.decoder = nn.Module()
            self.decoder.transformer_blocks = nn.ModuleList([nn.Linear(16, 16) for _ in range(20)])

    class _FakeLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type(
                "Cfg",
                (),
                {
                    "num_hidden_layers": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 4,
                    "eos_token_id": 31,
                },
            )()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(32, 16)
            self.model.layers = nn.ModuleList([nn.Linear(16, 16) for _ in range(4)])
            self.model.norm = nn.LayerNorm(16)
            self.lm_head = nn.Linear(16, 32)
            self.calls: list[dict[str, object]] = []
            self.emit_script: list[int] = [10, 11, 31]

        def get_input_embeddings(self) -> nn.Module:
            return self.model.embed_tokens

        def forward(
            self,
            *,
            input_ids: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            past_key_values: object = None,
            use_cache: bool = True,
            return_dict: bool = True,
        ) -> object:
            del use_cache, return_dict
            q_len = int(inputs_embeds.shape[1]) if inputs_embeds is not None else int(input_ids.shape[1])  # type: ignore[union-attr]
            prev_len = int(past_key_values["len"]) if isinstance(past_key_values, dict) else 0
            self.calls.append({
                "has_embeds": inputs_embeds is not None,
                "has_ids": input_ids is not None,
                "q_len": q_len,
                "prev_len": prev_len,
                "mask_len": int(attention_mask.shape[1]) if attention_mask is not None else 0,
                "embeds_sum": float(inputs_embeds.sum().item()) if inputs_embeds is not None else 0.0,
            })
            logits = torch.full((1, q_len, 32), -10.0)
            decode_step = sum(1 for c in self.calls if c["q_len"] == 1) - 1
            if decode_step >= 0:
                tok_id = self.emit_script[min(decode_step, len(self.emit_script) - 1)]
                logits[0, -1, tok_id] = 10.0
            return type("LMOut", (), {"logits": logits, "past_key_values": {"len": prev_len + q_len}})()

    class _FakeVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = _FakeLM()
            self.img_context_token_id = 9
            self.extract_calls = 0

        def extract_feature(self, pixel_values: torch.Tensor) -> torch.Tensor:
            self.extract_calls += 1
            return torch.full((1, 2, 16), 7.5, dtype=pixel_values.dtype, device=pixel_values.device)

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
        image_token_id = 9

        def __init__(self) -> None:
            self.next_input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)

        def __call__(self, **kwargs):
            ids = self.next_input_ids
            out: dict[str, object] = {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "generation_flags": torch.tensor([[1]], dtype=torch.long),
            }
            if kwargs.get("image") is not None:
                out["pixel_values"] = torch.ones((1, 3, 8, 8), dtype=torch.float32)
            return out

    class _FakeRealInternVLUPipe:
        def __init__(self) -> None:
            self.generation_decoder = _NestedGenDecoder()
            self.vlm = _FakeVLM()
            self.processor = _FakeProc()
            self.image_pipeline = _FakeImgPipe()
            self.tokenizer = type(
                "Tok",
                (),
                {
                    "eos_token_id": 31,
                    "decode": lambda self, ids, skip_special_tokens=True: "tok:" + ",".join(
                        str(i) for i in ids if (not skip_special_tokens or i != 31)
                    ),
                },
            )()

        def _prepare_diffusion_inputs(self, **kwargs):
            return {"prompt_embeds": kwargs["vlm_hidden_states"].to(torch.bfloat16)}

    pipe = _FakeRealInternVLUPipe()
    dit_part = build_internvlu_dit_partition(pipe, super_handle_mib=16)
    assert dit_part.num_layers == 20
    # Verify non-block `in_proj` params were also bucketed into layer 0.
    assert any("in_proj" in ps.name for ps in dit_part.plans[0].params)

    vlm_part = build_internvlu_vlm_partition(pipe, super_handle_mib=16)
    assert vlm_part.num_layers >= 3 and len(vlm_part.hook_modules) >= 3

    cfg = ClusterConfig(
        model_family="internvl_u",
        vmm=VmmConfig(use_vmm=False, use_expert_pager=False),
        preempt=PreemptConfig(mode="step_preemptive"),
    )
    backend = InternVLUBackend(rank=0, config=cfg, model_dir=Path("."), pipeline=pipe)
    assert backend._is_real_pipeline
    prof = backend.memory_profile()
    assert prof.effective_vmm_kv_demand_bytes == 0
    budget = HbmBudgetManager(cfg.vmm, prof)
    preempt = PreemptionController(cfg.preempt)
    backend.bind_runtime(vmm=None, budget=budget, preempt=preempt, pacer=None)
    try:
        # 1. Per-token KV-cached decode: 1 prefill (q_len=2) + 3 decode steps (10, 11, EOS=31).
        ar = backend.run_ar(ctx_id="ri0", prompt="autumn garden", max_tokens=5, prepare_for_dit=True)
        assert ar["status"] == "ok" and ar["text"] == "tok:10,11" and ar["bridge_bytes"] > 0
        assert len(ar["tpots_ms"]) == 2  # 3 emitted tokens -> 2 inter-token latencies
        calls = pipe.vlm.language_model.calls
        assert len(calls) == 4  # 1 prefill + 3 per-token steps
        assert calls[0]["has_embeds"] is True and calls[0]["q_len"] == 2 and calls[0]["prev_len"] == 0
        assert calls[1]["has_embeds"] is True and calls[1]["q_len"] == 1 and calls[1]["prev_len"] == 2
        assert calls[2]["has_ids"] is True and calls[2]["q_len"] == 1 and calls[2]["prev_len"] == 3
        assert calls[3]["has_ids"] is True and calls[3]["q_len"] == 1 and calls[3]["prev_len"] == 4

        # 2. Image `<IMG_CONTEXT>` fusion + `rollback_fn` + `seq_len == 1` edge case.
        from PIL import Image

        img_path = tmp_path / "in.png"
        Image.new("RGB", (16, 16), (12, 34, 56)).save(img_path)
        pipe.processor.next_input_ids = torch.tensor([[1, 9, 9, 4]], dtype=torch.long)
        pipe.vlm.language_model.calls.clear()
        it = backend.begin_ar_decode(ctx_id="ri_img", prompt="describe", image_paths=(str(img_path),), max_tokens=2)
        assert pipe.vlm.extract_calls == 1
        assert pipe.vlm.language_model.calls[0]["q_len"] == 3
        tok0, done0 = it["step_fn"]()
        assert tok0 == 10 and not done0
        it["rollback_fn"]()

        pipe.processor.next_input_ids = torch.tensor([[5]], dtype=torch.long)
        pipe.vlm.language_model.calls.clear()
        it1 = backend.begin_ar_decode(ctx_id="ri_one", prompt="x", max_tokens=1)
        assert len(pipe.vlm.language_model.calls) == 0  # seq_len==1 skips separate prefill call
        tok_s, done_s = it1["step_fn"]()
        assert tok_s == 10 and done_s
        assert len(pipe.vlm.language_model.calls) == 1 and pipe.vlm.language_model.calls[0]["prev_len"] == 0

        out_png = tmp_path / "ivlu.png"
        dit = backend.run_dit(ctx_id="ri0", prompt="autumn garden", height=32, width=32, dit_steps=3, save_image_path=str(out_png))
        assert dit["status"] == "ok"
        assert pipe.image_pipeline.scheduler.calls == 3
        assert pipe.image_pipeline.latents_to_pixels_calls == 1
        assert out_png.is_file()
    finally:
        backend.close()
        preempt.close()

    # 3. Under quota co-paging (`_copage_vlm=True`), DiT block hooks are NOT registered and vmm_super_demand = max(DiT, VLM).
    q_cfg = ClusterConfig(
        model_family="internvl_u",
        vmm=VmmConfig(use_vmm=True, use_expert_pager=True, gpu_memory_quota_mib=12288.0, allow_overflow=False),
    )
    q_backend = InternVLUBackend(rank=0, config=q_cfg, model_dir=Path("."), pipeline=pipe)
    q_prof = q_backend.memory_profile()
    assert q_backend._copage_vlm is True
    assert q_prof.vmm_kv_demand_bytes == 0
    assert q_prof.vmm_super_demand_bytes == max(
        q_backend.dit_partition.total_mirror_bytes, q_backend.vlm_partition.total_mirror_bytes  # type: ignore[union-attr]
    )
    q_budget = HbmBudgetManager(q_cfg.vmm, q_prof)
    q_preempt = PreemptionController(q_cfg.preempt)
    q_backend.bind_runtime(vmm=None, budget=q_budget, preempt=q_preempt, pacer=None)
    try:
        assert q_backend._hooks == []
    finally:
        q_backend.close()
        q_preempt.close()
