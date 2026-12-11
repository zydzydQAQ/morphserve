"""Interface tests for `BagelBackend`, `InternVLUBackend`, `BagelExecutionInterceptor`, and E1–E3 kernels."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from crossfade.bagel import (
    BagelBackend,
    build_bagel_expert_partition,
    pack_bagel_kv_context,
    unpack_bagel_kv_context,
)
from crossfade.bagel_interceptor import BagelExecutionInterceptor
from crossfade.config import ClusterConfig, PreemptConfig, VmmConfig
from crossfade.internvl_u import (
    InternVLUBackend,
    build_internvlu_dit_partition,
    build_internvlu_vlm_partition,
    clone_diffusers_output,
    pack_bridge_state,
    unpack_bridge_state,
)
from crossfade.kernels import (
    SharedPrefixCache,
    batch_invariant_linear,
    batch_invariant_rmsnorm,
    cow_fork_context,
    detect_lecp_prefix_len,
    extract_linear_weight_bias,
    extract_rmsnorm_weight_eps,
    has_triton_cuda_backend,
    patchify_gpu,
    pil_bicubic_resize_gpu,
    shared_prefix_cfg_attention,
    shared_prefix_cfg_attention_ref,
)
from crossfade.memory import HbmBudgetManager
from crossfade.preempt import SEG_ATTN, SEG_MLP, ArDecodeTask, PreemptionController
from crossfade.vllm_bridge import FallbackNavitOutput, make_navit_output
from crossfade.vmm import TriPoolVmm, VmmKvCache


# ==================== BAGEL Backend & Interceptor ====================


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
            "Bagel", (), {"language_model": type("LM", (), {"layers": nn.ModuleList([_FakeBagelLayer() for _ in range(4)])})()}
        )()
        self.vae = None

    def generate_text(self, prompt: str, max_new_tokens: int = 16) -> str:
        return f"bagel:{prompt[:16]}:{max_new_tokens}"

    def generate_image(self, prompt: str, height: int = 512, width: int = 512, num_inference_steps: int = 4, seed: int = 42) -> None:
        del prompt, height, width, num_inference_steps, seed
        x = torch.zeros(1, 16)
        for layer in self.bagel.language_model.layers:
            x = layer(x)
        return None


def test_bagel_partition_kv_pack_roundtrip_and_execution() -> None:
    pipe = _FakeBagelPipeline()
    part = build_bagel_expert_partition(pipe, super_handle_mib=4)
    assert part.num_layers == 4
    assert all(len(p.params) == 2 for p in part.plans)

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
    preempt = PreemptionController(cfg.preempt)
    backend.bind_runtime(vmm=None, budget=budget, preempt=preempt, pacer=None)
    try:
        ar = backend.run_ar(ctx_id="b0", prompt="hello world", max_tokens=4)
        assert ar["status"] == "ok" and "hello world" in ar["text"]
        dit = backend.run_dit(ctx_id="b0", prompt="mountain", height=512, width=512, dit_steps=2)
        assert dit["status"] == "ok"
    finally:
        backend.close()
        preempt.close()


def test_bagel_real_interface_ar_dit_and_kv_recompute(tmp_path: Path) -> None:
    class _MiniLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_FakeBagelLayer() for _ in range(2)])
            self.lm_head = nn.Linear(16, 32, bias=False)

        def forward(
            self, *, packed_text_ids: torch.Tensor, query_lens: torch.Tensor, packed_query_position_ids: torch.Tensor,
            past_key_values: VmmKvCache, update_past_key_values: bool = True, is_causal: bool = True, mode: str = "und",
        ) -> FallbackNavitOutput:
            del query_lens, packed_query_position_ids, is_causal, mode
            bsz = int(packed_text_ids.shape[0])
            h = torch.ones(bsz, 16)
            if update_past_key_values:
                for lidx in range(2):
                    past_key_values.append_layer(lidx, torch.ones(bsz, 2, 8), torch.ones(bsz, 2, 8))
            return FallbackNavitOutput(packed_query_sequence=h, past_key_values=past_key_values)

    class _MiniBagel:
        latent_downsample = 16
        latent_patch_size = 2
        latent_channel = 4

        def __init__(self) -> None:
            self.language_model = _MiniLM()
            self.text_updates: list[str] = []
            self.generate_calls = 0

        def prepare_prompts(self, curr_kvlens, curr_rope, prompts, tokenizer, new_token_ids):
            del tokenizer, new_token_ids
            n = max(1, len(prompts[0].split()))
            return {"prompt_text": prompts[0], "n_tok": n}, [curr_kvlens[0] + n], [curr_rope[0] + n]

        def forward_cache_update_text(self, pkv, prompt_text: str, n_tok: int):
            self.text_updates.append(prompt_text)
            for lidx in range(2):
                old_k, old_v = pkv.key_cache[lidx], pkv.value_cache[lidx]
                nk, nv = torch.ones(n_tok, 2, 8), torch.ones(n_tok, 2, 8)
                pkv.key_cache[lidx] = nk if old_k is None else torch.cat([old_k, nk], dim=0)
                pkv.value_cache[lidx] = nv if old_v is None else torch.cat([old_v, nv], dim=0)
            return pkv

        def prepare_start_tokens(self, curr_kvlens, curr_rope, new_token_ids):
            del curr_kvlens
            return {
                "packed_start_tokens": torch.tensor([new_token_ids["bos_token_id"]], dtype=torch.long),
                "packed_query_position_ids": torch.tensor([curr_rope[0]], dtype=torch.long),
            }

        def generate_image(self, **kwargs):
            del kwargs
            self.generate_calls += 1
            return ([torch.zeros(1, 4, 16)],)

        def forward(self, *a, **kw):
            del a, kw
            return None

    class _MiniVae(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))

        def decode(self, lat: torch.Tensor) -> torch.Tensor:
            return torch.zeros(1, 3, 32, 32, dtype=lat.dtype, device=lat.device)

    class _RealLikeBagelPipe:
        def __init__(self) -> None:
            self.bagel = _MiniBagel()
            self.vae = _MiniVae()
            self.tokenizer = type("T", (), {"decode": lambda self, ids: " ".join(f"tok{i}" for i in ids)})()
            self.new_token_ids = {"bos_token_id": 1, "eos_token_id": 2}
            self.scheduler = None
            self.scheduler_kwargs: dict[str, object] = {}
            self.device = torch.device("cpu")

        def _forward_single(self, req, sampling, prepare_only: bool = True):
            del req, prepare_only
            gp = type(
                "GP", (),
                {
                    "num_timesteps": sampling.num_inference_steps, "timestep_shift": 3.0,
                    "cfg_text_scale": 4.0, "cfg_img_scale": 1.5,
                    "cfg_interval": [0.4, 1.0], "cfg_renorm_min": 0.0, "cfg_renorm_type": "global",
                },
            )()
            return {
                "gen_params": gp, "image_shape": (32, 32),
                "gen_context": {"past_key_values": sampling.past_key_values},
                "cfg_text_context": {"past_key_values": getattr(sampling, "cfg_text_past_key_values", None)},
                "cfg_img_context": {"past_key_values": getattr(sampling, "cfg_img_past_key_values", None)},
                "generation_input": {}, "cfg_text_packed_position_ids": None, "cfg_img_packed_position_ids": None,
            }

    pipe = _RealLikeBagelPipe()
    cfg = ClusterConfig(
        model_family="bagel",
        vmm=VmmConfig(use_vmm=False, use_expert_pager=False, kv_eviction_mode="recompute", batch_invariant_decode=True),
        preempt=PreemptConfig(mode="layer_chunk"),
    )
    backend = BagelBackend(rank=0, config=cfg, model_dir=Path("."), bench_root=tmp_path, pipeline=pipe)
    assert backend._is_real_pipeline
    budget = HbmBudgetManager(cfg.vmm, backend.memory_profile())
    preempt = PreemptionController(cfg.preempt)
    backend.bind_runtime(vmm=None, budget=budget, preempt=preempt, pacer=None)
    try:
        ar = backend.run_ar(ctx_id="rb0", prompt="hello real bagel world", max_tokens=3)
        assert ar["status"] == "ok" and ar["text"] and ar["kv_bytes"] > 0

        updates_before = len(pipe.bagel.text_updates)
        backend.mark_thinking("rb0")
        assert backend._get_session("rb0").dropped_for_recompute

        out_png = tmp_path / "out.png"
        dit = backend.run_dit(ctx_id="rb0", prompt="a serene pond", height=32, width=32, dit_steps=2, save_image_path=str(out_png))
        assert dit["status"] == "ok" and pipe.bagel.generate_calls == 1
        assert len(pipe.bagel.text_updates) > updates_before + 1 and out_png.is_file()
    finally:
        backend.close()
        preempt.close()


def test_bagel_demand_driven_cost_aware_eviction_and_sublayer_post_attn_hook() -> None:
    pipe = _FakeBagelPipeline()
    cfg = ClusterConfig(
        model_family="bagel",
        vmm=VmmConfig(super_pool_mib=16, fine_kv_pool_mib=16, super_handle_mib=8, allow_overflow=False, kv_eviction_mode="cost_aware"),
        preempt=PreemptConfig(mode="layer_chunk"),
    )
    vmm = TriPoolVmm(cfg.vmm, device=0, simulated=True)
    backend = BagelBackend(rank=0, config=cfg, model_dir=Path("."), bench_root=Path("."), pipeline=pipe)
    budget = HbmBudgetManager(cfg.vmm, backend.memory_profile(), vmm=vmm)
    preempt = PreemptionController(cfg.preempt)
    backend.bind_runtime(vmm=vmm, budget=budget, preempt=preempt, pacer=None)
    try:
        t = torch.ones(4, 2, 16, dtype=torch.float32)
        s_txt = backend._get_session("s_text")
        s_txt.cache.append_layer(0, t, t)
        s_img = backend._get_session("s_img")
        s_img.has_encoded_image = True
        s_img.cache.append_layer(0, t, t)

        backend.mark_thinking("s_text")
        backend.mark_thinking("s_img")
        assert not s_txt.cache.is_swapped and not s_txt.dropped_for_recompute
        assert not s_img.cache.is_swapped and not s_img.dropped_for_recompute

        assert budget.reclaim_headroom(64 * 1024 * 1024) > 0
        assert s_txt.dropped_for_recompute and not s_txt.cache.is_swapped
        assert s_img.cache.is_swapped and not s_img.dropped_for_recompute
    finally:
        backend.close()
        preempt.close()
        vmm.close()

    # Sublayer post_attention_layernorm hook: mid-layer yield, zero recursion, bit-exact.
    class _SplitMoTLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = nn.LayerNorm(16)
            self.self_attn = nn.Linear(16, 16)
            self.post_attention_layernorm = nn.LayerNorm(16)
            self.mlp = nn.Linear(16, 16)

        def forward(self, hidden_states: torch.Tensor, **kwargs: object) -> tuple[torch.Tensor, object]:
            h = hidden_states + self.self_attn(self.input_layernorm(hidden_states))
            h = h + self.mlp(self.post_attention_layernorm(h))
            return h, kwargs.get("past_key_values")

    class _SplitLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_SplitMoTLayer() for _ in range(3)])
            self.norm = nn.LayerNorm(16)
            self.use_moe = False

        def forward(self, *, packed_query_sequence: torch.Tensor, past_key_values: object = None, mode: str = "gen", **kwargs: object):
            del kwargs, mode
            h = packed_query_sequence
            for layer in self.layers:
                h, past_key_values = layer(hidden_states=h, past_key_values=past_key_values)
            return make_navit_output(self.norm(h), past_key_values)

    torch.manual_seed(2026)
    lm = _SplitLM()
    spipe = type("Pipe", (), {"bagel": type("B", (), {"language_model": lm})(), "device": torch.device("cpu")})()
    ic = BagelExecutionInterceptor(spipe)
    assert ic.batch_invariant_decode is True and len(ic.sublayer_boundary_modules()) == 3
    ic.install()
    x = torch.randn(8, 16)
    solo_out = lm.forward(packed_query_sequence=x.clone(), past_key_values=None, mode="gen").packed_query_sequence

    p2 = PreemptionController(PreemptConfig(mode="layer_chunk", tpot_slo_ms=50.0))
    p2.record_segment_ms(SEG_ATTN, 25.0, 8)
    p2.record_segment_ms(SEG_MLP, 30.0, 8)
    p2.record_ar_batch_ms(25.0, 1)
    ar_calls = [0]
    saw_mid = [False]
    try:
        def _ar_step() -> tuple[int, bool]:
            _ = lm.layers[0].post_attention_layernorm(torch.ones(1, 16))
            if ic._active_saw_post_attn:
                saw_mid[0] = True
            ar_calls[0] += 1
            return 77 + ar_calls[0], ar_calls[0] >= 2

        task = ArDecodeTask("sub_ar", "sub_c", max_tokens=2, tpot_slo_ms=50.0, step_fn=_ar_step, prepared=True, arrival_s=time.perf_counter() - 1.0)
        p2.submit_ar(task)
        with ic.generation_session(preempt=p2, use_cfg_patch=False, hw_key=(512, 512)):
            preempt_out = lm.forward(packed_query_sequence=x.clone(), past_key_values=None, mode="gen").packed_query_sequence

        assert task.finished and saw_mid[0] and ar_calls[0] == 2 and p2.yields_total >= 2
        assert torch.equal(solo_out, preempt_out)
    finally:
        p2.close()
        ic.uninstall()
    assert InternVLUBackend.sublayer_boundary_modules(object()) == []  # type: ignore[arg-type]


# ==================== InternVL-U Backend ====================


def test_internvlu_bridge_pack_and_ar_to_dit_and_copaging(tmp_path: Path) -> None:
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
    assert torch.equal(restored["nested"][0], bridge["nested"][0]) and restored["nested"][1] is None
    assert restored["meta_tag"] == "ok"
    assert torch.equal(clone_diffusers_output(type("Out", (), {"sample": torch.ones(2, 2)})()).sample, torch.ones(2, 2))

    class _NestedGenDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Linear(16, 16)
            self.decoder = nn.Module()
            self.decoder.transformer_blocks = nn.ModuleList([nn.Linear(16, 16) for _ in range(20)])

    class _FakeLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 4, "eos_token_id": 31})()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(32, 16)
            self.model.layers = nn.ModuleList([nn.Linear(16, 16) for _ in range(4)])
            self.model.norm = nn.LayerNorm(16)
            self.lm_head = nn.Linear(16, 32)
            self.calls: list[dict[str, object]] = []
            self.emit_script: list[int] = [10, 11, 31]

        def get_input_embeddings(self) -> nn.Module:
            return self.model.embed_tokens

        def forward(self, *, input_ids=None, inputs_embeds=None, attention_mask=None, past_key_values=None, use_cache=True, return_dict=True):
            del use_cache, return_dict
            q_len = int(inputs_embeds.shape[1]) if inputs_embeds is not None else int(input_ids.shape[1])
            prev_len = int(past_key_values["len"]) if isinstance(past_key_values, dict) else 0
            self.calls.append({"has_embeds": inputs_embeds is not None, "has_ids": input_ids is not None, "q_len": q_len, "prev_len": prev_len})
            logits = torch.full((1, q_len, 32), -10.0)
            decode_step = sum(1 for c in self.calls if c["q_len"] == 1) - 1
            if decode_step >= 0:
                logits[0, -1, self.emit_script[min(decode_step, len(self.emit_script) - 1)]] = 10.0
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

    class _FakeImgPipe:
        def __init__(self) -> None:
            self.scheduler = _FakeScheduler()
            self.latents_to_pixels_calls = 0

        def __call__(self, **kwargs):
            for _ in range(int(kwargs.get("num_inference_steps", 2))):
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
            out: dict[str, object] = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "generation_flags": torch.tensor([[1]], dtype=torch.long)}
            if kwargs.get("image") is not None:
                out["pixel_values"] = torch.ones((1, 3, 8, 8), dtype=torch.float32)
            return out

    class _FakeRealPipe:
        def __init__(self) -> None:
            self.generation_decoder = _NestedGenDecoder()
            self.vlm = _FakeVLM()
            self.processor = _FakeProc()
            self.image_pipeline = _FakeImgPipe()
            self.tokenizer = type(
                "Tok", (),
                {"eos_token_id": 31, "decode": lambda self, ids, skip_special_tokens=True: "tok:" + ",".join(str(i) for i in ids if (not skip_special_tokens or i != 31))},
            )()

        def _prepare_diffusion_inputs(self, **kwargs):
            return {"prompt_embeds": kwargs["vlm_hidden_states"].to(torch.bfloat16)}

    pipe = _FakeRealPipe()
    dit_part = build_internvlu_dit_partition(pipe, super_handle_mib=16)
    assert dit_part.num_layers == 20 and any("in_proj" in ps.name for ps in dit_part.plans[0].params)
    vlm_part = build_internvlu_vlm_partition(pipe, super_handle_mib=16)
    assert vlm_part.num_layers >= 3 and len(vlm_part.hook_modules) >= 3

    cfg = ClusterConfig(model_family="internvl_u", vmm=VmmConfig(use_vmm=False, use_expert_pager=False), preempt=PreemptConfig(mode="step_preemptive"))
    backend = InternVLUBackend(rank=0, config=cfg, model_dir=Path("."), pipeline=pipe)
    assert backend._is_real_pipeline and backend.memory_profile().effective_vmm_kv_demand_bytes == 0
    budget = HbmBudgetManager(cfg.vmm, backend.memory_profile())
    preempt = PreemptionController(cfg.preempt)
    backend.bind_runtime(vmm=None, budget=budget, preempt=preempt, pacer=None)
    try:
        ar = backend.run_ar(ctx_id="ri0", prompt="autumn garden", max_tokens=5, prepare_for_dit=True)
        assert ar["status"] == "ok" and ar["text"] == "tok:10,11" and ar["bridge_bytes"] > 0 and len(ar["tpots_ms"]) == 2
        blob, bmeta = backend.pack_context("ri0", release_after_pack=False)
        backend.unpack_context("ri1", blob, bmeta)

        img_path = tmp_path / "in.png"
        Image.new("RGB", (16, 16), (12, 34, 56)).save(img_path)
        pipe.processor.next_input_ids = torch.tensor([[1, 9, 9, 4]], dtype=torch.long)
        pipe.vlm.language_model.calls.clear()
        it = backend.begin_ar_decode(ctx_id="ri_img", prompt="describe", image_paths=(str(img_path),), max_tokens=2)
        assert pipe.vlm.extract_calls == 1 and pipe.vlm.language_model.calls[0]["q_len"] == 3
        tok0, done0 = it["step_fn"]()
        assert tok0 == 10 and not done0
        it["rollback_fn"]()

        pipe.processor.next_input_ids = torch.tensor([[5]], dtype=torch.long)
        pipe.vlm.language_model.calls.clear()
        it1 = backend.begin_ar_decode(ctx_id="ri_one", prompt="x", max_tokens=1)
        assert len(pipe.vlm.language_model.calls) == 0
        assert it1["step_fn"]() == (10, True)

        out_png = tmp_path / "ivlu.png"
        dit = backend.run_dit(ctx_id="ri1", prompt="autumn garden", height=32, width=32, dit_steps=3, save_image_path=str(out_png))
        assert dit["status"] == "ok" and pipe.image_pipeline.scheduler.calls == 3 and pipe.image_pipeline.latents_to_pixels_calls == 1 and out_png.is_file()
    finally:
        backend.close()
        preempt.close()

    q_cfg = ClusterConfig(model_family="internvl_u", vmm=VmmConfig(use_vmm=True, use_expert_pager=True, gpu_memory_quota_mib=12288.0, allow_overflow=False))
    q_backend = InternVLUBackend(rank=0, config=q_cfg, model_dir=Path("."), pipeline=pipe)
    q_prof = q_backend.memory_profile()
    assert q_backend._copage_vlm is True and q_prof.vmm_kv_demand_bytes == 0
    assert q_prof.vmm_super_demand_bytes == max(q_backend.dit_partition.total_mirror_bytes, q_backend.vlm_partition.total_mirror_bytes)  # type: ignore[union-attr]
    q_backend.bind_runtime(vmm=None, budget=HbmBudgetManager(q_cfg.vmm, q_prof), preempt=PreemptionController(q_cfg.preempt), pacer=None)
    assert q_backend._hooks == []
    q_backend.close()


# ==================== E1–E3 Kernels ====================


def test_e1_lecp_cow_and_lossless_cfg_attention() -> None:
    parent = VmmKvCache(num_layers=2)
    shared_k = torch.randn(40, 2, 8, dtype=torch.float32)
    shared_v = torch.randn(40, 2, 8, dtype=torch.float32)
    for l in range(2):
        parent.append_layer(l, shared_k + l, shared_v + l)

    ctx = {"kv_lens": [40], "ropes": [40], "past_key_values": parent}
    branch_text = cow_fork_context(ctx, prefix_len=36)["past_key_values"]
    branch_img = cow_fork_context(ctx, prefix_len=36)["past_key_values"]
    assert detect_lecp_prefix_len(parent, branch_text) == 36
    assert branch_text.key_cache[0].data_ptr() == parent.key_cache[0].data_ptr()

    merged = SharedPrefixCache.from_branch_caches([parent, branch_text, branch_img], min_shared_tokens=16)
    assert merged.shared_prefix_len == 36 and merged.kv_reduction_ratio > 2.5
    assert cow_fork_context(ctx, prefix_len=36, clone_slices=True)["past_key_values"].key_cache[0].data_ptr() != parent.key_cache[0].data_ptr()
    SharedPrefixCache.clear_memo()

    torch.manual_seed(11)
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    q_list = [torch.randn(64, 8, 64, device=dev, dtype=dt) * 0.5 for _ in range(3)]
    k_loc = [torch.randn(64, 2, 64, device=dev, dtype=dt) * 0.5 for _ in range(3)]
    v_loc = [torch.randn(64, 2, 64, device=dev, dtype=dt) * 0.5 for _ in range(3)]
    k_pre = torch.randn(320, 2, 64, device=dev, dtype=dt) * 0.5
    v_pre = torch.randn(320, 2, 64, device=dev, dtype=dt) * 0.5
    k_suf = [torch.randn(16, 2, 64, device=dev, dtype=dt) * 0.5, None, torch.randn(24, 2, 64, device=dev, dtype=dt) * 0.5]
    v_suf = [torch.randn(16, 2, 64, device=dev, dtype=dt) * 0.5, None, torch.randn(24, 2, 64, device=dev, dtype=dt) * 0.5]

    ref = shared_prefix_cfg_attention_ref(q_list, k_loc, v_loc, k_pre, v_pre, [0, 1], k_suf, v_suf, fp32_accum=True)
    got = shared_prefix_cfg_attention(q_list, k_loc, v_loc, k_pre, v_pre, [0, 1], k_suf, v_suf)
    tol = 2e-2 if dt == torch.bfloat16 else 1e-4
    for b in range(3):
        assert got[b].shape == ref[b].shape
        assert float((got[b].float() - ref[b].float()).abs().max().item()) < tol


def test_e2_pil_bicubic_gpu_and_e3_batch_invariant_kernels_bit_exact() -> None:
    rng = np.random.default_rng(2026)
    arr_hwc = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    pil_ref = np.asarray(Image.fromarray(arr_hwc).resize((40, 40), Image.BICUBIC), dtype=np.uint8)
    chw_f32 = np.transpose(arr_hwc, (2, 0, 1)).astype(np.float32)
    gpu_out = pil_bicubic_resize_gpu(torch.from_numpy(chw_f32), 40, 40).permute(1, 2, 0).to(torch.uint8).numpy()
    assert np.array_equal(gpu_out, pil_ref)
    assert patchify_gpu(torch.from_numpy(chw_f32), 8).shape == (64, 3 * 8 * 8)

    torch.manual_seed(7)
    x_batch = torch.randn(4, 128, dtype=torch.bfloat16)
    w = torch.randn(64, 128, dtype=torch.bfloat16)
    b = torch.randn(64, dtype=torch.bfloat16)
    y_b4 = batch_invariant_linear(x_batch, w, b, force_reference=True)
    for row in range(4):
        assert torch.equal(batch_invariant_linear(x_batch[row : row + 1], w, b, force_reference=True)[0], y_b4[row])

    rw = torch.ones(128, dtype=torch.bfloat16)
    rn_b4 = batch_invariant_rmsnorm(x_batch, rw, force_reference=True)
    for row in range(4):
        assert torch.equal(batch_invariant_rmsnorm(x_batch[row : row + 1], rw, force_reference=True)[0], rn_b4[row])

    lin = nn.Linear(64, 32, bias=True, dtype=torch.bfloat16)
    wb = extract_linear_weight_bias(lin)
    assert wb is not None
    x64 = torch.randn(4, 64, dtype=torch.bfloat16)
    assert torch.equal(batch_invariant_linear(x64[2:3], wb[0], wb[1])[0], batch_invariant_linear(x64, wb[0], wb[1])[2])

    norm = type("N", (nn.Module,), {"__init__": lambda self: (nn.Module.__init__(self), setattr(self, "weight", nn.Parameter(torch.ones(64, dtype=torch.bfloat16))), setattr(self, "variance_epsilon", 1e-6)) and None})()
    we = extract_rmsnorm_weight_eps(norm)
    assert we is not None
    assert torch.equal(batch_invariant_rmsnorm(x64[1:2], we[0], eps=we[1])[0], batch_invariant_rmsnorm(x64, we[0], eps=we[1])[1])

    if has_triton_cuda_backend():
        for dt in (torch.bfloat16, torch.float32):
            xc = torch.randn(4, 128, device="cuda:0", dtype=dt)
            wc = torch.randn(64, 128, device="cuda:0", dtype=dt)
            bc = torch.randn(64, device="cuda:0", dtype=dt)
            yc4 = batch_invariant_linear(xc, wc, bc, force_reference=False)
            for row in range(4):
                assert torch.equal(batch_invariant_linear(xc[row : row + 1], wc, bc, force_reference=False)[0], yc4[row])
            rwc = torch.ones(128, device="cuda:0", dtype=dt)
            rc4 = batch_invariant_rmsnorm(xc, rwc, force_reference=False)
            assert torch.equal(batch_invariant_rmsnorm(xc[3:4], rwc, force_reference=False)[0], rc4[3])
