"""Seam tests for `CPTGModelAdapter`, `BagelCPTGAdapter`, `InternVLUCPTGAdapter`, `NaiveHostOffloader`, and `StaticFissionDropper`."""

from __future__ import annotations

from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

from PIL import Image
import pytest

from morphserve.engine.config import EnginePolicyConfig
from morphserve.models import (
    BagelCPTGAdapter,
    InternVLUCPTGAdapter,
    SyntheticCPTGAdapter,
    SyntheticOutOfMemoryError,
    build_bagel_expert_partition,
    is_oom_exception,
)
from morphserve.vmm import (
    ExpertPartitionSpec,
    NaiveHostOffloader,
    StaticFissionDropper,
    VmmOutOfMemoryError,
)


# ==================== 1. Pure-Python OOM Classification & SyntheticCPTGAdapter ====================


def test_is_oom_exception_recognizes_typed_errors() -> None:
    assert is_oom_exception(VmmOutOfMemoryError("pool exhausted")) is True
    assert is_oom_exception(SyntheticOutOfMemoryError("injected")) is True
    assert is_oom_exception(MemoryError("out of memory")) is True
    assert (
        is_oom_exception(
            RuntimeError(
                'torch_call_dispatcher( "aten::new_empty", "", stack.data(), TORCH_ABI_VERSION) API call failed'
            )
        )
        is True
    )
    assert is_oom_exception(ValueError("bad argument")) is False
    assert is_oom_exception(RuntimeError("unrelated transport failure")) is False


def test_synthetic_cptg_adapter_public_contract(tmp_path: Path) -> None:
    pol = EnginePolicyConfig.from_preset("morphserve", num_gpus=2, model_family="synthetic")
    adapter = SyntheticCPTGAdapter(rank=0, policy=pol, max_kv_region_mib=64)
    try:
        assert adapter.available_kv_bytes() > 0
        kv_b = adapter.prepare_turn("s0", {"prompt": "draw mountain", "prepare_for_dit": True, "height": 512, "width": 512})
        assert kv_b > 0

        ar_batch = adapter.decode_ar_batch(
            [
                {"ctx_id": "s_ar0", "prompt": "alpha", "max_ar_tokens": 3},
                {"ctx_id": "s_ar1", "prompt": "beta", "max_ar_tokens": 3},
            ]
        )
        assert len(ar_batch) == 2
        assert all(r["tokens"] >= 1 for r in ar_batch)

        out_png = tmp_path / "synth_out.png"
        dit_res = adapter.generate_dit(
            "s0",
            {"height": 512, "width": 512, "dit_steps": 2, "save_tmp_image_path": str(out_png)},
        )
        assert dit_res["status"] == "ok"
        assert out_png.is_file()

        packed = adapter.pack_state("s0")
        assert packed.logical_bytes > 0
        unpacked_b = adapter.unpack_state("s0_copy", packed.meta, packed.payload)
        assert unpacked_b == packed.logical_bytes

        adapter.reset_peak_memory_stats()
        stats = adapter.memory_and_vmm_stats()
        assert "peak_reserved_mib" in stats
        adapter.release_context("s0")
        adapter.release_context("s0_copy")
    finally:
        adapter.close()


# ==================== 2. Offline CPU Stub Builders for BAGEL & InternVL-U ====================


def _build_bagel_stub(torch: Any, *, num_layers: int = 2, hidden: int = 8, num_kv_heads: int = 2, head_dim: int = 4):
    """Minimal CPU BAGEL pipeline stub implementing the exact public contract expected by `BagelCPTGAdapter`."""

    class _StubNaiveCache:
        def __init__(self, n_layers: int) -> None:
            self.num_layers = int(n_layers)
            self.key_cache: dict[int, Any] = {i: None for i in range(self.num_layers)}
            self.value_cache: dict[int, Any] = {i: None for i in range(self.num_layers)}

    class _StubAttn(torch.nn.Module):
        def __init__(self, layer_idx: int) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.num_heads = num_kv_heads
            self.num_kv_heads = num_kv_heads
            self.head_dim = head_dim
            self.q_size = num_kv_heads * head_dim
            self.kv_size = num_kv_heads * head_dim
            self.hidden_size = hidden
            self.moe_gen_qkv = torch.nn.Parameter(torch.ones((hidden, hidden), dtype=torch.float32))
            self.und_qkv = torch.nn.Parameter(torch.ones((hidden, hidden), dtype=torch.float32))

        def _forward_und(self, packed_query_sequence, packed_query_position_embeddings, past_key_values, is_causal, update_past_key_values=True):
            return packed_query_sequence, past_key_values

        def _forward_gen(self, packed_query_sequence, query_lens, packed_query_position_embeddings, past_key_values, packed_vae_token_indexes, packed_text_indexes, update_past_key_values=False):
            return packed_query_sequence, past_key_values

    class _StubLayer(torch.nn.Module):
        def __init__(self, layer_idx: int) -> None:
            super().__init__()
            self.self_attn = _StubAttn(layer_idx)
            self.mlp_moe_gen = torch.nn.Linear(hidden, hidden, bias=False)
            self.mlp_und = torch.nn.Linear(hidden, hidden, bias=False)

    class _StubVae(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones((4, 4), dtype=torch.float32))

        def encode(self, x: Any) -> Any:
            return x

        def decode(self, lat: Any) -> Any:
            return lat

    class _StubLMModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([_StubLayer(i) for i in range(num_layers)])
            self.fail_ar_oom = False

        def forward(self, **kwargs: Any) -> Any:
            pkv = kwargs["past_key_values"]
            tok = kwargs["packed_text_ids"]
            for lidx in range(num_layers):
                k_new = torch.full((1, num_kv_heads, head_dim), float(lidx + 1), dtype=torch.float32)
                v_new = torch.full((1, num_kv_heads, head_dim), float(lidx + 10), dtype=torch.float32)
                prev_k = pkv.key_cache[lidx]
                prev_v = pkv.value_cache[lidx]
                pkv.key_cache[lidx] = k_new if prev_k is None else torch.cat([prev_k, k_new], dim=0)
                pkv.value_cache[lidx] = v_new if prev_v is None else torch.cat([prev_v, v_new], dim=0)
                if self.fail_ar_oom and lidx == 0:
                    raise VmmOutOfMemoryError("injected AR step OOM after layer 0 append")
            seq = torch.zeros((int(tok.shape[0]), hidden), dtype=torch.float32)
            return SimpleNamespace(packed_query_sequence=seq, past_key_values=pkv)

    class _StubLanguageModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _StubLMModel()
            self.lm_head = torch.nn.Linear(hidden, 32, bias=False)
            with torch.no_grad():
                self.lm_head.weight.zero_()
                self.lm_head.weight[5, :] = 1.0

        def forward(self, **kwargs: Any) -> Any:
            return self.model(**kwargs)

    class _StubBagel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = _StubLanguageModel()
            self.fail_text_oom_on_call: int | None = None
            self.text_calls: int = 0
            self.vit_autocast_flags: list[bool] = []
            self.vae_calls: int = 0

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return None

        def prepare_prompts(self, curr_kvlens, curr_rope, prompts, tokenizer, new_token_ids):
            n_tok = max(2, len(str(prompts[0]).split()))
            return (
                {"packed_text_ids": torch.arange(n_tok, dtype=torch.long)},
                [int(curr_kvlens[0]) + n_tok],
                [int(curr_rope[0]) + n_tok],
            )

        def forward_cache_update_text(self, pkv, **inp):
            self.text_calls += 1
            n_tok = int(inp["packed_text_ids"].shape[0])
            for lidx in range(pkv.num_layers):
                k_new = torch.full((n_tok, num_kv_heads, head_dim), float(self.text_calls + lidx), dtype=torch.float32)
                v_new = torch.full((n_tok, num_kv_heads, head_dim), float(self.text_calls * 2 + lidx), dtype=torch.float32)
                prev_k = pkv.key_cache[lidx]
                prev_v = pkv.value_cache[lidx]
                pkv.key_cache[lidx] = k_new if prev_k is None else torch.cat([prev_k, k_new], dim=0)
                pkv.value_cache[lidx] = v_new if prev_v is None else torch.cat([prev_v, v_new], dim=0)
                if self.fail_text_oom_on_call is not None and self.text_calls == self.fail_text_oom_on_call and lidx == 0:
                    raise VmmOutOfMemoryError("injected prepare_turn OOM after layer 0 mutation")
            return pkv

        def prepare_vae_images(self, curr_kvlens, curr_rope, images, transforms, new_token_ids):
            t_img = transforms(images[0])
            return {"padded_latent": t_img.unsqueeze(0)}, [int(curr_kvlens[0]) + 4], [int(curr_rope[0]) + 4]

        def forward_cache_update_vae(self, vae, pkv, **vi):
            self.vae_calls += 1
            for lidx in range(pkv.num_layers):
                k_new = torch.ones((4, num_kv_heads, head_dim), dtype=torch.float32)
                v_new = torch.ones((4, num_kv_heads, head_dim), dtype=torch.float32)
                prev_k = pkv.key_cache[lidx]
                prev_v = pkv.value_cache[lidx]
                pkv.key_cache[lidx] = k_new if prev_k is None else torch.cat([prev_k, k_new], dim=0)
                pkv.value_cache[lidx] = v_new if prev_v is None else torch.cat([prev_v, v_new], dim=0)
            return pkv

        def prepare_vit_images(self, curr_kvlens, curr_rope, images, transforms, new_token_ids):
            self.vit_autocast_flags.append(bool(torch.is_autocast_enabled()))
            _ = transforms(images[0])
            return {"packed_vit_tokens": torch.ones((3, hidden), dtype=torch.float32)}, [int(curr_kvlens[0]) + 3], [int(curr_rope[0]) + 3]

        def forward_cache_update_vit(self, pkv, **vti):
            for lidx in range(pkv.num_layers):
                k_new = torch.full((3, num_kv_heads, head_dim), 2.0, dtype=torch.float32)
                v_new = torch.full((3, num_kv_heads, head_dim), 3.0, dtype=torch.float32)
                prev_k = pkv.key_cache[lidx]
                prev_v = pkv.value_cache[lidx]
                pkv.key_cache[lidx] = k_new if prev_k is None else torch.cat([prev_k, k_new], dim=0)
                pkv.value_cache[lidx] = v_new if prev_v is None else torch.cat([prev_v, v_new], dim=0)
            return pkv

        def prepare_start_tokens(self, curr_kvlens, curr_rope, new_token_ids):
            return {
                "packed_start_tokens": torch.tensor([1], dtype=torch.long),
                "packed_query_position_ids": torch.tensor([int(curr_rope[0])], dtype=torch.long),
            }

        def generate_image(self, **kwargs: Any) -> tuple[Any]:
            return (torch.zeros((1, 3, 8, 8), dtype=torch.float32),)

    class _StubTokenizer:
        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(f"tok{i}" for i in ids)

    class _StubImageProcessor:
        image_mean = [0.5, 0.5, 0.5]
        image_std = [0.5, 0.5, 0.5]

        def __call__(self, images: Any, return_tensors: str = "pt") -> Any:
            return SimpleNamespace(pixel_values=torch.zeros((1, 3, 16, 16), dtype=torch.float32))

    bagel = _StubBagel()
    vae = _StubVae()

    def _forward_single(req: Any, sampling: Any, prepare_only: bool = True) -> dict[str, Any]:
        return {
            "gen_params": SimpleNamespace(
                num_timesteps=int(sampling.num_inference_steps),
                timestep_shift=3.0,
                cfg_text_scale=4.0,
                cfg_img_scale=1.5,
                cfg_interval=[0.4, 1.0],
                cfg_renorm_min=0.0,
                cfg_renorm_type="global",
            ),
            "image_shape": [int(sampling.height), int(sampling.width)],
            "gen_context": {"past_key_values": getattr(sampling, "past_key_values", None)},
            "cfg_text_context": {"past_key_values": getattr(sampling, "cfg_text_past_key_values", None)},
            "cfg_img_context": {"past_key_values": getattr(sampling, "cfg_img_past_key_values", None)},
            "generation_input": {"packed_init_noises": torch.zeros((4, hidden), dtype=torch.float32)},
            "cfg_text_packed_position_ids": None,
            "cfg_img_packed_position_ids": None,
        }

    def _decode_image_from_latent(bagel_mod: Any, vae_mod: Any, lat: Any, image_shape: list[int]) -> list[Any]:
        return [Image.new("RGB", (16, 16), color=(24, 96, 180))]

    pipeline = SimpleNamespace(
        device=torch.device("cpu"),
        bagel=bagel,
        vae=vae,
        tokenizer=_StubTokenizer(),
        image_processor=_StubImageProcessor(),
        new_token_ids={"eos_token_id": 99, "bos_token_id": 1, "start_of_image": 2, "end_of_image": 3},
        _forward_single=_forward_single,
        _decode_image_from_latent=_decode_image_from_latent,
        scheduler=None,
        scheduler_kwargs={},
    )
    return pipeline, _StubNaiveCache


def _build_internvlu_stub(torch: Any):
    """Minimal CPU InternVL-U pipeline stub implementing the exact public contract expected by `InternVLUCPTGAdapter`."""

    class _StubBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones((4, 4), dtype=torch.float32))

    class _StubDecoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList([_StubBlock(), _StubBlock()])

    class _StubVlm(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones((4, 4), dtype=torch.float32))

        def generate_hidden_states(self, input_ids, attention_mask, pixel_values=None):
            b, s = input_ids.shape
            return SimpleNamespace(hidden_states=torch.ones((b, s, 8), dtype=torch.float32))

    class _StubVae(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones((4, 4), dtype=torch.float32))

        def encode(self, x: Any) -> Any:
            return x

        def decode(self, x: Any) -> Any:
            return x

    class _StubImagePipeline:
        def __init__(self) -> None:
            self.pixels_to_latents_calls: int = 0
            self.call_kwargs_history: list[dict[str, Any]] = []

        def pixels_to_latents(self, x: Any) -> Any:
            self.pixels_to_latents_calls += 1
            return x

        def latents_to_pixels(self, lat: Any) -> Any:
            return torch.full((1, 3, 16, 16), 0.25, dtype=torch.float32)

        def __call__(self, **kwargs: Any) -> Any:
            self.call_kwargs_history.append(dict(kwargs))
            return SimpleNamespace(images=torch.full((1, 3, 16, 16), 0.25, dtype=torch.float32))

    class _StubProcessor:
        def __init__(self) -> None:
            self.image_gen_processor = SimpleNamespace(merge_size=2, patch_size=8)

        def __call__(self, prompt, image=None, generation_mode="image", padding=True, return_tensors="pt", height=512, width=512):
            out = {
                "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
                "attention_mask": torch.ones((1, 4), dtype=torch.long),
                "generation_flags": torch.tensor([[0, 0, 1, 1]], dtype=torch.long),
            }
            if image is not None:
                out["pixel_values"] = torch.ones((1, 3, 16, 16), dtype=torch.float32)
                out["pixel_values_gen"] = torch.ones((1, 3, 16, 16), dtype=torch.float32)
            return out

    class _StubTokenizer:
        pad_token_id = 0
        eos_token_id = 99
        unk_token_id = 98

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 98

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(f"w{i}" for i in ids)

    class _StubPipeline:
        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.generation_decoder = _StubDecoder()
            self.vlm = _StubVlm()
            self.vae = _StubVae()
            self.image_pipeline = _StubImagePipeline()
            self.processor = _StubProcessor()
            self.tokenizer = _StubTokenizer()
            self.prepare_diff_calls: int = 0

        def _prepare_diffusion_inputs(self, **kwargs: Any) -> dict[str, Any]:
            self.prepare_diff_calls += 1
            return {
                "prompt_embeds": kwargs["vlm_hidden_states"].clone(),
                "cond_flag": int(kwargs.get("pixel_values_gen") is not None),
            }

        def __call__(self, prompt, image=None, generation_mode="text", max_new_tokens=8, do_sample=False):
            prompts = prompt if isinstance(prompt, list) else [prompt]
            # Emit genuine tokens followed by EOS (99) and right-padding (0) to verify trimming.
            rows = []
            for idx, _ in enumerate(prompts):
                row = [10 + idx, 20 + idx, 99, 0, 0][: max(3, int(max_new_tokens))]
                rows.append(row)
            return SimpleNamespace(generate_output=torch.tensor(rows, dtype=torch.long))

    return _StubPipeline()


# ==================== 3. BagelCPTGAdapter Public Seams ====================


def test_bagel_adapter_cascade_cfg_runtime_wiring_and_atomic_oom_rollback(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")

    # 1. Verify `allow_cascade_cfg_split` is wired at runtime onto `adapter.interceptor` (no source grep!).
    for flag in (False, True):
        pipe, cache_cls = _build_bagel_stub(torch)
        pol = EnginePolicyConfig.from_preset(
            "morphserve",
            num_gpus=1,
            use_tripool_vmm=False,
            use_expert_pager=False,
            use_module3_cow_loopback=True,
            allow_cascade_cfg_split=flag,
            preemption_mode="non_preemptive",
        )
        adapter = BagelCPTGAdapter(
            rank=0,
            policy=pol,
            bench_root=tmp_path,
            pipeline=pipe,
            naive_cache_cls=cache_cls,
            device=torch.device("cpu"),
        )
        try:
            adapter.bind_runtime_resources()
            assert adapter.interceptor.cfg_enabled is True
            assert adapter.interceptor.cfg_allow_cascade_split is flag
        finally:
            adapter.close()

    # 2. Verify atomic KV rollback on OOM in `prepare_turn` AND `decode_ar_batch`.
    pipe, cache_cls = _build_bagel_stub(torch)
    pol = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=1,
        use_tripool_vmm=False,
        use_expert_pager=False,
        use_module3_cow_loopback=False,
        preemption_mode="non_preemptive",
    )
    adapter = BagelCPTGAdapter(
        rank=0,
        policy=pol,
        bench_root=tmp_path,
        pipeline=pipe,
        naive_cache_cls=cache_cls,
        device=torch.device("cpu"),
    )
    try:
        adapter.bind_runtime_resources()
        b0 = adapter.prepare_turn("s1", {"prompt": "first clean turn", "prepare_for_dit": False})
        packed_before = adapter.pack_state("s1")
        assert b0 == packed_before.logical_bytes and b0 > 0

        # Inject mid-layer OOM on the next `prepare_turn` call.
        pipe.bagel.fail_text_oom_on_call = pipe.bagel.text_calls + 1
        with pytest.raises(VmmOutOfMemoryError):
            adapter.prepare_turn("s1", {"prompt": "second failing turn", "prepare_for_dit": False})

        # KV state must be rolled back atomically to the exact pre-turn length & bytes across all layers!
        packed_after_prep = adapter.pack_state("s1")
        assert packed_after_prep.logical_bytes == packed_before.logical_bytes
        assert torch.equal(packed_after_prep.payload, packed_before.payload)

        # Inject mid-layer OOM during `decode_ar_batch`.
        pipe.bagel.fail_text_oom_on_call = None
        pipe.bagel.language_model.model.fail_ar_oom = True
        with pytest.raises(VmmOutOfMemoryError):
            adapter.decode_ar_batch([{"ctx_id": "s1", "max_ar_tokens": 2, "_skip_prepare": True}])

        packed_after_ar = adapter.pack_state("s1")
        assert packed_after_ar.logical_bytes == packed_before.logical_bytes
        assert torch.equal(packed_after_ar.payload, packed_before.payload)
    finally:
        adapter.close()


def test_bagel_adapter_non_vmm_host_swap_and_unified_image_update(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")

    img_path = tmp_path / "sample.png"
    Image.new("RGB", (32, 32), color=(40, 120, 200)).save(img_path)

    pipe, cache_cls = _build_bagel_stub(torch)
    pol = EnginePolicyConfig.from_preset(
        "monolithic_dp",
        num_gpus=1,
        use_tripool_vmm=False,
        use_expert_pager=False,
        use_module3_cow_loopback=False,
        preemption_mode="non_preemptive",
    )
    adapter = BagelCPTGAdapter(
        rank=0,
        policy=pol,
        bench_root=tmp_path,
        pipeline=pipe,
        naive_cache_cls=cache_cls,
        device=torch.device("cpu"),
    )
    try:
        adapter.bind_runtime_resources()
        adapter.prepare_turn("s_idle", {"prompt": "alpha idle turn", "prepare_for_dit": False})
        adapter.prepare_turn("s_keep", {"prompt": "beta active turn", "prepare_for_dit": False})
        before_swap = adapter.pack_state("s_idle")

        # Evict idle context to host pinned bundle via canonical serializer.
        reclaimed = adapter.evict_idle_kv_to_host(target_free_bytes=1 << 40, exclude_ctx_ids=("s_keep",))
        assert reclaimed > 0
        st_out = adapter.memory_and_vmm_stats()
        assert st_out["kv_host_swap_outs"] == 1
        assert st_out["kv_host_swap_ins"] == 0

        # Accessing `pack_state("s_idle")` restores from host bundle bit-for-bit and increments swap-ins!
        after_restore = adapter.pack_state("s_idle")
        assert torch.equal(after_restore.payload, before_swap.payload)
        st_in = adapter.memory_and_vmm_stats()
        assert st_in["kv_host_swap_ins"] == 1

        # Unified PIL image update must run ViT preparation strictly outside `autocast(bf16)`.
        adapter.prepare_turn(
            "s_keep",
            {"prompt": "edit image", "image_paths": [str(img_path)], "prepare_for_dit": True},
        )
        assert pipe.bagel.vit_autocast_flags == [False]
        assert pipe.bagel.vae_calls >= 1

        # Generate DiT image and verify output PNG + follow-up `use_prev_image=True`.
        out_png = tmp_path / "bagel_dit.png"
        dit_out = adapter.generate_dit(
            "s_keep",
            {"height": 512, "width": 512, "dit_steps": 2, "prompt": "edit image", "save_tmp_image_path": str(out_png)},
        )
        assert dit_out["status"] == "ok"
        assert out_png.is_file()

        # Non-CoW `use_prev_image=True` reuses in-memory `last_img_pil` directly (no PNG disk reload)
        sess_keep = adapter._ctx_store["s_keep"]
        assert sess_keep.last_img_pil is not None
        load_calls: list[str] = []
        orig_load_pil = adapter._load_pil

        def _spy_load_pil(rel_path: str) -> Any:
            load_calls.append(rel_path)
            return orig_load_pil(rel_path)

        adapter._load_pil = _spy_load_pil  # type: ignore[method-assign]
        adapter.prepare_turn("s_keep", {"prompt": "inspect prev", "use_prev_image": True, "prepare_for_dit": False})
        assert load_calls == []
    finally:
        adapter.close()


def test_bagel_adapter_q1_pending_vae_idle_kv_swap_retry_and_hwm_order(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")

    img_path = tmp_path / "q1_src.png"
    Image.new("RGB", (32, 32), color=(110, 70, 190)).save(img_path)

    # 1. Q1 Turn 0 (`ar_only` + image) records `pending_vae_only_paths` -> Turn 1 (`dit_edit`) injects VAE once without duplicating ViT
    pipe, cache_cls = _build_bagel_stub(torch)
    pol_swap = EnginePolicyConfig.from_preset(
        "monolithic_kv_swap",
        num_gpus=1,
        use_tripool_vmm=False,
        use_expert_pager=False,
        use_module3_cow_loopback=False,
        preemption_mode="non_preemptive",
    )
    adapter = BagelCPTGAdapter(
        rank=0,
        policy=pol_swap,
        bench_root=tmp_path,
        pipeline=pipe,
        naive_cache_cls=cache_cls,
        device=torch.device("cpu"),
    )
    try:
        adapter.bind_runtime_resources()
        adapter.prepare_turn(
            "q1_sess",
            {"prompt": "describe source image", "image_paths": [str(img_path)], "prepare_for_dit": False},
        )
        assert len(pipe.bagel.vit_autocast_flags) == 1
        assert pipe.bagel.vae_calls == 0
        assert adapter._ctx_store["q1_sess"].pending_vae_only_paths == [str(img_path)]

        # Turn 1: `dit_edit` with no explicit `image_paths` consumes `pending_vae_only_paths` for VAE-only update!
        adapter.prepare_turn(
            "q1_sess",
            {"prompt": "turn into oil painting", "image_paths": [], "use_prev_image": False, "prepare_for_dit": True},
        )
        assert pipe.bagel.vae_calls == 1
        assert len(pipe.bagel.vit_autocast_flags) == 1
        assert adapter._ctx_store["q1_sess"].pending_vae_only_paths == []

        # 2. `monolithic_kv_swap` (`use_idle_kv_swap=True`) recovers from transient OOM by evicting idle KV and retrying!
        adapter.prepare_turn("idle_victim", {"prompt": "old idle context", "prepare_for_dit": False})
        pipe.bagel.fail_text_oom_on_call = pipe.bagel.text_calls + 1
        kv_after_retry = adapter.prepare_turn("fresh_req", {"prompt": "retry after swap", "prepare_for_dit": False})
        assert kv_after_retry > 0
        assert adapter.memory_and_vmm_stats()["kv_host_swap_outs"] >= 1
    finally:
        adapter.close()

    # 3. Verify `_update_hwm()` executes BEFORE `naive_offloader.drop_from_gpu()` in `generate_dit` teardown.
    pipe2, cache_cls2 = _build_bagel_stub(torch)
    pol_naive = EnginePolicyConfig.from_preset(
        "naive_host_offload",
        num_gpus=1,
        use_tripool_vmm=False,
        use_expert_pager=False,
        use_naive_offload=True,
        use_module3_cow_loopback=False,
        preemption_mode="non_preemptive",
    )
    adapter2 = BagelCPTGAdapter(
        rank=0,
        policy=pol_naive,
        bench_root=tmp_path,
        pipeline=pipe2,
        naive_cache_cls=cache_cls2,
        device=torch.device("cpu"),
    )
    try:
        adapter2.bind_runtime_resources()
        assert adapter2.naive_offloader is not None
        adapter2.prepare_turn("n0", {"prompt": "draw bridge", "prepare_for_dit": True})
        order: list[str] = []
        orig_hwm = adapter2._update_hwm
        orig_drop = adapter2.naive_offloader.drop_from_gpu

        def _rec_hwm() -> None:
            order.append("hwm")
            orig_hwm()

        def _rec_drop(*, force: bool = False) -> None:
            order.append("drop")
            orig_drop(force=force)

        adapter2._update_hwm = _rec_hwm  # type: ignore[method-assign]
        adapter2.naive_offloader.drop_from_gpu = _rec_drop  # type: ignore[method-assign]
        out = adapter2.generate_dit("n0", {"height": 512, "width": 512, "dit_steps": 2, "prompt": "draw bridge"})
        assert out["status"] == "ok"
        assert "drop" in order
        assert order.index("hwm") < order.index("drop")
    finally:
        adapter2.close()


# ==================== 4. InternVLUCPTGAdapter Public Seams ====================


def test_internvl_u_adapter_edit_preencode_no_monkeypatch_and_hwm(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")

    img_path = tmp_path / "edit_src.png"
    Image.new("RGB", (32, 32), color=(90, 150, 60)).save(img_path)

    pipe = _build_internvlu_stub(torch)
    orig_pixels_to_latents = pipe.image_pipeline.pixels_to_latents
    pol = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=1,
        model_family="internvl_u",
        use_tripool_vmm=False,
        use_expert_pager=True,
        preemption_mode="non_preemptive",
    )
    adapter = InternVLUCPTGAdapter(
        rank=0,
        policy=pol,
        bench_root=tmp_path,
        pipeline=pipe,
        device=torch.device("cpu"),
    )
    try:
        assert adapter.pager is not None
        assert adapter.pager.spec.vae_encode_restore == "none"
        assert adapter.available_kv_bytes() >= 0

        # Pre-encode edit turn into bridge tensors outside generation_mode (lazy pack: no eager flat concat).
        b_bytes = adapter.prepare_turn(
            "iv0",
            {
                "prompt": "make sky dramatic",
                "image_paths": [str(img_path)],
                "height": 512,
                "width": 512,
                "prepare_for_dit": True,
            },
        )
        assert b_bytes > 0
        assert "packed_flat" not in adapter._ctx_store["iv0"]
        assert pipe.prepare_diff_calls == 1

        # Pack & unpack bridge state roundtrip
        packed = adapter.pack_state("iv0")
        assert packed.logical_bytes == b_bytes
        unpacked_b = adapter.unpack_state("iv0_rx", packed.meta, packed.payload)
        assert unpacked_b == b_bytes

        # Run generate_dit and confirm `pixels_to_latents` was NEVER monkey-patched!
        out_png = tmp_path / "ivlu_out.png"
        res = adapter.generate_dit(
            "iv0_rx",
            {"height": 512, "width": 512, "dit_steps": 2, "save_tmp_image_path": str(out_png)},
        )
        assert res["status"] == "ok"
        assert out_png.is_file()
        assert pipe.image_pipeline.pixels_to_latents == orig_pixels_to_latents

        # Batched AR decoding strips right-padding and EOS cleanly.
        ar_outs = adapter.decode_ar_batch(
            [
                {"ctx_id": "ar0", "prompt": "question 0", "max_ar_tokens": 5},
                {"ctx_id": "ar1", "prompt": "question 1", "max_ar_tokens": 5},
            ]
        )
        assert len(ar_outs) == 2
        assert all(o["tokens"] == 3 for o in ar_outs)  # [tok0, tok1, EOS], padding stripped

        adapter.reset_peak_memory_stats()
        stats = adapter.memory_and_vmm_stats()
        assert "peak_reserved_mib" in stats
        assert "vmm_physical_pool_mib" in stats
    finally:
        adapter.close()


def test_internvl_u_adapter_token_timing_streamer_and_rolling_history(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import time

    pipe = _build_internvlu_stub(torch)
    seen_prompts: list[str] = []

    def _stub_generate(input_ids, attention_mask, max_new_tokens=8, do_sample=False, streamer=None, **_kw):
        if streamer is not None:
            # Prompt 2D tensor must be skipped; each subsequent 1D token step records a real timestamp.
            streamer.put(torch.zeros((1, 4), dtype=torch.long))
            for tok_id in (11, 22, 99):
                time.sleep(0.002)
                streamer.put(torch.tensor([tok_id], dtype=torch.long))
            streamer.end()
        return SimpleNamespace(generate_output=torch.tensor([[11, 22, 99, 0]], dtype=torch.long))

    orig_proc = pipe.processor.__call__

    def _spy_proc(prompt, image=None, generation_mode="image", padding=True, return_tensors="pt", height=512, width=512):
        if generation_mode == "text":
            seen_prompts.append(str(prompt))
        return orig_proc(
            prompt=prompt,
            image=image,
            generation_mode=generation_mode,
            padding=padding,
            return_tensors=return_tensors,
            height=height,
            width=width,
        )

    pipe.processor = _spy_proc
    pipe.vlm.generate = lambda **kw: None
    pipe._generate = _stub_generate

    pol = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=1,
        model_family="internvl_u",
        use_tripool_vmm=False,
        use_expert_pager=False,
        preemption_mode="non_preemptive",
    )
    adapter = InternVLUCPTGAdapter(
        rank=0,
        policy=pol,
        bench_root=tmp_path,
        pipeline=pipe,
        device=torch.device("cpu"),
    )
    try:
        kv0 = adapter.prepare_turn("hist0", {"prompt": "What is in the room?", "prepare_for_dit": False})
        out0 = adapter.decode_ar("hist0", max_tokens=4)
        assert out0["tokens"] == 3
        assert out0["ttft_ms"] > 0.0
        assert len(out0["tpots_ms"]) == 2
        assert all(t > 0.0 for t in out0["tpots_ms"])

        # Turn 2 must prepend rolling multi-turn User/Assistant history into the VLM prompt and grow context bytes.
        kv1 = adapter.prepare_turn("hist0", {"prompt": "What color is the chair?", "prepare_for_dit": False})
        assert kv1 > kv0
        _ = adapter.decode_ar("hist0", max_tokens=4)
        assert len(seen_prompts) == 2
        assert "User: What is in the room?" in seen_prompts[1]
        assert "Assistant:" in seen_prompts[1]
        assert "User: What color is the chair?" in seen_prompts[1]

        # Rolling history must survive `pack_state` / `unpack_state` across GPU handoff!
        adapter._ctx_store["hist0"]["diff_inp"] = {"prompt_embeds": torch.ones((1, 2, 4), dtype=torch.float32)}
        adapter._ctx_store["hist0"]["gh"] = 512
        adapter._ctx_store["hist0"]["gw"] = 512
        packed = adapter.pack_state("hist0")
        assert len(packed.meta["history"]) == 2
        adapter.unpack_state("hist0_rx", packed.meta, packed.payload)
        assert len(adapter._ctx_store["hist0_rx"]["history"]) == 2
    finally:
        adapter.close()


# ==================== 5. NaiveHostOffloader & StaticFissionDropper ====================


def test_naive_host_offloader_and_static_fission_dropper_lifecycle() -> None:
    torch = pytest.importorskip("torch")

    pipe, _ = _build_bagel_stub(torch, num_layers=2, hidden=8)
    spec = build_bagel_expert_partition(pipe, role="generation", super_handle_mib=2, wrap_vae=False)
    gen_params = [ps.param_ref for plan in spec.plans for ps in plan.params]
    und_params = [p for n, p in pipe.bagel.language_model.model.layers.named_parameters() if "moe_gen" not in n]
    assert len(gen_params) > 0 and len(und_params) > 0

    originals = [p.detach().clone() for p in gen_params]

    offloader = NaiveHostOffloader(spec, device=torch.device("cpu"))
    try:
        moved = offloader.offload_to_cpu()
        assert moved > 0
        assert offloader.is_resident is False
        assert offloader.hold_depth == 0
        assert all(p.numel() == 0 for p in gen_params)
        assert all(p.numel() > 0 for p in und_params)

        assert offloader.swap_in_sync() is True
        assert offloader.is_resident is True
        assert all(torch.equal(p.detach(), orig) for p, orig in zip(gen_params, originals))
        assert offloader.swap_in_sync() is False  # Already resident

        offloader.drop_from_gpu()
        assert offloader.is_resident is False
        assert all(p.numel() == 0 for p in gen_params)

        # Reference-counted `hold_resident()` + `acquire_resident()` / `release_resident()` prevent double H2D
        with offloader.hold_resident():
            assert offloader.is_resident is True
            assert offloader.hold_depth == 1
            # Non-forced drop must be deferred while held
            offloader.drop_from_gpu()
            assert offloader.is_resident is True
            assert offloader.acquire_resident(swap_in=True) is False
            assert offloader.hold_depth == 2
            offloader.release_resident(drop_when_zero=True)
            assert offloader.hold_depth == 1
            assert offloader.is_resident is True
        assert offloader.hold_depth == 0
        assert offloader.is_resident is False

        # Forced drop overrides active hold depth cleanly
        offloader.acquire_resident(swap_in=True)
        assert offloader.is_resident is True
        offloader.drop_from_gpu(force=True)
        assert offloader.is_resident is False
        offloader.release_resident(drop_when_zero=False)
    finally:
        offloader.close()

    # Restore weights and test StaticFissionDropper
    for p, orig in zip(gen_params, originals):
        p.data = orig.clone()
    dropper = StaticFissionDropper(spec, device=torch.device("cpu"))
    try:
        dropped = dropper.drop()
        assert dropped > 0
        assert all(p.numel() == 0 for p in gen_params)
        assert all(p.numel() > 0 for p in und_params)
    finally:
        dropper.close()


def test_bagel_update_image_ctx_uses_generation_mode_without_scoped_vae(tmp_path: Path) -> None:
    """Regression test for `no_m1_scoped_vae` `err=52`: `forward_cache_update_vae` runs `mode='gen'`
    Triton kernels and MUST enter `pager.generation_mode` even when `use_scoped_vae=False`, while
    skipping re-entrant pacer acquisition when `pacer_already_held=True`."""
    torch = pytest.importorskip("torch")
    from contextlib import contextmanager
    from PIL import Image

    pipe, cache_cls = _build_bagel_stub(torch, num_layers=2, hidden=8)
    pol = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=1,
        use_tripool_vmm=False,
        use_expert_pager=False,
        use_scoped_vae=False,
        preemption_mode="non_preemptive",
    )
    adapter = BagelCPTGAdapter(
        rank=0,
        policy=pol,
        bench_root=tmp_path,
        pipeline=pipe,
        naive_cache_cls=cache_cls,
        device=torch.device("cpu"),
    )
    calls: list[dict[str, Any]] = []

    class _SpyPager:
        @contextmanager
        def generation_mode(self, **kwargs: Any):
            calls.append(dict(kwargs))
            yield

    adapter.pager = _SpyPager()  # type: ignore[assignment]
    adapter.vmm = object()  # type: ignore[assignment]
    adapter.pacer = object()
    ctx = {"past_key_values": cache_cls(2), "kv_lens": [0], "ropes": [0]}
    img = Image.new("RGB", (16, 16), color=(10, 20, 30))

    try:
        adapter._update_image_ctx(ctx, img, update_vae=True, update_vit=False, pacer_already_held=False)
        adapter._update_image_ctx(ctx, img, update_vae=True, update_vit=False, pacer_already_held=True)
        assert len(calls) == 2
        assert calls[0]["prefetch_all"] is True
        assert calls[0]["pacer"] is adapter.pacer
        assert calls[1]["prefetch_all"] is True
        assert calls[1]["pacer"] is None
    finally:
        adapter.pager = None
        adapter.vmm = None
        adapter.close()


def test_internvlu_bridge_pack_inline_metadata_and_16b_alignment() -> None:
    """Small int64/bool grid metadata tensors serialize inline in JSON `meta` and bulk tensors stay 16B-aligned."""
    torch = pytest.importorskip("torch")
    from morphserve.models.internvl_u_adapter import pack_internvlu_bridge_state, unpack_internvlu_bridge_state

    diff_inp = {
        "encoder_hidden_states": [torch.randn((5, 8), dtype=torch.bfloat16)],
        "encoder_image_token_mask": [torch.tensor([True, False, True] * 25, dtype=torch.bool)],  # 75 bytes (odd!)
        "image_fhw_cond": [torch.zeros((0, 3), dtype=torch.int64)],
        "image_grid_thw_gen": torch.tensor([[1, 32, 32]], dtype=torch.int64),
        "conditional_image": [torch.randn((1, 3, 4, 4), dtype=torch.float32)],
        "image_hidden_states": None,
    }
    meta, flat = pack_internvlu_bridge_state(diff_inp, device=torch.device("cpu"))
    assert meta["tree"]["image_grid_thw_gen"]["kind"] == "inline_tensor"
    assert meta["tree"]["image_fhw_cond"]["items"][0]["kind"] == "inline_tensor"
    # Bulk tensor following odd-length 75-byte bool mask MUST be 16-byte aligned.
    cond_node = meta["tree"]["conditional_image"]["items"][0]
    assert cond_node["kind"] == "tensor"
    assert int(cond_node["offset"]) % 16 == 0

    restored = unpack_internvlu_bridge_state(meta, flat)
    assert torch.equal(restored["image_grid_thw_gen"], diff_inp["image_grid_thw_gen"])
    assert tuple(restored["image_fhw_cond"][0].shape) == (0, 3)
    assert restored["image_fhw_cond"][0].dtype == torch.int64
    assert torch.equal(restored["encoder_hidden_states"][0], diff_inp["encoder_hidden_states"][0])
    assert torch.equal(restored["encoder_image_token_mask"][0], diff_inp["encoder_image_token_mask"][0])
    assert torch.equal(restored["conditional_image"][0], diff_inp["conditional_image"][0])
    assert restored["image_hidden_states"] is None

    with pytest.raises(ValueError, match="truncated"):
        unpack_internvlu_bridge_state(meta, flat[:-1])


def test_internvlu_step_preemption_regime_a_vs_regime_b_guard(tmp_path: Path) -> None:
    """Regime A services arriving AR turns at DiT step boundaries with OOM isolation; Regime B disables mid-DiT preemption."""
    torch = pytest.importorskip("torch")
    from PIL import Image

    class _FakeScheduler:
        def __init__(self) -> None:
            self.steps_called = 0

        def step(self, noise_pred: Any, t: Any, latents: Any, return_dict: bool = False) -> tuple[Any]:
            self.steps_called += 1
            return (latents,)

    class _StepPipe:
        def __init__(self) -> None:
            self.scheduler = _FakeScheduler()
            self.orig_step = self.scheduler.step
            self.step_wrapped_seen: list[bool] = []

        def __call__(
            self,
            *,
            num_inference_steps: int = 4,
            callback_on_step_end: Any = None,
            **kwargs: Any,
        ) -> Any:
            # Must NOT use upstream's buggy `callback_on_step_end` hook.
            assert callback_on_step_end is None
            self.step_wrapped_seen.append(self.scheduler.step != self.orig_step)
            latents = torch.zeros((1, 4, 8, 8))
            for step_i in range(num_inference_steps):
                latents = self.scheduler.step(latents, step_i, latents, return_dict=False)[0]
            if kwargs.get("output_type") == "latent":
                return SimpleNamespace(images=latents)
            return SimpleNamespace(images=[Image.new("RGB", (32, 32), color=(40, 80, 120))])

    def _make_stub_pipe():
        step_pipe = _StepPipe()
        proc = SimpleNamespace(image_gen_processor=SimpleNamespace(merge_size=2, patch_size=8))
        tok = SimpleNamespace(
            pad_token_id=0,
            eos_token_id=2,
            unk_token_id=1,
            convert_tokens_to_ids=lambda _s: -1,
            decode=lambda seq, skip_special_tokens=True: "step preempt answer",
        )
        pipe = SimpleNamespace(
            device=torch.device("cpu"),
            processor=proc,
            tokenizer=tok,
            vlm=None,
            generation_decoder=None,
            image_pipeline=step_pipe,
        )
        return pipe, step_pipe

    # 1. Regime A (unconstrained): callback_on_step_end fires, serves valid AR & isolates error without killing DiT!
    pipe_a, step_pipe_a = _make_stub_pipe()
    pol_a = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=1,
        model_family="internvl_u",
        use_tripool_vmm=False,
        use_expert_pager=False,
        preemption_mode="layer_chunk",
    )
    ad_a = InternVLUCPTGAdapter(rank=0, policy=pol_a, bench_root=tmp_path, pipeline=pipe_a, device=torch.device("cpu"))
    try:
        ad_a._ctx_store["dit_a"] = {
            "prompt": "draw a cat",
            "diff_inp": {},
            "gh": 32,
            "gw": 32,
            "bridge_bytes": 64,
        }
        ad_a._ctx_store["ar_ok"] = {"prompt": "describe", "history": [], "images": [], "bridge_bytes": 64}
        ad_a._ctx_store["ar_bad"] = {"prompt": "bad", "history": [], "images": [], "bridge_bytes": 64}

        def _fake_decode_ar_batch(batch_cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
            if len(batch_cmds) > 1 or any(c.get("ctx_id") == "ar_bad" for c in batch_cmds):
                if len(batch_cmds) > 1:
                    raise RuntimeError("injected batch error")
                raise MemoryError("out of memory on ar_bad")
            return [
                {
                    "text": "ok reply",
                    "tokens": 2,
                    "ttft_ms": 12.0,
                    "tpots_ms": [8.0],
                    "kv_bytes": 64,
                }
            ]

        ad_a.decode_ar_batch = _fake_decode_ar_batch  # type: ignore[method-assign]
        queued_batches = [
            [
                {"cmd_id": "c_ok", "ctx_id": "ar_ok", "prompt": "describe", "max_ar_tokens": 4},
                {"cmd_id": "c_bad", "ctx_id": "ar_bad", "prompt": "bad", "max_ar_tokens": 4},
            ],
            [],
            [],
            [],
        ]
        acks: list[dict[str, Any]] = []
        res_a = ad_a.generate_dit(
            "dit_a",
            {"height": 32, "width": 32, "dit_steps": 4, "seed": 7},
            poll_preempt_cmds=lambda: queued_batches.pop(0) if queued_batches else [],
            emit_preempt_ack=acks.append,
        )
        assert res_a["status"] == "ok"
        assert step_pipe_a.step_wrapped_seen == [True]
        assert step_pipe_a.scheduler.step == step_pipe_a.orig_step
        assert step_pipe_a.scheduler.steps_called == 4
        assert res_a["yield_count"] == 1
        by_id = {a["cmd_id"]: a for a in acks}
        assert by_id["c_ok"]["status"] == "ok" and by_id["c_ok"]["preempted_mid_dit"] is True
        assert by_id["c_bad"]["status"] == "oom"
    finally:
        ad_a.close()

    # 2. Regime B (quota-constrained without VMM pager, e.g. `prism_tetriserve_coloc` at 12 GiB):
    #    scheduler.step IS symmetrically wrapped so 512px DiT supports step preemption, with per-request
    #    OOM isolation ensuring any AR OOM never aborts the active DiT turn.
    pipe_b, step_pipe_b = _make_stub_pipe()
    pol_b = EnginePolicyConfig.from_preset(
        "prism_tetriserve_coloc",
        num_gpus=1,
        model_family="internvl_u",
        use_tripool_vmm=False,
        use_expert_pager=False,
        gpu_memory_quota_mib=12288.0,
    )
    ad_b = InternVLUCPTGAdapter(rank=0, policy=pol_b, bench_root=tmp_path, pipeline=pipe_b, device=torch.device("cpu"))
    try:
        ad_b._ctx_store["dit_b"] = {
            "prompt": "draw a dog",
            "diff_inp": {},
            "gh": 32,
            "gw": 32,
            "bridge_bytes": 64,
        }
        ad_b._ctx_store["ar_b_ok"] = {"prompt": "describe", "history": [], "images": [], "bridge_bytes": 64}
        ad_b._ctx_store["ar_b_oom"] = {"prompt": "oom", "history": [], "images": [], "bridge_bytes": 64}

        def _fake_decode_ar_b(batch_cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
            if len(batch_cmds) > 1:
                raise RuntimeError("injected batch error")
            if batch_cmds[0].get("ctx_id") == "ar_b_oom":
                raise MemoryError("CUDA out of memory")
            return [{"text": "ok", "tokens": 2, "ttft_ms": 11.0, "tpots_ms": [6.0], "kv_bytes": 64}]

        ad_b.decode_ar_batch = _fake_decode_ar_b  # type: ignore[method-assign]
        queued_b = [
            [
                {"cmd_id": "c_b_ok", "ctx_id": "ar_b_ok", "prompt": "describe", "max_ar_tokens": 4},
                {"cmd_id": "c_b_oom", "ctx_id": "ar_b_oom", "prompt": "oom", "max_ar_tokens": 4},
            ],
            [],
            [],
            [],
        ]
        acks_b: list[dict[str, Any]] = []
        res_b = ad_b.generate_dit(
            "dit_b",
            {"height": 32, "width": 32, "dit_steps": 4, "seed": 7},
            poll_preempt_cmds=lambda: queued_b.pop(0) if queued_b else [],
            emit_preempt_ack=acks_b.append,
        )
        assert res_b["status"] == "ok"
        assert step_pipe_b.step_wrapped_seen == [True]
        assert step_pipe_b.scheduler.step == step_pipe_b.orig_step
        assert res_b["yield_count"] == 1
        by_b = {a["cmd_id"]: a for a in acks_b}
        assert by_b["c_b_ok"]["status"] == "ok" and by_b["c_b_ok"]["preempted_mid_dit"] is True
        assert by_b["c_b_oom"]["status"] == "oom"
    finally:
        ad_b.close()

    # 3. Regime B WITH TriPool-VMM co-paging (`pager` + `vlm_pager` + `vmm`): MUST safely
    #    unpin Decoder, serve mid-DiT AR, re-pin & async-prefetch Decoder tail layers with 0 OOM!
    pipe_c, step_pipe_c = _make_stub_pipe()
    pol_c = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=1,
        model_family="internvl_u",
        use_tripool_vmm=False,
        use_expert_pager=False,
        preemption_mode="step_preemptive",
        gpu_memory_quota_mib=12288.0,
    )
    ad_c = InternVLUCPTGAdapter(rank=0, policy=pol_c, bench_root=tmp_path, pipeline=pipe_c, device=torch.device("cpu"))
    try:
        events: list[str] = []

        class _StubVmm:
            def __init__(self) -> None:
                self.pinned: dict[int, bool] = {0: True, 1: False}
                self.res: dict[int, int] = {0: 4, 1: 2}

            def sync_expert_h2d(self, eid: int) -> None:
                events.append(f"sync_h2d:{eid}")

            def set_expert_pinned(self, eid: int, flag: bool) -> None:
                self.pinned[eid] = bool(flag)
                events.append(f"pin:{eid}:{int(flag)}")

            def expert_resident_count(self, eid: int) -> int:
                return self.res[eid]

            def prefetch_expert_async(self, eid: int, s: int, e: int) -> int:
                self.res[eid] = e
                events.append(f"prefetch:{eid}:{s}:{e}")
                return 2

            def stats_dict(self) -> dict[str, Any]:
                return {
                    "expert_map_us": 0.0,
                    "expert_h2d_submit_us": 0.0,
                    "expert_wait_us": 0.0,
                    "kv_free_bytes": 1024 * 1024 * 1024,
                    "kv_dit_headroom_bytes": 1024 * 1024 * 1024,
                }

        class _StubPager:
            def __init__(self, eid: int) -> None:
                self.expert_id = eid
                self.num_layers = 4
                self._generation_active = True
                self._all_resident_synced = True
                self._has_pending_async_prefetch = False
                self._waited_layers: set[int] = set()
                self._active_pacer_release_cb = None

            def resident_alpha(self) -> float:
                return float(vmm_c.res[self.expert_id]) / float(self.num_layers)

            def _ensure_expert_headroom(self, missing: int) -> int:
                events.append(f"headroom:{self.expert_id}:{missing}")
                return missing

            def wait_layer_if_needed(self, lid: int, tag: str = "") -> None:
                events.append(f"wait:{self.expert_id}:{lid}:{tag}")

            def generation_mode(self, **_kw: Any):
                from contextlib import nullcontext
                return nullcontext()

            def restore_free_super_layers_async(self) -> int:
                return 0

            def suspend_generation_for_preemption(self, *, unpin_expert: bool = False) -> None:
                events.append(f"suspend:{self.expert_id}")
                self._generation_active = False
                self._all_resident_synced = False
                self._waited_layers.clear()
                if unpin_expert:
                    vmm_c.set_expert_pinned(self.expert_id, False)

            def resume_generation_prefetch_async(self, *, pacer: Any = None, rank: int = 0) -> int:
                missing = max(0, self.num_layers - vmm_c.expert_resident_count(self.expert_id))
                vmm_c.set_expert_pinned(self.expert_id, True)
                self._generation_active = True
                if missing > 0:
                    self._ensure_expert_headroom(missing)
                    return vmm_c.prefetch_expert_async(self.expert_id, 0, self.num_layers)
                return 0

        vmm_c = _StubVmm()
        ad_c.vmm = vmm_c  # type: ignore[assignment]
        ad_c.pager = _StubPager(0)  # type: ignore[assignment]
        ad_c.vlm_pager = _StubPager(1)  # type: ignore[assignment]
        pipe_c.image_pipeline.latents_to_pixels = lambda lat: [Image.new("RGB", (32, 32), color=(10, 20, 30))]  # type: ignore[attr-defined]
        ad_c._ctx_store["dit_c"] = {
            "prompt": "draw a fox",
            "diff_inp": {},
            "gh": 32,
            "gw": 32,
            "bridge_bytes": 64,
        }
        ad_c._ctx_store["ar_c"] = {"prompt": "describe", "history": [], "images": [], "bridge_bytes": 64}

        def _fake_ar_c(batch_cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
            # Decoder MUST be unpinned while VLM executes; simulate VLM evicting 2 Decoder tail layers!
            assert vmm_c.pinned[0] is False
            vmm_c.res[0] = 2
            events.append("run_ar")
            return [{"text": "copaged preempt ok", "tokens": 2, "ttft_ms": 15.0, "tpots_ms": [9.0], "kv_bytes": 64}]

        ad_c.decode_ar_batch = _fake_ar_c  # type: ignore[method-assign]
        q_c = [[{"cmd_id": "c_copage", "ctx_id": "ar_c", "prompt": "describe", "max_ar_tokens": 4}], [], [], []]
        acks_c: list[dict[str, Any]] = []
        res_c = ad_c.generate_dit(
            "dit_c",
            {"height": 32, "width": 32, "dit_steps": 4, "seed": 7},
            poll_preempt_cmds=lambda: q_c.pop(0) if q_c else [],
            emit_preempt_ack=acks_c.append,
        )
        assert res_c["status"] == "ok"
        assert step_pipe_c.step_wrapped_seen == [True]
        assert res_c["yield_count"] == 1
        assert len(acks_c) == 1 and acks_c[0]["status"] == "ok" and acks_c[0]["preempted_mid_dit"] is True
        assert "suspend:0" in events and "pin:0:0" in events and "run_ar" in events and "pin:0:1" in events and "prefetch:0:0:4" in events
        assert vmm_c.pinned[0] is True and vmm_c.res[0] == 4
    finally:
        ad_c.vmm = None
        ad_c.pager = None
        ad_c.vlm_pager = None
        ad_c.close()

    # 4. Regime A M4 `layer_chunk` mid-step block preemption + text/multimodal SLO-wave partitioning:
    #    hooks fire between `transformer_blocks`, text-only AR waves run & ACK BEFORE multimodal VQA,
    #    and every forward hook is cleanly removed on exit!
    blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(8)])
    mid_events: list[str] = []

    class _BlockStepScheduler:
        def __init__(self) -> None:
            self.steps_called = 0

        def step(self, *args: Any, **kwargs: Any) -> tuple[str]:
            self.steps_called += 1
            mid_events.append(f"sched_step:{self.steps_called}")
            return ("step_ok",)

    class _BlockImagePipe:
        def __init__(self) -> None:
            self.scheduler = _BlockStepScheduler()

        def __call__(self, *, num_inference_steps: int = 2, **_kwargs: Any) -> Any:
            x = torch.zeros(1)
            for s_idx in range(int(num_inference_steps)):
                for b_idx, blk in enumerate(blocks):
                    x = blk(x)
                    mid_events.append(f"blk:{s_idx}:{b_idx}")
                self.scheduler.step()
            return SimpleNamespace(images=[Image.new("RGB", (32, 32), color=(40, 50, 60))])

    block_img_pipe = _BlockImagePipe()
    pipe_d = SimpleNamespace(
        processor=SimpleNamespace(image_gen_processor=SimpleNamespace(merge_size=1, patch_size=1)),
        image_pipeline=block_img_pipe,
        generation_decoder=SimpleNamespace(decoder=SimpleNamespace(transformer_blocks=blocks)),
        vlm=None,
        vae=None,
    )
    pol_d = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=1,
        model_family="internvl_u",
        use_tripool_vmm=False,
        use_expert_pager=False,
        preemption_mode="layer_chunk",
    )
    ad_d = InternVLUCPTGAdapter(rank=0, policy=pol_d, bench_root=tmp_path, pipeline=pipe_d, device=torch.device("cpu"))
    try:
        ad_d._ctx_store["dit_d"] = {
            "prompt": "draw a mountain",
            "diff_inp": {},
            "gh": 1024,
            "gw": 1024,
            "bridge_bytes": 64,
        }
        wave_calls: list[list[str]] = []

        def _fake_decode_d(batch_cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
            ids = [str(c["cmd_id"]) for c in batch_cmds]
            wave_calls.append(ids)
            mid_events.append("ar_wave:" + ",".join(ids))
            return [
                {"text": f"reply_{cid}", "tokens": 2, "ttft_ms": 10.0, "tpots_ms": [6.0], "kv_bytes": 64}
                for cid in ids
            ]

        ad_d.decode_ar_batch = _fake_decode_d  # type: ignore[method-assign]
        now_s = time.perf_counter()
        polled_once = [
            [
                {
                    "cmd_id": "vqa_img",
                    "ctx_id": "c_vqa",
                    "prompt": "inspect",
                    "image_paths": ["x.png"],
                    "_slo_intact": True,
                    "_slo_budget_ms": 2035.0,
                    "_worker_recv_s": now_s,
                },
                {
                    "cmd_id": "txt_1",
                    "ctx_id": "c_t1",
                    "prompt": "plan 1",
                    "image_paths": [],
                    "_slo_intact": True,
                    "_slo_budget_ms": 250.0,
                    "_worker_recv_s": now_s,
                },
                {
                    "cmd_id": "txt_2",
                    "ctx_id": "c_t2",
                    "prompt": "plan 2",
                    "image_paths": [],
                    "_slo_intact": True,
                    "_slo_budget_ms": 250.0,
                    "_worker_recv_s": now_s,
                },
            ]
        ]
        acks_d: list[dict[str, Any]] = []
        res_d = ad_d.generate_dit(
            "dit_d",
            {"height": 1024, "width": 1024, "dit_steps": 2, "seed": 7},
            poll_preempt_cmds=lambda: polled_once.pop(0) if polled_once else [],
            emit_preempt_ack=acks_d.append,
        )
        assert res_d["status"] == "ok"
        assert res_d["yield_count"] == 1
        # Text-only batch MUST execute and ACK BEFORE the multimodal VQA turn, AND BEFORE `sched_step:1`!
        assert wave_calls == [["txt_1", "txt_2"], ["vqa_img"]]
        assert [a["cmd_id"] for a in acks_d] == ["txt_1", "txt_2", "vqa_img"]
        assert mid_events.index("ar_wave:txt_1,txt_2") < mid_events.index("sched_step:1")
        # All temporary forward hooks MUST be removed in `finally`.
        assert all(len(blk._forward_hooks) == 0 for blk in blocks)
    finally:
        ad_d.close()


def test_bagel_static_fission_gen_rank_drops_unused_ar_vit_and_uniform_oom_retry(tmp_path: Path) -> None:
    """Verify static-fission `gen` ranks drop unused `vit_model`/`connector`/untied `lm_head` while preserving
    `embed_tokens` + understanding layers, and verify uniform worker OOM retry gates `evict_idle_kv_to_host`."""
    torch = pytest.importorskip("torch")

    pipe, cache_cls = _build_bagel_stub(torch, num_layers=2, hidden=8)
    pipe.bagel.vit_model = torch.nn.Linear(8, 8, bias=False)
    pipe.bagel.connector = torch.nn.Linear(8, 8, bias=False)
    pipe.bagel.language_model.model.embed_tokens = torch.nn.Embedding(32, 8)
    assert pipe.bagel.vit_model.weight.numel() == 64
    assert pipe.bagel.connector.weight.numel() == 64
    assert pipe.bagel.language_model.lm_head.weight.numel() == 256

    pol_fis = EnginePolicyConfig.from_preset("static_nccl_fission", num_gpus=8)
    gen_rank = pol_fis.static_gen_ranks[0]
    ad_gen = BagelCPTGAdapter(
        rank=gen_rank,
        policy=pol_fis,
        bench_root=tmp_path,
        pipeline=pipe,
        naive_cache_cls=cache_cls,
        device=torch.device("cpu"),
    )
    try:
        assert ad_gen.role == "gen"
        assert pipe.bagel.vit_model.weight.numel() == 0
        assert pipe.bagel.connector.weight.numel() == 0
        assert pipe.bagel.language_model.lm_head.weight.numel() == 0
        # `embed_tokens` and understanding MoT layers MUST remain intact for tight-MoT `mode="gen"`.
        assert pipe.bagel.language_model.model.embed_tokens.weight.numel() == 256
        assert pipe.bagel.language_model.model.layers[0].mlp_und.weight.numel() == 64
    finally:
        ad_gen.close()

    # Verify colocated baselines (`monolithic_dp`, `monolithic_kv_swap`, `prism_tetriserve_coloc`) NEVER drop
    # `vit_model`/`connector`/`lm_head` even though `policy.role_of(0) == "gen"` when `use_expert_pager=False`,
    # and verify uniform `max_dit_oom_retries = 2` on `monolithic_dp` never calls `evict_idle_kv_to_host`.
    for coloc_preset in ("monolithic_dp", "monolithic_kv_swap", "prism_tetriserve_coloc"):
        pipe_c, cache_cls_c = _build_bagel_stub(torch, num_layers=2, hidden=8)
        pipe_c.bagel.vit_model = torch.nn.Linear(8, 8, bias=False)
        pipe_c.bagel.connector = torch.nn.Linear(8, 8, bias=False)
        pipe_c.bagel.language_model.model.embed_tokens = torch.nn.Embedding(32, 8)
        pol_c = EnginePolicyConfig.from_preset(coloc_preset, num_gpus=1, use_tripool_vmm=False)
        ad_c = BagelCPTGAdapter(
            rank=0,
            policy=pol_c,
            bench_root=tmp_path,
            pipeline=pipe_c,
            naive_cache_cls=cache_cls_c,
            device=torch.device("cpu"),
        )
        try:
            assert pipe_c.bagel.vit_model.weight.numel() == 64
            assert pipe_c.bagel.connector.weight.numel() == 64
            assert pipe_c.bagel.language_model.lm_head.weight.numel() == 256
            if coloc_preset == "monolithic_dp":
                evict_calls: list[int] = []
                ad_c.evict_idle_kv_to_host = lambda *a, **kw: (evict_calls.append(1) or 0)  # type: ignore[method-assign]
                pipe_c.bagel.generate_image = lambda **kw: (_ for _ in ()).throw(MemoryError("injected dit oom"))
                ad_c.prepare_turn("mono_s0", {"prompt": "draw a tree", "prepare_for_dit": True, "height": 512, "width": 512})
                with pytest.raises(MemoryError, match="injected dit oom"):
                    ad_c.generate_dit("mono_s0", {"height": 512, "width": 512, "dit_steps": 2, "prompt": "draw a tree"})
                assert evict_calls == []
        finally:
            ad_c.close()


def test_bagel_reported_kv_free_bytes_excludes_unpinned_experts_for_dit_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`reported_kv_free_bytes()` must exclude unpinned Arena-0 Gen experts on tight-MoT VMM adapters
    so `MemorySlackGpuLock` and `DualPathMorphRouter` observe true DiT HBM headroom rather than +14 GiB
    of unpinned expert weights."""
    torch = pytest.importorskip("torch")
    from morphserve.engine.worker_runtime import WorkerRuntime

    MIB = 1024 * 1024
    GIB = 1024 * MIB

    pipe, cache_cls = _build_bagel_stub(torch, num_layers=2, hidden=8)
    pol = EnginePolicyConfig.from_preset("morphserve", num_gpus=1, use_tripool_vmm=False)
    ad = BagelCPTGAdapter(
        rank=0,
        policy=pol,
        bench_root=tmp_path,
        pipeline=pipe,
        naive_cache_cls=cache_cls,
        device=torch.device("cpu"),
    )

    class _MockVmm:
        def __init__(self, kv_pages: int = 1280) -> None:
            self.kv_pages = kv_pages

        def kv_free_bytes(self, *, for_dit: bool = False) -> int:
            return (4 * GIB) if for_dit else (18 * GIB)

        def stats_dict(self) -> dict[str, int]:
            return {
                "min_granularity_bytes": 2 * MIB,
                "super_handle_bytes": 64 * MIB,
                "pool_total_bytes": 17920 * MIB,
                "kv_mapped_pages_current": self.kv_pages,
                "transient_mapped_handles_current": 0,
                "kv_free_bytes": 18 * GIB,
                "kv_dit_headroom_bytes": 4 * GIB,
            }

    class _MockPager:
        num_layers = 28
        layer_stride_bytes = 512 * MIB
        total_mirror_bytes = 28 * 512 * MIB  # 14336 MiB

    try:
        # Without VMM, reported == available.
        assert ad.reported_kv_free_bytes() == ad.available_kv_bytes()

        ad.vmm = _MockVmm(kv_pages=1280)  # 2560 MiB live KV
        ad.pager = _MockPager()  # type: ignore[assignment]

        # Non-CUDA fallback uses `for_dit=True` (4 GiB, not 18 GiB phantom expert space).
        assert ad.available_kv_bytes(for_dit=False) == 18 * GIB
        assert ad.reported_kv_free_bytes() == 4 * GIB

        # CUDA conservation law:
        # (pool_total 17920 - kv 2560 - transient 0 - experts 14336) + free_drv 4096 + unused 512 - 1024 = 4608 MiB.
        ad.device = SimpleNamespace(type="cuda")  # type: ignore[assignment]
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (4096 * MIB, 40960 * MIB))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev: 2048 * MIB)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev: 1536 * MIB)
        assert ad.reported_kv_free_bytes() == 4608 * MIB

        # WorkerRuntime telemetry delegates to `reported_kv_free_bytes()`.
        rt = WorkerRuntime(rank=0, policy=pol, adapter=ad, peer_mesh=None, ack_sink=lambda _m: None)
        assert rt._current_kv_free_bytes() == 4608 * MIB
    finally:
        ad.vmm = None
        ad.pager = None
        ad.device = torch.device("cpu")
        ad.close()


def test_bagel_adapter_live_kv_recompute_drop_replay_and_pack_unpack(tmp_path: Path) -> None:
    """Verify real live `morphserve_kv_recompute`: idle drop frees KV (no host swap), resume replays
    recorded text+image history on the model with positive recompute wall time, and pack/unpack
    preserves replay metadata across Path-A transfers."""
    torch = pytest.importorskip("torch")

    img_path = tmp_path / "recomp_src.png"
    Image.new("RGB", (32, 32), color=(90, 160, 75)).save(img_path)

    pipe, cache_cls = _build_bagel_stub(torch, num_layers=2, hidden=8)
    pol = EnginePolicyConfig.from_preset(
        "morphserve_kv_recompute",
        num_gpus=1,
        use_tripool_vmm=False,
        use_expert_pager=False,
        use_module3_cow_loopback=False,
        preemption_mode="non_preemptive",
    )
    assert pol.kv_eviction_mode == "recompute"
    adapter = BagelCPTGAdapter(
        rank=0,
        policy=pol,
        bench_root=tmp_path,
        pipeline=pipe,
        naive_cache_cls=cache_cls,
        device=torch.device("cpu"),
    )
    try:
        adapter.bind_runtime_resources()
        adapter.prepare_turn(
            "s_idle",
            {"prompt": "describe scene", "image_paths": [str(img_path)], "prepare_for_dit": False},
        )
        ar_out = adapter.decode_ar("s_idle", max_tokens=3)
        assert ar_out["tokens"] >= 1
        adapter.prepare_turn("s_idle", {"prompt": "draw watercolor bridge", "prepare_for_dit": True})
        dit_out = adapter.generate_dit("s_idle", {"height": 512, "width": 512, "dit_steps": 2, "prompt": "draw watercolor bridge"})
        assert dit_out["status"] == "ok"
        adapter.prepare_turn("s_keep", {"prompt": "active request", "prepare_for_dit": False})

        sess_idle = adapter._ctx_store["s_idle"]
        assert len(sess_idle.replay_events) >= 3
        text_calls_before = pipe.bagel.text_calls
        vae_calls_before = pipe.bagel.vae_calls

        # Evict idle context via drop-for-recompute (NOT host swap).
        reclaimed = adapter.evict_idle_kv_to_host(target_free_bytes=1 << 40, exclude_ctx_ids=("s_keep",))
        assert reclaimed > 0
        assert sess_idle.is_dropped_for_recompute is True
        st_drop = adapter.memory_and_vmm_stats()
        assert st_drop["kv_recompute_evictions"] == 1
        assert st_drop["kv_recompute_restores"] == 0
        assert st_drop["kv_host_swap_outs"] == 0

        # Next turn on `s_idle` must transparently replay recorded history and rebuild KV cache!
        kv_after = adapter.prepare_turn(
            "s_idle",
            {"prompt": "inspect generated bridge", "use_prev_image": True, "prepare_for_dit": False},
        )
        assert kv_after > 0
        assert sess_idle.is_dropped_for_recompute is False
        assert pipe.bagel.text_calls > text_calls_before + 1
        assert pipe.bagel.vae_calls > vae_calls_before
        st_rest = adapter.memory_and_vmm_stats()
        assert st_rest["kv_recompute_restores"] == 1
        assert st_rest["kv_recompute_total_ms"] > 0.0
        assert st_rest["kv_host_swap_ins"] == 0

        # Path-A pack/unpack must preserve replay_events so a transferred session can still drop & recompute.
        packed = adapter.pack_state("s_idle")
        assert isinstance(packed.meta.get("replay_events"), list) and len(packed.meta["replay_events"]) >= 3
        adapter.unpack_state("s_moved", packed.meta, packed.payload)
        moved = adapter._ctx_store["s_moved"]
        assert len(moved.replay_events) == len(packed.meta["replay_events"])
        reclaimed2 = adapter.evict_idle_kv_to_host(target_free_bytes=1 << 40, exclude_ctx_ids=("s_keep", "s_idle"))
        assert reclaimed2 > 0
        assert moved.is_dropped_for_recompute is True
        rebuilt_packed = adapter.pack_state("s_moved")
        assert rebuilt_packed.logical_bytes > 0
        assert moved.is_dropped_for_recompute is False
        assert adapter.memory_and_vmm_stats()["kv_recompute_restores"] == 2
    finally:
        adapter.close()


def test_internvlu_dit_slo_budget_preemption_guard(tmp_path: Path) -> None:
    """SLO-intact DiT skips mid-DiT preemption when slack < wave cost and ignores expired AR waves."""
    torch = pytest.importorskip("torch")
    from PIL import Image

    class _StepSched:
        def __init__(self) -> None:
            self.steps = 0

        def step(self, *args: Any, **kwargs: Any) -> tuple[str]:
            self.steps += 1
            return ("ok",)

    class _ImgPipe:
        def __init__(self) -> None:
            self.scheduler = _StepSched()

        def __call__(self, *, num_inference_steps: int = 3, **_kwargs: Any) -> Any:
            for _ in range(int(num_inference_steps)):
                self.scheduler.step()
            return SimpleNamespace(images=[Image.new("RGB", (32, 32), color=(10, 20, 30))])

    pipe = SimpleNamespace(
        processor=SimpleNamespace(image_gen_processor=SimpleNamespace(merge_size=1, patch_size=1)),
        image_pipeline=_ImgPipe(),
        generation_decoder=None,
        vlm=None,
        vae=None,
    )
    pol = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=1,
        model_family="internvl_u",
        use_tripool_vmm=False,
        use_expert_pager=False,
        preemption_mode="layer_chunk",
        enable_dit_slo_preempt_guard=True,
    )
    ad = InternVLUCPTGAdapter(rank=0, policy=pol, bench_root=tmp_path, pipeline=pipe, device=torch.device("cpu"))
    try:
        ad._ctx_store["dit_s"] = {"prompt": "cat", "diff_inp": {}, "gh": 512, "gw": 512, "bridge_bytes": 64}
        served_ids: list[str] = []

        def _fake_batch(batch_cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
            for c in batch_cmds:
                served_ids.append(str(c["cmd_id"]))
            return [{"text": "ok", "tokens": 2, "ttft_ms": 10.0, "tpots_ms": [5.0], "kv_bytes": 64} for _ in batch_cmds]

        ad.decode_ar_batch = _fake_batch  # type: ignore[method-assign]

        # 1. Low-slack SLO-intact 512px DiT (`slack=1200 < 2400`) MUST NOT preempt!
        now_s = time.perf_counter()
        polled_low = [[{"cmd_id": "ar_fresh", "ctx_id": "c1", "prompt": "p", "image_paths": [], "_slo_intact": True, "_slo_budget_ms": 250.0, "_worker_recv_s": now_s}]]
        acks_low: list[dict[str, Any]] = []
        r1 = ad.generate_dit(
            "dit_s",
            {"height": 512, "width": 512, "dit_steps": 3, "seed": 1, "dit_slo_intact": True, "dit_slo_slack_ms": 1200.0},
            poll_preempt_cmds=lambda: polled_low.pop(0) if polled_low else [],
            emit_preempt_ack=acks_low.append,
        )
        assert r1["status"] == "ok" and r1["yield_count"] == 0 and acks_low == [] and len(polled_low) == 1

        # 2. High-slack SLO-intact DiT (`slack=5000 >= 2400`) serves ONLY feasible AR, skipping expired AR!
        served_ids.clear()
        polled_mix = [
            [
                {"cmd_id": "ar_exp", "ctx_id": "c2", "prompt": "old", "image_paths": ["a.png"], "_slo_intact": False, "_slo_budget_ms": 100.0, "_worker_recv_s": now_s - 5.0},
                {"cmd_id": "ar_ok", "ctx_id": "c3", "prompt": "fresh", "image_paths": [], "_slo_intact": True, "_slo_budget_ms": 250.0, "_worker_recv_s": now_s},
            ]
        ]
        acks_mix: list[dict[str, Any]] = []
        r2 = ad.generate_dit(
            "dit_s",
            {"height": 512, "width": 512, "dit_steps": 3, "seed": 2, "dit_slo_intact": True, "dit_slo_slack_ms": 5000.0},
            poll_preempt_cmds=lambda: polled_mix.pop(0) if polled_mix else [],
            emit_preempt_ack=acks_mix.append,
        )
        assert r2["status"] == "ok" and r2["yield_count"] == 1
        assert [a["cmd_id"] for a in acks_mix] == ["ar_ok"]

        # 3. Slightly-aged AR from an SLO-intact session IS rescued when DiT slack is generous (`5000 >= 4000`),
        #    but skipped when DiT slack is tight (`2500 < 4000`) to protect the DiT SLO margin.
        polled_aged_hi = [
            [{"cmd_id": "ar_intact_aged", "ctx_id": "c4", "prompt": "p", "image_paths": [], "_slo_intact": True, "_slo_budget_ms": 250.0, "_worker_recv_s": now_s - 0.5}]
        ]
        acks_aged_hi: list[dict[str, Any]] = []
        r3 = ad.generate_dit(
            "dit_s",
            {"height": 512, "width": 512, "dit_steps": 3, "seed": 3, "dit_slo_intact": True, "dit_slo_slack_ms": 5000.0},
            poll_preempt_cmds=lambda: polled_aged_hi.pop(0) if polled_aged_hi else [],
            emit_preempt_ack=acks_aged_hi.append,
        )
        assert r3["status"] == "ok" and r3["yield_count"] == 1
        assert [a["cmd_id"] for a in acks_aged_hi] == ["ar_intact_aged"]

        polled_aged_lo = [
            [{"cmd_id": "ar_intact_aged_lo", "ctx_id": "c5", "prompt": "p", "image_paths": [], "_slo_intact": True, "_slo_budget_ms": 250.0, "_worker_recv_s": now_s - 0.5}]
        ]
        acks_aged_lo: list[dict[str, Any]] = []
        r4 = ad.generate_dit(
            "dit_s",
            {"height": 512, "width": 512, "dit_steps": 3, "seed": 4, "dit_slo_intact": True, "dit_slo_slack_ms": 2500.0},
            poll_preempt_cmds=lambda: polled_aged_lo.pop(0) if polled_aged_lo else [],
            emit_preempt_ack=acks_aged_lo.append,
        )
        assert r4["status"] == "ok" and r4["yield_count"] == 0 and acks_aged_lo == []
    finally:
        ad.close()


def test_bagel_stream_transfer_preserves_recompute_cfg_split_and_guards_vmm_swapped(tmp_path: Path) -> None:
    """Verify W5.1 stream metadata preserves `_last_dit_cfg_split_idx` / `_last_dit_prompt`,
    `prepare_stream_send` rejects VMM-swapped sessions onto main thread, and `prism_tetriserve_coloc`
    BAGEL quota budget allocates symmetric 1024 MiB fine KV pool."""
    import threading
    import torch
    from morphserve.engine.config import EnginePolicyConfig, WorkerBudgetPlanner
    from morphserve.models.bagel_adapter import (
        BagelCPTGAdapter,
        BagelSessionContext,
        _FallbackNaiveCache,
        pack_bagel_multi_context,
        unpack_bagel_multi_context,
    )
    from morphserve.models.base import NeedsMainThreadRecomputeError

    # 1. Stream pack/unpack preserves recompute CFG split metadata across GPUs.
    pkv = _FallbackNaiveCache(num_layers=2)
    pkv.key_cache[0] = torch.ones((4, 2, 4), dtype=torch.bfloat16)
    pkv.value_cache[0] = torch.ones((4, 2, 4), dtype=torch.bfloat16)
    pkv.key_cache[1] = torch.ones((4, 2, 4), dtype=torch.bfloat16)
    pkv.value_cache[1] = torch.ones((4, 2, 4), dtype=torch.bfloat16)
    sess = BagelSessionContext(
        {"kv_lens": [4], "ropes": [2], "past_key_values": pkv},
        replay_events=[{"kind": "text", "text": "hello"}, {"kind": "text", "text": "paint a sunset"}],
        last_dit_cfg_split_idx=1,
        last_dit_prompt="paint a sunset",
    )
    packed = pack_bagel_multi_context(sess, include_cfg_text_dup=False, device="cpu")
    assert packed.meta.get("last_dit_cfg_split_idx") == 1
    assert packed.meta.get("last_dit_prompt") == "paint a sunset"
    restored = unpack_bagel_multi_context(
        packed.meta,
        packed.payload,
        main_cache_factory=_FallbackNaiveCache,
        aux_cache_factory=_FallbackNaiveCache,
        use_cow_rebind=True,
    )
    assert restored._last_dit_cfg_split_idx == 1
    assert restored._last_dit_prompt == "paint a sunset"
    assert len(restored.replay_events) == 2

    # 2. `prepare_stream_send` rejects VMM-swapped contexts (`session.is_swapped == True`)
    #    even when `_swapped_host_bundle is None` so xfer thread never mutates KV store or runs eviction.
    class _FakeSwappedCache(_FallbackNaiveCache):
        @property
        def is_swapped(self) -> bool:
            return True

    pol = EnginePolicyConfig.from_preset("morphserve_kv_recompute", num_gpus=2, use_tripool_vmm=False)
    ad = BagelCPTGAdapter.__new__(BagelCPTGAdapter)
    ad.policy = pol
    ad.device = torch.device("cpu")
    ad._ctx_lock = threading.RLock()
    ad._ctx_store = {
        "c_vmm_swapped": BagelSessionContext({"kv_lens": [4], "ropes": [2], "past_key_values": _FakeSwappedCache(2)})
    }
    ad._active_ctx_pins = {}
    raised = False
    try:
        ad.prepare_stream_send("c_vmm_swapped", include_cfg_dup=False)
    except NeedsMainThreadRecomputeError:
        raised = True
    assert raised, "prepare_stream_send MUST raise NeedsMainThreadRecomputeError for VMM-swapped contexts"

    # 3. `prism_tetriserve_coloc` BAGEL quota budget allocates 1024 MiB fine KV + honest CUDA/NCCL reserve at >=32 GiB.
    ov_p, bud_p = WorkerBudgetPlanner.compute_bagel_quota_overrides(
        "prism_tetriserve_coloc", num_gpus=8, constrained_gib=34.0
    )
    assert ov_p["fine_kv_pool_mib"] == 1024
    assert ov_p["allow_vmm_overflow"] is False
    assert bud_p["cuda_nccl_reserve_mib"] == 1408.0
    assert bud_p["runtime_total_nvml_budget_mib"] == 34816.0
    assert (
        abs(
            (bud_p["vmm_physical_pool_mib"] + bud_p["runtime_pytorch_budget_mib"] + bud_p["cuda_nccl_reserve_mib"])
            - 34816.0
        )
        < 1e-3
    )


def test_tripool_transient_scope_keeps_quota_relaxed_until_mempool_freed() -> None:
    """Verify `TriPoolVMM.run_in_transient_scope` keeps `memory_fraction` relaxed (1.0) across
    `clone_fn(pooled_out)` and drops `pooled_out` + `pool` (`gc.collect()`) strictly BEFORE restoring
    `pt_quota_fraction`, preventing PyTorch from double-counting 2.78 GiB of private `MemPool` against
    the default PyTorch quota and throwing a spurious 2 MiB OOM while HBM is free."""
    from contextlib import contextmanager
    import morphserve.vmm.tripool as tripool_mod

    MIB_B = 1024 * 1024
    TOTAL_DEV_B = 40442 * MIB_B
    PT_CAP_FRAC = 19392.0 / 40442.0  # ~18.94 GiB cap matching live 34G failure
    MEMPOOL_LIVE_B = 2847 * MIB_B  # 2.78 GiB private MemPool live inside TriPool-VMM
    DEFAULT_BASE_B = 18500 * MIB_B  # 18.07 GiB native PyTorch base (< 18.94 GiB cap, but +2.78 GiB > cap!)

    state = {
        "events": [],
        "frac": PT_CAP_FRAC,
        "default_b": DEFAULT_BASE_B,
        "pool_live_b": 0,
    }

    class _StrictMemPool:
        def __del__(self) -> None:
            state["pool_live_b"] = 0
            state["events"].append(("pool_del", 0))

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

        @staticmethod
        def set_per_process_memory_fraction(frac: float, dev: int) -> None:
            state["frac"] = float(frac)
            state["events"].append(("set_frac", float(frac), int(state["pool_live_b"])))

        @staticmethod
        def MemPool(_alloc: Any) -> object:
            return _StrictMemPool()

        @staticmethod
        @contextmanager
        def use_mem_pool(_pool: Any):
            state["events"].append(("enter_pool", True))
            try:
                yield
            finally:
                state["events"].append(("exit_pool", True))

        @staticmethod
        def empty_cache() -> None:
            state["events"].append(("empty_cache", True))

        @staticmethod
        def reset_peak_memory_stats(_dev: int) -> None:
            state["events"].append(("reset_peak", True))

    class _FakeTorch:
        cuda = _FakeCuda

    class _FakeLib:
        @staticmethod
        def ms_vmm_scope_begin(_h: Any) -> int:
            return 0

        @staticmethod
        def ms_vmm_scope_end(_h: Any, _s: Any) -> int:
            return 0

    class _FakePluggable:
        @staticmethod
        def allocator() -> object:
            return object()

    vmm = tripool_mod.TriPoolVMM.__new__(tripool_mod.TriPoolVMM)
    vmm.lib = _FakeLib()
    vmm._handle = 1
    vmm.device = 0
    vmm._pluggable = _FakePluggable()
    vmm._pt_quota_fraction = PT_CAP_FRAC
    vmm._pre_scope_hwm_cb = None
    vmm._scope_depth = 0
    vmm._raw_transient_frames = []
    vmm._current_stream_ptr = lambda: 0  # type: ignore[method-assign]
    vmm.maybe_evict_thinking_kv_on_high_watermark = lambda **kw: 0  # type: ignore[method-assign]
    vmm._release_raw_transient_frame = lambda popped, sp: None  # type: ignore[method-assign]
    vmm._torch_cuda_ready = lambda: False  # type: ignore[method-assign]

    def _fn_with_278g_mempool() -> str:
        state["pool_live_b"] = MEMPOOL_LIVE_B
        state["events"].append(("fn", True))
        return "pooled_278g"

    def _cloner_2mib_alloc(x: str) -> str:
        # Simulate PyTorch's allocator checking `(default_b + pool_live_b + 2 MiB) <= frac * total_dev`!
        allowed_b = int(state["frac"] * TOTAL_DEV_B)
        req_total = state["default_b"] + state["pool_live_b"] + 2 * MIB_B
        if req_total > allowed_b:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 MiB with 2.78 GiB in private MemPool")
        state["events"].append(("clone", float(state["frac"]), int(state["pool_live_b"])))
        return f"cloned:{x}"

    orig_torch = tripool_mod._TORCH
    tripool_mod._TORCH = _FakeTorch
    try:
        out = vmm.run_in_transient_scope(_fn_with_278g_mempool, clone_fn=_cloner_2mib_alloc)
        assert out == "cloned:pooled_278g"
    finally:
        tripool_mod._TORCH = orig_torch

    # 1. `cloner()` ran with `frac == 1.0` while `2.78 GiB` private MemPool was live (no fake OOM!).
    assert ("clone", 1.0, MEMPOOL_LIVE_B) in state["events"]
    # 2. `pool` was deleted (`pool_live_b == 0`) strictly BEFORE `set_per_process_memory_fraction(PT_CAP_FRAC)`.
    idx_exit = state["events"].index(("exit_pool", True))
    idx_clone = state["events"].index(("clone", 1.0, MEMPOOL_LIVE_B))
    idx_pool_del = state["events"].index(("pool_del", 0))
    idx_restore = state["events"].index(("set_frac", PT_CAP_FRAC, 0))
    assert idx_exit < idx_clone < idx_pool_del < idx_restore, f"bad ordering: {state['events']}"
    assert state["frac"] == pytest.approx(PT_CAP_FRAC)

    # 3. Exception inside `cloner()` still deletes `pool` BEFORE restoring `pt_quota_fraction`.
    state["events"].clear()
    state["pool_live_b"] = 0
    tripool_mod._TORCH = _FakeTorch
    try:
        with pytest.raises(ValueError, match="cloner boom"):
            vmm.run_in_transient_scope(
                _fn_with_278g_mempool,
                clone_fn=lambda _x: (_ for _ in ()).throw(ValueError("cloner boom")),
            )
    finally:
        tripool_mod._TORCH = orig_torch
    assert ("pool_del", 0) in state["events"]
    assert ("set_frac", PT_CAP_FRAC, 0) in state["events"]
    assert state["events"].index(("pool_del", 0)) < state["events"].index(("set_frac", PT_CAP_FRAC, 0))
    assert state["frac"] == pytest.approx(PT_CAP_FRAC)


def test_bagel_unconstrained_40gb_vmm_sizing_and_quota_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify unconstrained 40 GB BAGEL aligns `super_pool_mib` to exact `moe_gen` mirror footprint
    (12,544 MiB), defaults to `MORPHSERVE_40GB_ARENA2_VAE=1` with `MORPHSERVE_40GB_PT_RESERVE_MIB=4608`
    (yielding ~6.2 GiB fine KV pool with ~1.3 GiB PyTorch margin), preserves A/B env overrides
    (`MORPHSERVE_40GB_ARENA2_VAE=0` -> 6,912/7,168 MiB PT reserve & 5,632/3,072 MiB VAE scope thresholds),
    and enforces NVML-honest 34/35 GiB quotas."""
    torch = pytest.importorskip("torch")
    import morphserve.models.bagel_adapter as bagel_mod
    from morphserve.engine.config import EnginePolicyConfig, WorkerBudgetPlanner
    from morphserve.models.bagel_adapter import BagelCPTGAdapter, MIB

    captured: list[dict[str, Any]] = []

    class _FakeVmm:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(dict(kwargs))
            self.max_pool_bytes = int(kwargs.get("max_pool_bytes", 0))

        def set_scoped_torch_hooks(self, **kwargs: Any) -> None:
            pass

    class _FakePager:
        total_mirror_bytes = 28 * 448 * MIB  # 12,544 MiB (exact BAGEL moe_gen)
        num_layers = 28
        layer_stride_bytes = 448 * MIB

        def bind_vmm(self, vmm: Any, initial_alpha: float = 1.0) -> None:
            pass

        def set_scope_vae_gate(self, fn: Any) -> None:
            pass

    class _FakeInterceptor:
        def enable_shared_prefix_cfg(self, **kwargs: Any) -> None:
            pass

    def _run_plan(
        policy_name: str,
        *,
        with_pager: bool,
        free_mib: int,
        quota_gib: float | None = None,
        num_gpus: int = 8,
    ) -> tuple[dict[str, Any], dict[str, Any], Any]:
        ov: dict[str, Any] = {"preemption_mode": "non_preemptive"}
        if quota_gib is not None:
            q_ov, _ = WorkerBudgetPlanner.compute_bagel_quota_overrides(
                policy_name, num_gpus=num_gpus, constrained_gib=quota_gib
            )
            ov.update(q_ov)
        pol = EnginePolicyConfig.from_preset(policy_name, num_gpus=num_gpus, **ov)
        ad = BagelCPTGAdapter.__new__(BagelCPTGAdapter)
        ad.policy = pol
        ad.rank = 0
        ad.cuda_device_index = 0
        ad.device = torch.device("cuda:0")
        ad.pager = _FakePager() if with_pager else None
        ad.interceptor = _FakeInterceptor()
        ad.vmm = None
        ad._should_scope_vae_fn = None
        ad._max_pytorch_reserved_mib = 0.0
        ad._max_reserved_mib = 0.0
        ad._vmm_initial_pool_mib = 0.0
        ad._ensure_nvml_poller = lambda: None  # type: ignore[method-assign]
        ad._update_hwm = lambda: None  # type: ignore[method-assign]
        ad.resident_alpha = lambda: 1.0  # type: ignore[method-assign]
        ad._vmm_physical_pool_mib = lambda: float(ad._vmm_initial_pool_mib)  # type: ignore[method-assign]
        ad.reported_kv_free_bytes = lambda: 0  # type: ignore[method-assign]

        captured.clear()
        orig_vmm = bagel_mod.TriPoolVMM
        orig_avail = torch.cuda.is_available
        orig_mem_info = torch.cuda.mem_get_info
        orig_alloc = torch.cuda.memory_allocated
        orig_res = torch.cuda.memory_reserved
        orig_empty = torch.cuda.empty_cache
        orig_set_frac = torch.cuda.set_per_process_memory_fraction
        try:
            bagel_mod.TriPoolVMM = _FakeVmm  # type: ignore[assignment]
            torch.cuda.is_available = lambda: True  # type: ignore[assignment]
            torch.cuda.mem_get_info = lambda dev=None: (free_mib * MIB, 40442 * MIB)  # type: ignore[assignment]
            torch.cuda.memory_allocated = lambda dev=None: 15400 * MIB  # type: ignore[assignment]
            torch.cuda.memory_reserved = lambda dev=None: 15400 * MIB  # type: ignore[assignment]
            torch.cuda.empty_cache = lambda: None  # type: ignore[assignment]
            torch.cuda.set_per_process_memory_fraction = lambda f, d=None: None  # type: ignore[assignment]
            ad.bind_runtime_resources()
            return dict(ad._memory_plan), (dict(captured[-1]) if captured else {}), ad
        finally:
            bagel_mod.TriPoolVMM = orig_vmm  # type: ignore[assignment]
            torch.cuda.is_available = orig_avail  # type: ignore[assignment]
            torch.cuda.mem_get_info = orig_mem_info  # type: ignore[assignment]
            torch.cuda.memory_allocated = orig_alloc  # type: ignore[assignment]
            torch.cuda.memory_reserved = orig_res  # type: ignore[assignment]
            torch.cuda.empty_cache = orig_empty  # type: ignore[assignment]
            torch.cuda.set_per_process_memory_fraction = orig_set_frac  # type: ignore[assignment]

    # 1. Default unconstrained 40 GB MorphServe (`MORPHSERVE_40GB_ARENA2_VAE=0`, elastic Arena-1 KV overflow):
    #    12,544 MiB super + 4,096 MiB warm fine (4,032 MiB at live free=24,256 MiB) + 7,680 MiB PT/NCCL reserve,
    #    with elastic `max_pool_mib` up to `free - (nccl + 2,816 MiB)` (~8.0 GiB KV) and pre-1024px overflow release.
    monkeypatch.delenv("MORPHSERVE_40GB_ARENA2_VAE", raising=False)
    monkeypatch.delenv("MORPHSERVE_40GB_PT_RESERVE_MIB", raising=False)
    plan_ms, vmm_ms, ad_ms = _run_plan("morphserve", with_pager=True, free_mib=24320, num_gpus=8)
    assert plan_ms["quota_constrained"] is False
    assert plan_ms["super_pool_mib"] == 12544
    assert plan_ms["fine_kv_pool_mib"] == 4096
    assert plan_ms["vmm_physical_pool_mib"] == 16640
    assert plan_ms["pt_reserve_mib"] == 6912
    assert plan_ms["nccl_reserve_mib"] == 768
    assert plan_ms["max_pool_mib"] == pytest.approx(24320.0 - 768.0 - 2816.0, abs=1.0)
    assert plan_ms["allow_overflow"] is True
    assert plan_ms["arena2_40gb_scoped_vae"] is False
    assert plan_ms["kv_swap_high_watermark"] == 1.0
    assert plan_ms["kv_swap_low_watermark"] == 0.99
    assert plan_ms["kv_swap_min_idle_s"] == 2.0
    assert plan_ms["prefer_kv_swap_over_expert_evict"] is True
    assert vmm_ms["prefer_kv_swap_over_expert_evict"] is True
    assert callable(ad_ms._should_scope_vae_fn)

    plan_ms_live8, _, _ = _run_plan("morphserve", with_pager=True, free_mib=24256, num_gpus=8)
    assert plan_ms_live8["fine_kv_pool_mib"] == 4032
    assert plan_ms_live8["vmm_physical_pool_mib"] == 16576
    assert plan_ms_live8["pt_reserve_mib"] == 6912
    assert plan_ms_live8["nccl_reserve_mib"] == 768
    assert plan_ms_live8["arena2_40gb_scoped_vae"] is False
    assert plan_ms_live8["max_pool_mib"] == pytest.approx(24256.0 - 768.0 - 2816.0, abs=1.0)

    plan_ms1, _, ad_ms1 = _run_plan("morphserve", with_pager=True, free_mib=24256, num_gpus=1)
    assert plan_ms1["super_pool_mib"] == 12544
    assert plan_ms1["fine_kv_pool_mib"] == 4544
    assert plan_ms1["vmm_physical_pool_mib"] == 17088
    assert plan_ms1["pt_reserve_mib"] == 7168
    assert plan_ms1["nccl_reserve_mib"] == 0
    assert plan_ms1["arena2_40gb_scoped_vae"] is False
    assert plan_ms1["max_pool_mib"] == pytest.approx(24256.0 - 2816.0, abs=1.0)

    # 1a. Verify blank env strings preserve elastic defaults cleanly.
    monkeypatch.setenv("MORPHSERVE_40GB_ARENA2_VAE", "")
    monkeypatch.setenv("MORPHSERVE_40GB_PT_RESERVE_MIB", "  ")
    plan_ms_blank, _, _ = _run_plan("morphserve", with_pager=True, free_mib=24320, num_gpus=8)
    assert plan_ms_blank["arena2_40gb_scoped_vae"] is False
    assert plan_ms_blank["pt_reserve_mib"] == 6912

    # 1b. Explicit A/B opt-in (`MORPHSERVE_40GB_ARENA2_VAE=1`): engages 4,608 MiB (or overridden) PT reserve + Arena-2 VAE.
    monkeypatch.setenv("MORPHSERVE_40GB_ARENA2_VAE", "1")
    monkeypatch.delenv("MORPHSERVE_40GB_PT_RESERVE_MIB", raising=False)
    plan_ms_a2, _, ad_ms_a2 = _run_plan("morphserve", with_pager=True, free_mib=24320, num_gpus=8)
    assert plan_ms_a2["arena2_40gb_scoped_vae"] is True
    assert plan_ms_a2["pt_reserve_mib"] == 4608
    assert plan_ms_a2["fine_kv_pool_mib"] == 6400
    assert plan_ms_a2["vmm_physical_pool_mib"] == 18944
    assert plan_ms_a2["max_pool_mib"] == pytest.approx(18944.0, abs=1.0)
    assert ad_ms_a2._should_scope_vae_fn(True) is True
    monkeypatch.setenv("MORPHSERVE_40GB_PT_RESERVE_MIB", "5120")
    plan_ms_ov, _, _ = _run_plan("morphserve", with_pager=True, free_mib=24320, num_gpus=8)
    assert plan_ms_ov["pt_reserve_mib"] == 5120
    assert plan_ms_ov["fine_kv_pool_mib"] == 5888
    assert plan_ms_ov["vmm_physical_pool_mib"] == 18432
    monkeypatch.delenv("MORPHSERVE_40GB_ARENA2_VAE", raising=False)
    monkeypatch.delenv("MORPHSERVE_40GB_PT_RESERVE_MIB", raising=False)

    # 1c. Verify resolution- and batch-aware `_should_scope_vae` threshold invariants under elastic 40 GB mode:
    #     encode=3,072 MiB, 512^2 b=1 decode=3,584 MiB, 1024^2 b=1 decode=5,632 MiB, b>=2 decode=7,680 MiB.
    ad_ms_leg = ad_ms
    assert callable(ad_ms_leg._should_scope_vae_fn)
    orig_mem_info = torch.cuda.mem_get_info
    orig_alloc = torch.cuda.memory_allocated
    orig_res = torch.cuda.memory_reserved
    try:
        torch.cuda.memory_allocated = lambda dev=None: 15750 * MIB  # type: ignore[assignment]
        torch.cuda.memory_reserved = lambda dev=None: 15750 * MIB  # type: ignore[assignment]  # 0 unused_pt
        # 512^2 batch-1 decode boundary: 3,584 MiB -> unscoped; 3,583 MiB -> scoped!
        torch.cuda.mem_get_info = lambda dev=None: (3584 * MIB, 40442 * MIB)  # type: ignore[assignment]
        assert ad_ms_leg._should_scope_vae_fn(True, height=512, width=512, batch_size=1) is False
        assert ad_ms_leg._should_scope_vae_fn(False, height=512, width=512, batch_size=1) is False
        torch.cuda.mem_get_info = lambda dev=None: (3583 * MIB, 40442 * MIB)  # type: ignore[assignment]
        assert ad_ms_leg._should_scope_vae_fn(True, height=512, width=512, batch_size=1) is True
        assert ad_ms_leg._should_scope_vae_fn(False, height=512, width=512, batch_size=1) is False
        # 1024^2 batch-1 decode boundary: 5,632 MiB -> unscoped; 5,631 MiB -> scoped!
        torch.cuda.mem_get_info = lambda dev=None: (5632 * MIB, 40442 * MIB)  # type: ignore[assignment]
        assert ad_ms_leg._should_scope_vae_fn(True, height=1024, width=1024, batch_size=1) is False
        torch.cuda.mem_get_info = lambda dev=None: (5631 * MIB, 40442 * MIB)  # type: ignore[assignment]
        assert ad_ms_leg._should_scope_vae_fn(True, height=1024, width=1024, batch_size=1) is True
        assert ad_ms_leg._should_scope_vae_fn(True, height=512, width=512, batch_size=1) is False
        # Batch >= 2 decode boundary (e.g. +7.0 GiB microbench): 7,680 MiB -> unscoped; 7,679 MiB -> scoped!
        torch.cuda.memory_reserved = lambda dev=None: 19750 * MIB  # type: ignore[assignment]  # 4,000 MiB unused_pt
        torch.cuda.mem_get_info = lambda dev=None: (3680 * MIB, 40442 * MIB)  # type: ignore[assignment]  # 7,680 total
        assert ad_ms_leg._should_scope_vae_fn(True, height=1024, width=1024, batch_size=2) is False
        torch.cuda.mem_get_info = lambda dev=None: (3679 * MIB, 40442 * MIB)  # type: ignore[assignment]  # 7,679 total
        assert ad_ms_leg._should_scope_vae_fn(True, height=1024, width=1024, batch_size=2) is True
        assert ad_ms_leg._should_scope_vae_fn(True, height=1024, width=1024, batch_size=1) is False
        # Encode boundary: 3,072 MiB -> unscoped; 3,071 MiB -> scoped!
        torch.cuda.memory_reserved = lambda dev=None: 15750 * MIB  # type: ignore[assignment]  # 0 unused_pt
        torch.cuda.mem_get_info = lambda dev=None: (3072 * MIB, 40442 * MIB)  # type: ignore[assignment]
        assert ad_ms_leg._should_scope_vae_fn(False) is False
        torch.cuda.mem_get_info = lambda dev=None: (3071 * MIB, 40442 * MIB)  # type: ignore[assignment]
        assert ad_ms_leg._should_scope_vae_fn(False) is True
        assert ad_ms1._should_scope_vae_fn(True) is True
    finally:
        torch.cuda.mem_get_info = orig_mem_info  # type: ignore[assignment]
        torch.cuda.memory_allocated = orig_alloc  # type: ignore[assignment]
        torch.cuda.memory_reserved = orig_res  # type: ignore[assignment]
    monkeypatch.delenv("MORPHSERVE_40GB_ARENA2_VAE", raising=False)

    # 2. Unconstrained 40 GB Prism+TetriServe (`kv_vmm_only`): dynamic 1024 MiB fine floor (reduced ioctl churn, full 1024px VAE headroom).
    plan_prism, vmm_prism, _ = _run_plan("prism_tetriserve_coloc", with_pager=False, free_mib=11800)
    assert plan_prism["quota_constrained"] is False
    assert plan_prism["super_pool_mib"] == 0
    assert plan_prism["fine_kv_pool_mib"] == 1024
    assert plan_prism["vmm_physical_pool_mib"] == 1024
    assert plan_prism["pt_reserve_mib"] == 6656
    assert plan_prism["allow_overflow"] is True
    assert plan_prism["prefer_kv_swap_over_expert_evict"] is False
    assert vmm_prism["prefer_kv_swap_over_expert_evict"] is False

    # 2b. Explicit 35.0 GiB BAGEL Prism+TetriServe quota: 2048 MiB fine KV (fits single 4-turn CFG session) + <=35840 MiB NVML.
    plan_prism35, _, _ = _run_plan("prism_tetriserve_coloc", with_pager=False, free_mib=11800, quota_gib=35.0, num_gpus=8)
    assert plan_prism35["quota_constrained"] is True
    assert plan_prism35["super_pool_mib"] == 0
    assert plan_prism35["fine_kv_pool_mib"] == 2048
    assert plan_prism35["vmm_physical_pool_mib"] == 2048
    assert plan_prism35["cuda_nccl_reserve_mib"] == 1408.0
    assert plan_prism35["pytorch_cap_mib"] == pytest.approx(32384.0, abs=0.1)
    assert plan_prism35["allow_overflow"] is False

    # 3. Explicit 35.0 GiB (primary full 4-turn target) & 34.0 GiB BAGEL MorphServe quotas:
    plan_q35, vmm_q35, ad_q35 = _run_plan("morphserve", with_pager=True, free_mib=24320, quota_gib=35.0, num_gpus=8)
    assert plan_q35["quota_constrained"] is True
    assert plan_q35["allow_overflow"] is False
    assert plan_q35["super_pool_mib"] == 12544
    assert plan_q35["fine_kv_pool_mib"] == 1920
    assert plan_q35["vmm_physical_pool_mib"] == 14464
    assert plan_q35["cuda_nccl_reserve_mib"] == 1408.0
    assert plan_q35["pytorch_cap_mib"] == pytest.approx(19968.0, abs=0.1)
    assert plan_q35["prefer_kv_swap_over_expert_evict"] is False
    assert vmm_q35["prefer_kv_swap_over_expert_evict"] is False
    # Resolution- & PyTorch-headroom-aware quota VAE gating (Fix A2):
    #   - 512px avoids Arena-2 thrashing when PyTorch headroom >= 3584 MiB (decode) / 2048 MiB (encode)
    #   - 1024px batch-1 avoids Arena-2 thrashing when PyTorch headroom >= 4096 MiB (decode) / 2560 MiB (encode),
    #     and immediately enters Arena-2 when headroom dips < 4096 MiB, batch >= 2, or `_force_scoped_vae_once` is set!
    orig_alloc_q = torch.cuda.memory_allocated
    orig_res_q = torch.cuda.memory_reserved
    orig_empty_q = torch.cuda.empty_cache
    try:
        torch.cuda.empty_cache = lambda: None  # type: ignore[assignment]
        torch.cuda.memory_allocated = lambda dev=None: 15400 * MIB  # type: ignore[assignment]  # 4568 MiB free
        torch.cuda.memory_reserved = lambda dev=None: 15400 * MIB  # type: ignore[assignment]
        ad_q35._active_vae_resolution = 512
        assert ad_q35._should_scope_vae_fn(True) is False
        assert ad_q35._should_scope_vae_fn(False) is False
        ad_q35._active_vae_resolution = 1024
        assert ad_q35._should_scope_vae_fn(True) is False
        assert ad_q35._should_scope_vae_fn(False) is False
        # Batch >= 2 or OOM-retry latch MUST unconditionally enter Arena-2 even with 4568 MiB free.
        assert ad_q35._should_scope_vae_fn(True, height=1024, width=1024, batch_size=2) is True
        ad_q35._force_scoped_vae_once = True
        assert ad_q35._should_scope_vae_fn(True) is True
        ad_q35._force_scoped_vae_once = False
        # Headroom dips to 3768 MiB (< 4096 MiB 1024px decode threshold, >= 2560 MiB encode threshold):
        torch.cuda.memory_allocated = lambda dev=None: 16200 * MIB  # type: ignore[assignment]  # 3768 MiB free
        torch.cuda.memory_reserved = lambda dev=None: 16200 * MIB  # type: ignore[assignment]
        assert ad_q35._should_scope_vae_fn(True) is True
        assert ad_q35._should_scope_vae_fn(False) is False
        ad_q35._active_vae_resolution = 512
        torch.cuda.memory_allocated = lambda dev=None: 17000 * MIB  # type: ignore[assignment]  # 2968 MiB free
        torch.cuda.memory_reserved = lambda dev=None: 17000 * MIB  # type: ignore[assignment]
        assert ad_q35._should_scope_vae_fn(True) is True
        assert ad_q35._should_scope_vae_fn(False) is False
        torch.cuda.memory_allocated = lambda dev=None: 18500 * MIB  # type: ignore[assignment]  # 1468 MiB free
        torch.cuda.memory_reserved = lambda dev=None: 18500 * MIB  # type: ignore[assignment]
        assert ad_q35._should_scope_vae_fn(True) is True
        assert ad_q35._should_scope_vae_fn(False) is True
        # Fragmented reserved > allocated where empty_cache cannot reclaim reserved blocks -> MUST still scope!
        torch.cuda.memory_allocated = lambda dev=None: 15400 * MIB  # type: ignore[assignment]  # 4568 MiB alloc headroom
        torch.cuda.memory_reserved = lambda dev=None: 17500 * MIB  # type: ignore[assignment]  # only 2468 MiB reserved headroom
        assert ad_q35._should_scope_vae_fn(True) is True
    finally:
        torch.cuda.memory_allocated = orig_alloc_q  # type: ignore[assignment]
        torch.cuda.memory_reserved = orig_res_q  # type: ignore[assignment]
        torch.cuda.empty_cache = orig_empty_q  # type: ignore[assignment]

    plan_q35_1g, _, _ = _run_plan("morphserve", with_pager=True, free_mib=24256, quota_gib=35.0, num_gpus=1)
    assert plan_q35_1g["quota_constrained"] is True
    assert plan_q35_1g["super_pool_mib"] == 12544
    assert plan_q35_1g["fine_kv_pool_mib"] == 1920
    assert plan_q35_1g["vmm_physical_pool_mib"] == 14464
    assert plan_q35_1g["cuda_nccl_reserve_mib"] == 1216.0
    assert plan_q35_1g["pytorch_cap_mib"] == pytest.approx(20160.0, abs=0.1)

    plan_q34, vmm_q34, ad_q34 = _run_plan("morphserve", with_pager=True, free_mib=24320, quota_gib=34.0, num_gpus=8)
    assert plan_q34["quota_constrained"] is True
    assert plan_q34["allow_overflow"] is False
    assert plan_q34["super_pool_mib"] == 12544
    assert plan_q34["fine_kv_pool_mib"] == 1408
    assert plan_q34["vmm_physical_pool_mib"] == 13952
    assert plan_q34["cuda_nccl_reserve_mib"] == 1408.0
    assert plan_q34["pytorch_cap_mib"] == pytest.approx(19456.0, abs=0.1)
    assert plan_q34["prefer_kv_swap_over_expert_evict"] is False
    assert vmm_q34["prefer_kv_swap_over_expert_evict"] is False
    ad_q34._active_vae_resolution = 1024
    orig_alloc_34 = torch.cuda.memory_allocated
    orig_res_34 = torch.cuda.memory_reserved
    orig_empty_34 = torch.cuda.empty_cache
    try:
        torch.cuda.empty_cache = lambda: None  # type: ignore[assignment]
        torch.cuda.memory_allocated = lambda dev=None: 15400 * MIB  # type: ignore[assignment]  # 4056 MiB free (< 4096 MiB 1024px decode!)
        torch.cuda.memory_reserved = lambda dev=None: 15400 * MIB  # type: ignore[assignment]
        assert ad_q34._should_scope_vae_fn(True) is True
        assert ad_q34._should_scope_vae_fn(False) is False
    finally:
        torch.cuda.memory_allocated = orig_alloc_34  # type: ignore[assignment]
        torch.cuda.memory_reserved = orig_res_34  # type: ignore[assignment]
        torch.cuda.empty_cache = orig_empty_34  # type: ignore[assignment]

    plan_q34_1g, _, _ = _run_plan("morphserve", with_pager=True, free_mib=24256, quota_gib=34.0, num_gpus=1)
    assert plan_q34_1g["quota_constrained"] is True
    assert plan_q34_1g["super_pool_mib"] == 12544
    assert plan_q34_1g["fine_kv_pool_mib"] == 1408
    assert plan_q34_1g["vmm_physical_pool_mib"] == 13952
    assert plan_q34_1g["cuda_nccl_reserve_mib"] == 1216.0
    assert plan_q34_1g["pytorch_cap_mib"] == pytest.approx(19648.0, abs=0.1)

    # 3b. Explicit 33 GiB BAGEL MorphServe quota (1-GPU): 12,544 super + 1,024 fine + 1,216 reserve -> 19,008 PT cap.
    plan_q33_1g, _, _ = _run_plan("morphserve", with_pager=True, free_mib=24256, quota_gib=33.0, num_gpus=1)
    assert plan_q33_1g["quota_constrained"] is True
    assert plan_q33_1g["super_pool_mib"] == 12544
    assert plan_q33_1g["fine_kv_pool_mib"] == 1024
    assert plan_q33_1g["vmm_physical_pool_mib"] == 13568
    assert plan_q33_1g["cuda_nccl_reserve_mib"] == 1216.0
    assert plan_q33_1g["pytorch_cap_mib"] == pytest.approx(19008.0, abs=0.1)

    # 4. Explicit 35.0 GiB & 34.0 GiB non-VMM baseline (`monolithic_dp`): calibrated 1,344 MiB CUDA/NCCL reserve.
    plan_mono35, vmm_mono35, _ = _run_plan("monolithic_dp", with_pager=False, free_mib=11800, quota_gib=35.0)
    assert plan_mono35["quota_constrained"] is True
    assert plan_mono35["vmm_physical_pool_mib"] == 0
    assert plan_mono35["cuda_nccl_reserve_mib"] == 1344.0
    assert plan_mono35["pytorch_cap_mib"] == pytest.approx(35840.0 - 1344.0, abs=0.1)
    assert vmm_mono35 == {}

    plan_mono34, vmm_mono34, _ = _run_plan("monolithic_dp", with_pager=False, free_mib=11800, quota_gib=34.0)
    assert plan_mono34["quota_constrained"] is True
    assert plan_mono34["vmm_physical_pool_mib"] == 0
    assert plan_mono34["cuda_nccl_reserve_mib"] == 1344.0
    assert plan_mono34["pytorch_cap_mib"] == pytest.approx(34816.0 - 1344.0, abs=0.1)
    assert vmm_mono34 == {}


def test_tripool_transient_scope_preserves_cloner_default_pool_peak() -> None:
    """Verify P0-2(d): `TriPoolVMM.run_in_transient_scope` clears ONLY Arena-2 MemPool double-count
    strictly BEFORE `cloner(pooled_out)` and NEVER erases real default-pool peaks incurred during `cloner`."""
    from contextlib import contextmanager
    import morphserve.vmm.tripool as tripool_mod

    state = {
        "cur_default_mib": 100.0,
        "peak_default_mib": 100.0,
        "recorded_hwm_mib": 0.0,
        "resets": 0,
        "events": [],
    }

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def set_per_process_memory_fraction(frac: float, dev: int) -> None:
            state["events"].append(("set_frac", float(frac)))

        @staticmethod
        def MemPool(_alloc: Any) -> object:
            return object()

        @staticmethod
        @contextmanager
        def use_mem_pool(_pool: Any):
            state["events"].append(("enter_pool", True))
            try:
                yield
            finally:
                state["events"].append(("exit_pool", True))

        @staticmethod
        def empty_cache() -> None:
            state["events"].append(("empty_cache", True))

        @staticmethod
        def reset_peak_memory_stats(_dev: int) -> None:
            state["resets"] += 1
            state["events"].append(("reset_peak", state["resets"]))
            state["peak_default_mib"] = state["cur_default_mib"]

    class _FakeTorch:
        cuda = _FakeCuda

    class _FakeLib:
        @staticmethod
        def ms_vmm_scope_begin(_h: Any) -> int:
            return 0

        @staticmethod
        def ms_vmm_scope_end(_h: Any, _s: Any) -> int:
            return 0

    class _FakePluggable:
        @staticmethod
        def allocator() -> object:
            return object()

    def _update_hwm() -> None:
        state["events"].append(("update_hwm", float(state["peak_default_mib"])))
        state["recorded_hwm_mib"] = max(float(state["recorded_hwm_mib"]), float(state["peak_default_mib"]))

    vmm = tripool_mod.TriPoolVMM.__new__(tripool_mod.TriPoolVMM)
    vmm.lib = _FakeLib()
    vmm._handle = 1
    vmm.device = 0
    vmm._pluggable = _FakePluggable()
    vmm._pt_quota_fraction = 0.50
    vmm._pre_scope_hwm_cb = _update_hwm
    vmm._scope_depth = 0
    vmm._raw_transient_frames = []
    vmm._current_stream_ptr = lambda: 0  # type: ignore[method-assign]
    vmm.maybe_evict_thinking_kv_on_high_watermark = lambda **kw: 0  # type: ignore[method-assign]
    vmm._release_raw_transient_frame = lambda popped, sp: None  # type: ignore[method-assign]
    vmm._torch_cuda_ready = lambda: True  # type: ignore[method-assign]

    def _fn_arena2_spike() -> str:
        # Arena-2 MemPool allocation inflates PyTorch's reported peak to 5000 MiB (double-counted).
        state["peak_default_mib"] = 5000.0
        state["events"].append(("fn", True))
        return "pooled"

    def _cloner_default_spike(x: str) -> str:
        # Real default-pool transient spike during clone (600 MiB) then settles to 110 MiB.
        state["cur_default_mib"] = 600.0
        state["peak_default_mib"] = max(state["peak_default_mib"], 600.0)
        state["cur_default_mib"] = 110.0
        state["events"].append(("clone", True))
        return f"cloned:{x}"

    orig_torch = tripool_mod._TORCH
    tripool_mod._TORCH = _FakeTorch
    try:
        out = vmm.run_in_transient_scope(_fn_arena2_spike, clone_fn=_cloner_default_spike)
        assert out == "cloned:pooled"
    finally:
        tripool_mod._TORCH = orig_torch

    # 1. `reset_peak_memory_stats` must execute strictly ONCE, strictly BEFORE `cloner`, while
    #    `set_per_process_memory_fraction(0.50)` is restored AFTER `cloner` drops `pool`.
    assert state["resets"] == 1
    idx_exit = state["events"].index(("exit_pool", True))
    idx_reset = state["events"].index(("reset_peak", 1))
    idx_clone = state["events"].index(("clone", True))
    idx_restore = state["events"].index(("set_frac", 0.50))
    assert idx_exit < idx_reset < idx_clone < idx_restore, f"bad ordering: {state['events']}"
    # 2. Recorded default-pool HWM must equal the 600 MiB cloner spike (neither 5000 MiB MemPool nor erased 110 MiB).
    assert state["recorded_hwm_mib"] == 600.0
    assert state["peak_default_mib"] == 600.0

    # 3. Exception inside `fn()` before `cloner` must still scrub the Arena-2 double-count peak cleanly.
    state["cur_default_mib"] = 120.0
    state["peak_default_mib"] = 120.0
    state["recorded_hwm_mib"] = 0.0
    state["resets"] = 0
    state["events"].clear()

    def _fn_fail() -> str:
        state["peak_default_mib"] = 4800.0
        raise RuntimeError("boom inside Arena-2")

    tripool_mod._TORCH = _FakeTorch
    try:
        with pytest.raises(RuntimeError, match="boom inside Arena-2"):
            vmm.run_in_transient_scope(_fn_fail, clone_fn=lambda x: x)
    finally:
        tripool_mod._TORCH = orig_torch
    assert state["resets"] == 1
    assert state["recorded_hwm_mib"] == 120.0
    assert state["peak_default_mib"] == 120.0

    # 4. Real PyTorch `CUDAPluggableAllocator` case where `pooled_out` keeps 48 MiB live in MemPool
    #    during `cloner()`: exact `pool_live_b` MUST be subtracted from `max_memory_reserved` while
    #    preserving the true 600 MiB default-pool `cloner` spike in `last_scope_default_peak_bytes`.
    MIB_B = 1024 * 1024
    pool_state = {
        "default_cur": 100 * MIB_B,
        "pool_live": 0,
        "peak_total": 100 * MIB_B,
        "resets": 0,
        "recorded_hwm_b": 0,
    }

    class _FakePoolObj:
        def __del__(self) -> None:
            pool_state["pool_live"] = 0

    class _FakeCudaWithPoolRes(_FakeCuda):
        @staticmethod
        def MemPool(_alloc: Any) -> object:
            return _FakePoolObj()

        @staticmethod
        def memory_reserved(_dev: int) -> int:
            return int(pool_state["default_cur"] + pool_state["pool_live"])

        @staticmethod
        def max_memory_reserved(_dev: int) -> int:
            return int(pool_state["peak_total"])

        @staticmethod
        def reset_peak_memory_stats(_dev: int) -> None:
            pool_state["resets"] += 1
            pool_state["peak_total"] = int(pool_state["default_cur"] + pool_state["pool_live"])

    class _FakeTorchPoolRes:
        cuda = _FakeCudaWithPoolRes

    vmm._last_scope_default_peak_bytes = 0

    def _update_hwm_pool() -> None:
        cur_b = _FakeCudaWithPoolRes.memory_reserved(0)
        pk_b = _FakeCudaWithPoolRes.max_memory_reserved(0)
        sc_b = vmm.last_scope_default_peak_bytes
        pool_state["recorded_hwm_b"] = max(pool_state["recorded_hwm_b"], cur_b, pk_b, sc_b)

    vmm._pre_scope_hwm_cb = _update_hwm_pool

    def _fn_live_pooled() -> str:
        # Simulate 2.78 GiB (2,847 MiB) live Arena-2 private MemPool held across `cloner()`.
        pool_state["pool_live"] = 2847 * MIB_B
        pool_state["peak_total"] = max(pool_state["peak_total"], 6500 * MIB_B)
        return "pooled_278g"

    def _cloner_with_live_pool(x: str) -> str:
        pool_state["default_cur"] = 600 * MIB_B
        pool_state["peak_total"] = max(pool_state["peak_total"], pool_state["default_cur"] + pool_state["pool_live"])
        pool_state["default_cur"] = 110 * MIB_B
        return f"cloned:{x}"

    tripool_mod._TORCH = _FakeTorchPoolRes
    try:
        out4 = vmm.run_in_transient_scope(_fn_live_pooled, clone_fn=_cloner_with_live_pool)
        assert out4 == "cloned:pooled_278g"
    finally:
        tripool_mod._TORCH = orig_torch
    # Exact 600 MiB default-pool spike preserved (NOT 3,447 MiB double-counted, NOT erased 110 MiB!).
    assert vmm.last_scope_default_peak_bytes == 600 * MIB_B
    assert pool_state["recorded_hwm_b"] == 600 * MIB_B
    assert pool_state["peak_total"] == 110 * MIB_B
    assert pool_state["resets"] == 2


def test_worker_gpu_isolation_and_nvml_compute_app_audit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify P0-2(a): per-worker `CUDA_VISIBLE_DEVICES` isolation, pacer topology under `dev_cnt=1`,
    and `_GpuNvmlPoller` per-PID compute-app stray-context telemetry."""
    import threading
    from morphserve.engine.worker_proc import _build_local_pacer_topology, _resolve_worker_cuda_visible_device
    from morphserve.models.base import _GpuNvmlPoller
    from morphserve.router.topology import ClusterTopologyProfile

    assert _resolve_worker_cuda_visible_device("", 0) == "0"
    assert _resolve_worker_cuda_visible_device("", 5) == "5"
    assert _resolve_worker_cuda_visible_device("4,5,6,7", 2) == "6"
    assert _resolve_worker_cuda_visible_device("GPU-aaa,GPU-bbb,GPU-ccc", 1) == "GPU-bbb"
    assert _resolve_worker_cuda_visible_device("GPU-solo", 3) == "GPU-solo"

    topo = ClusterTopologyProfile.a100_pcie_8gpu_default()
    p_topo = _build_local_pacer_topology(topo, global_rank=5, eff_gpn=8, dev_cnt=1)
    assert p_topo.num_gpus == 1
    assert p_topo.half_group_of(0).group_id == topo.half_group_of(5).group_id
    assert p_topo.half_group_of(0).numa_node == topo.half_group_of(5).numa_node

    poller = _GpuNvmlPoller.__new__(_GpuNvmlPoller)
    poller.rank = 5
    poller.device = "cuda:0"
    poller._lock = threading.Lock()
    poller._selector_kind = "index"
    poller._selector_value = 5
    poller._peak_compute_apps = []

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    assert poller._resolve_device_selector() == ("index", 5)
    poller.device = "cuda"
    assert poller._resolve_device_selector() == ("index", 5)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-deadbeef")
    assert poller._resolve_device_selector() == ("uuid", "GPU-deadbeef")

    # Clean isolated GPU: single PID == worker_pid -> 0 stray contexts.
    poller.query_compute_processes = lambda: [{"pid": 4242, "used_mib": 32100.0}]  # type: ignore[method-assign]
    clean = poller.compute_apps_summary(worker_pid=4242)
    assert clean["nvml_pid_match_mode"] == "exact_pid"
    assert clean["nvml_compute_app_count"] == 1
    assert clean["nvml_stray_pid_count"] == 0
    assert clean["nvml_stray_used_mib"] == 0.0

    # Same app count tie-break prefers higher total MiB (never returning a stale low-MiB reset snapshot).
    poller._peak_compute_apps = [{"pid": 4242, "used_mib": 15000.0}]
    higher = poller.compute_apps_summary(worker_pid=4242)
    assert higher["nvml_compute_apps"][0]["used_mib"] == 32100.0

    # K8s PID-namespace fallback: NVML reports host PID 999999 while container `worker_pid=4242`.
    poller._peak_compute_apps = []
    poller.query_compute_processes = lambda: [{"pid": 999999, "used_mib": 32100.0}]  # type: ignore[method-assign]
    k8s_clean = poller.compute_apps_summary(worker_pid=4242)
    assert k8s_clean["nvml_pid_match_mode"] == "container_ns_fallback"
    assert k8s_clean["nvml_compute_app_count"] == 1
    assert k8s_clean["nvml_stray_pid_count"] == 0
    assert k8s_clean["nvml_stray_used_mib"] == 0.0

    poller._peak_compute_apps = [
        {"pid": 999999, "used_mib": 32100.0},
        {"pid": 999998, "used_mib": 496.0},
        {"pid": 999997, "used_mib": 496.0},
    ]
    k8s_dirty = poller.compute_apps_summary(worker_pid=4242)
    assert k8s_dirty["nvml_pid_match_mode"] == "container_ns_fallback"
    assert k8s_dirty["nvml_compute_app_count"] == 3
    assert k8s_dirty["nvml_stray_pid_count"] == 2
    assert k8s_dirty["nvml_stray_used_mib"] == 992.0

    # Stray-context GPU-0 failure signature (exact PID): 2 foreign worker PIDs holding 496 MiB each.
    poller._peak_compute_apps = [
        {"pid": 4242, "used_mib": 32100.0},
        {"pid": 4243, "used_mib": 496.0},
        {"pid": 4244, "used_mib": 496.0},
    ]
    dirty = poller.compute_apps_summary(worker_pid=4242)
    assert dirty["nvml_pid_match_mode"] == "exact_pid"
    assert dirty["nvml_compute_app_count"] == 3
    assert dirty["nvml_stray_pid_count"] == 2
    assert dirty["nvml_stray_used_mib"] == 992.0


def test_vmm_naive_cache_append_inplace_atomic_rollback_on_v_oom() -> None:
    """Verify `VmmNaiveCache.append_inplace` rolls back K length/region atomically when V raises OOM,
    so subsequent `truncate()` / `mark_thinking()` / `ensure_resident()` never materialize mismatched
    K vs V sequence lengths (root cause of `mha_fwd`: `v dimension 1 must have size 15443, got 10541`)."""
    import numpy as np
    from morphserve.vmm.kv_cache import VmmNaiveCache
    from morphserve.vmm.tripool import VmmOutOfMemoryError

    class _MockSimVmm:
        def __init__(self) -> None:
            self.is_simulated = True
            self.allow_overflow = False
            self._next_rid = 1
            self._bufs: dict[int, bytearray] = {}
            self._mapped: dict[int, int] = {}
            self._swapped: set[int] = set()
            self.fail_next_ensure = False

        def stats_dict(self) -> dict[str, int]:
            return {"min_granularity_bytes": 2 * 1024 * 1024}

        def kv_session_create(self) -> int:
            return 1

        def kv_session_destroy(self, _sid: int) -> None:
            pass

        def kv_session_touch(self, _sid: int) -> None:
            pass

        def kv_session_set_pinned(self, _sid: int, _p: bool) -> None:
            pass

        def kv_region_alloc(self, cap: int, session_id: int = 0) -> int:
            rid = self._next_rid
            self._next_rid += 1
            self._bufs[rid] = bytearray(max(2 * 1024 * 1024, int(cap)))
            self._mapped[rid] = 0
            return rid

        def kv_region_ensure(self, rid: int, needed_b: int, stream_ptr: int = 0) -> None:
            if self.fail_next_ensure:
                self.fail_next_ensure = False
                raise VmmOutOfMemoryError("injected V append OOM")
            gran = 2 * 1024 * 1024
            aligned = ((max(1, int(needed_b)) + gran - 1) // gran) * gran
            if aligned > len(self._bufs[rid]):
                self._bufs[rid].extend(b"\x00" * (aligned - len(self._bufs[rid])))
            self._mapped[rid] = max(self._mapped[rid], aligned)

        def kv_region_mapped_bytes(self, rid: int) -> int:
            return int(self._mapped.get(rid, 0))

        def kv_region_uint8_view(self, rid: int, nbytes: int) -> memoryview:
            return memoryview(self._bufs[rid])[: int(nbytes)]

        def kv_region_free(self, rid: int, stream_ptr: int = 0) -> None:
            self._bufs.pop(rid, None)
            self._mapped.pop(rid, None)
            self._swapped.discard(rid)

    vmm = _MockSimVmm()
    cache = VmmNaiveCache(num_layers=2, vmm=vmm, max_seq_len=128)
    try:
        # 1. Existing layer 0 with len=4: K grows to len=10, then V raises VmmOutOfMemoryError.
        k0 = np.ones((4, 2, 4), dtype=np.float32)
        v0 = np.full((4, 2, 4), 2.0, dtype=np.float32)
        fk0, fv0 = cache.append_inplace(0, k0, v0)
        assert fk0.shape == (4, 2, 4) and fv0.shape == (4, 2, 4)

        k_grow = np.full((6, 2, 4), 3.0, dtype=np.float32)
        v_grow = np.full((6, 2, 4), 4.0, dtype=np.float32)
        orig_single = cache._append_single_kind_inplace

        def _fail_on_v(kind: str, lidx: int, step_t: Any, prev_v: Any) -> Any:
            if kind == "v":
                raise VmmOutOfMemoryError("injected V OOM after K append")
            return orig_single(kind, lidx, step_t, prev_v)

        cache._append_single_kind_inplace = _fail_on_v  # type: ignore[method-assign]
        try:
            with pytest.raises(VmmOutOfMemoryError, match="injected V OOM"):
                cache.append_inplace(0, k_grow, v_grow)
        finally:
            cache._append_single_kind_inplace = orig_single  # type: ignore[method-assign]

        # K length MUST roll back to 4 matching V, and rebuilding views from `_lengths` MUST stay aligned!
        assert cache._lengths[("k", 0)] == 4
        assert cache._lengths[("v", 0)] == 4
        assert int(cache.key_cache[0].shape[0]) == 4
        assert int(cache.value_cache[0].shape[0]) == 4
        cache._refresh_layer_view_from_capacity(("k", 0), cache._region_ids[("k", 0)], cache._mapped_bytes[("k", 0)])
        cache._refresh_layer_view_from_capacity(("v", 0), cache._region_ids[("v", 0)], cache._mapped_bytes[("v", 0)])
        assert int(cache.key_cache[0].shape[0]) == 4
        assert int(cache.value_cache[0].shape[0]) == 4

        # 2. Fresh empty layer 1: K allocates, then V raises OOM -> K region & length MUST be released cleanly.
        cache._append_single_kind_inplace = _fail_on_v  # type: ignore[method-assign]
        try:
            with pytest.raises(VmmOutOfMemoryError, match="injected V OOM"):
                cache.append_inplace(1, k0, v0)
        finally:
            cache._append_single_kind_inplace = orig_single  # type: ignore[method-assign]

        assert ("k", 1) not in cache._region_ids
        assert ("k", 1) not in cache._lengths
        assert cache.key_cache[1] is None
        assert cache.value_cache[1] is None

        # 3. Shared-layer promotion during K (>1 MiB half_b) followed by V OOM still keeps K/V aligned at len=4.
        big_k = np.ones((40000, 2, 4), dtype=np.float32)
        big_v = np.ones((40000, 2, 4), dtype=np.float32)
        cache._append_single_kind_inplace = _fail_on_v  # type: ignore[method-assign]
        try:
            with pytest.raises(VmmOutOfMemoryError, match="injected V OOM"):
                cache.append_inplace(0, big_k, big_v)
        finally:
            cache._append_single_kind_inplace = orig_single  # type: ignore[method-assign]
        assert cache._lengths[("k", 0)] == 4 and cache._lengths[("v", 0)] == 4
        cache._refresh_layer_view_from_capacity(("k", 0), cache._region_ids[("k", 0)], cache._mapped_bytes[("k", 0)])
        cache._refresh_layer_view_from_capacity(("v", 0), cache._region_ids[("v", 0)], cache._mapped_bytes[("v", 0)])
        assert int(cache.key_cache[0].shape[0]) == 4 and int(cache.value_cache[0].shape[0]) == 4

        # 4. `truncate(4)` clamps stale `_lengths` even if `key_cache[0]` already has length 4.
        cache._lengths[("k", 0)] = 10
        cache.truncate(4)
        assert cache._lengths[("k", 0)] == 4
        assert cache._lengths[("v", 0)] == 4

        # 5. CoW-forked layer (external `prev_k`/`prev_v` with NO own region yet): K materializes,
        #    then V OOMs -> K's new region MUST be freed without leaking and `key_cache` stays at len=4!
        cow_child = VmmNaiveCache(num_layers=2, vmm=vmm, max_seq_len=128)
        try:
            dict.__setitem__(cow_child.key_cache, 0, cache.key_cache[0])
            dict.__setitem__(cow_child.value_cache, 0, cache.value_cache[0])
            orig_cow_single = cow_child._append_single_kind_inplace

            def _cow_fail_v(kind: str, lidx: int, step_t: Any, prev_v: Any) -> Any:
                if kind == "v":
                    raise VmmOutOfMemoryError("injected CoW V OOM")
                return orig_cow_single(kind, lidx, step_t, prev_v)

            cow_child._append_single_kind_inplace = _cow_fail_v  # type: ignore[method-assign]
            try:
                with pytest.raises(VmmOutOfMemoryError, match="injected CoW V OOM"):
                    cow_child.append_inplace(0, k_grow, v_grow)
            finally:
                cow_child._append_single_kind_inplace = orig_cow_single  # type: ignore[method-assign]

            assert ("k", 0) not in cow_child._region_ids
            assert int(cow_child.key_cache[0].shape[0]) == 4
            assert int(cow_child.value_cache[0].shape[0]) == 4
        finally:
            cow_child.close()

        # 6. `prepare_fast_ar_decode` partial OOM clears all `_fast_k_caps`/`_fast_v_caps`, and
        #    `append_ar_token_fast` cleanly falls back to `append_inplace` if speculative grow OOMs.
        cache.append_inplace(1, k0, v0)
        assert cache.prepare_fast_ar_decode(reserve_tokens=16) is True
        # Trigger speculative regrow OOM on `append_ar_token_fast` by shrinking fast cap view artificially.
        orig_prep = cache.prepare_fast_ar_decode
        cache._fast_k_lens[0] = int(cache._fast_k_caps[0].shape[0])

        def _oom_prep(reserve_tokens: int = 128) -> bool:
            raise VmmOutOfMemoryError("speculative reserve OOM")

        cache.prepare_fast_ar_decode = _oom_prep  # type: ignore[method-assign]
        try:
            # Force fast length back to real length 4 before triggering regrow via `reserve` failure
            cache._fast_k_lens[0] = 4
            cache._fast_v_lens[0] = 4
            cache._fast_k_caps[0] = cache._fast_k_caps[0][:4]
            cache._fast_v_caps[0] = cache._fast_v_caps[0][:4]
            fk_fb, fv_fb = cache.append_ar_token_fast(0, np.ones((1, 2, 4), dtype=np.float32), np.ones((1, 2, 4), dtype=np.float32))
            assert int(fk_fb.shape[0]) == 5 and int(fv_fb.shape[0]) == 5
            assert cache._fast_ar_active is False
            assert all(c is None for c in cache._fast_k_caps)
            assert all(c is None for c in cache._fast_v_caps)
        finally:
            cache.prepare_fast_ar_decode = orig_prep  # type: ignore[method-assign]

        # 7. `prepare_fast_ar_decode` mid-loop OOM (layer 1 fails after layer 0 succeeds) clears ALL fast caps.
        orig_grow = cache._get_or_grow_capacity_view

        def _fail_layer1_grow(kind: str, lidx: int, *args: Any, **kwargs: Any) -> Any:
            if lidx == 1:
                raise VmmOutOfMemoryError("layer 1 fast-AR reserve OOM")
            return orig_grow(kind, lidx, *args, **kwargs)

        cache._get_or_grow_capacity_view = _fail_layer1_grow  # type: ignore[method-assign]
        try:
            with pytest.raises(VmmOutOfMemoryError, match="layer 1 fast-AR reserve OOM"):
                cache.prepare_fast_ar_decode(reserve_tokens=64)
        finally:
            cache._get_or_grow_capacity_view = orig_grow  # type: ignore[method-assign]
        assert cache._fast_ar_active is False
        assert all(c is None for c in cache._fast_k_caps)
        assert all(c is None for c in cache._fast_v_caps)
    finally:
        cache.close()


def test_bagel_scoped_vae_headroom_super_slot_flooring_and_fast_ar_oom_fallback() -> None:
    """Verify `_ensure_scoped_vae_vmm_headroom` floors free fine pages & growth to integer 64 MiB
    super-slot multiples, and `_try_enable_fast_ar` cleanly falls back to `set_fast_ar_mode(False)` on OOM."""
    from types import SimpleNamespace
    from morphserve.models.bagel_adapter import BagelCPTGAdapter, MIB
    from morphserve.vmm.tripool import VmmOutOfMemoryError

    evict_calls: list[dict[str, Any]] = []
    flushed = {"n": 0}

    class _MockVmm:
        max_pool_bytes = 18_432 * MIB

        def stats_dict(self) -> dict[str, int]:
            # 1919 free 2 MiB pages = 3,838 MiB raw, but only 59 full 64 MiB bundles = 3,776 MiB!
            # Plus 62 MiB raw growth = 0 full 64 MiB super handles!
            return {
                "super_handle_bytes": 64 * MIB,
                "min_granularity_bytes": 2 * MIB,
                "super_pool_free_handles": 0,
                "fine_pool_free_pages": 1919,
                "pool_total_bytes": (18_432 - 62) * MIB,
                "pool_free_bytes": 1919 * 2 * MIB,
            }

        def flush_kv_swaps(self) -> None:
            flushed["n"] += 1

    ad = BagelCPTGAdapter.__new__(BagelCPTGAdapter)
    ad.vmm = _MockVmm()
    ad.pager = object()
    ad._quota_constrained = False
    ad.policy = SimpleNamespace(use_scoped_vae=True, super_handle_mib=64, use_idle_kv_swap=True)
    ad._should_scope_vae_fn = lambda is_dec: True
    ad.available_kv_bytes = lambda *, for_dit=False: 4000 * MIB  # type: ignore[method-assign]

    def _fake_evict(target_b: int, exclude_ctx_ids: Any = (), *, for_dit: bool = False, reclaim_delta_bytes: int | None = None) -> int:
        evict_calls.append({"target_b": target_b, "reclaim_delta_bytes": reclaim_delta_bytes, "for_dit": for_dit})
        return int(reclaim_delta_bytes or 0)

    ad.evict_idle_kv_to_host = _fake_evict  # type: ignore[method-assign]
    reclaimed = ad._ensure_scoped_vae_vmm_headroom(3840 * MIB, is_decode=True, exclude_ctx_ids=("s0",))
    # Deficit MUST be exact 1 super handle (3,840 - 3,776 = 64 MiB), NOT 0!
    assert reclaimed == 64 * MIB
    assert len(evict_calls) == 1 and evict_calls[0]["reclaim_delta_bytes"] == 64 * MIB
    assert flushed["n"] == 1

    # `_scoped_vae_growth_cap_bytes` clamps VMM growth by real free driver memory so lazy-mirror
    # guard and `_ensure_scoped_vae_vmm_headroom` agree when `drv_free_b < max_pool_bytes - pool_total_bytes`.
    class _MockVmmCapped:
        max_pool_bytes = 20_480 * MIB
        allow_overflow = True

        def stats_dict(self) -> dict[str, int]:
            return {
                "super_handle_bytes": 64 * MIB,
                "min_granularity_bytes": 2 * MIB,
                "super_pool_free_handles": 24,  # 1,536 MiB
                "fine_pool_free_pages": 0,
                "pool_total_bytes": 17_280 * MIB,  # 3,200 MiB cap headroom
                "pool_free_bytes": 1536 * MIB,
            }

        def flush_kv_swaps(self) -> None:
            flushed["n"] += 1

    ad.vmm = _MockVmmCapped()
    evict_calls.clear()
    ad._scoped_vae_growth_cap_bytes = 1024 * MIB
    try:
        rec_cap = ad._ensure_scoped_vae_vmm_headroom(4096 * MIB, is_decode=True, exclude_ctx_ids=("s0",))
    finally:
        ad._scoped_vae_growth_cap_bytes = None
    assert rec_cap == 1536 * MIB
    assert len(evict_calls) == 1 and evict_calls[0]["reclaim_delta_bytes"] == 1536 * MIB

    # `_try_enable_fast_ar`: double OOM triggers reclaim once then falls back to `set_fast_ar_mode(False)`.
    fast_calls: list[tuple[bool, int | None]] = []
    reclaim_calls = {"n": 0}

    class _MockPkv:
        def set_fast_ar_mode(self, enabled: bool, reserve_tokens: int | None = None) -> None:
            fast_calls.append((bool(enabled), reserve_tokens))
            if enabled:
                raise VmmOutOfMemoryError("fine pool full")

    ad._reclaim_for_oom = lambda **kw: (reclaim_calls.__setitem__("n", reclaim_calls["n"] + 1) or True)  # type: ignore[method-assign]
    ad._try_enable_fast_ar(_MockPkv(), reserve_tokens=68, exclude_ctx_ids=("s0",))
    assert reclaim_calls["n"] == 1
    assert fast_calls == [(True, 68), (True, 68), (False, None)]


def test_bagel_scoped_vae_headroom_missing_expert_subtraction() -> None:
    """Verify P0-4: `_ensure_scoped_vae_vmm_headroom` subtracts missing `moe_gen` expert handles
    (`max(0, full_expert_handles - expert_mapped_handles_current)`) when `resident_alpha < 1.0`."""
    from types import SimpleNamespace
    from morphserve.models.bagel_adapter import BagelCPTGAdapter, MIB

    stats_ref: dict[str, Any] = {}
    evict_calls: list[dict[str, Any]] = []
    flushed = {"n": 0}

    class _MockVmm:
        max_pool_bytes = 18_432 * MIB

        def stats_dict(self) -> dict[str, Any]:
            return dict(stats_ref)

        def flush_kv_swaps(self) -> None:
            flushed["n"] += 1

    ad = BagelCPTGAdapter.__new__(BagelCPTGAdapter)
    ad.vmm = _MockVmm()
    # BAGEL `moe_gen`: 28 layers x 448 MiB = 12,544 MiB = 196 x 64 MiB super handles.
    ad.pager = SimpleNamespace(num_layers=28, layer_stride_bytes=448 * MIB, total_mirror_bytes=12_544 * MIB)
    ad._quota_constrained = False
    ad.policy = SimpleNamespace(use_scoped_vae=True, super_handle_mib=64, use_idle_kv_swap=True)
    ad._should_scope_vae_fn = lambda is_dec: True
    ad.available_kv_bytes = lambda *, for_dit=False: 4000 * MIB  # type: ignore[method-assign]

    def _fake_evict(
        target_b: int,
        exclude_ctx_ids: Any = (),
        *,
        for_dit: bool = False,
        reclaim_delta_bytes: int | None = None,
    ) -> int:
        evict_calls.append({"target_b": target_b, "reclaim_delta_bytes": reclaim_delta_bytes, "for_dit": for_dit})
        return int(reclaim_delta_bytes or 0)

    ad.evict_idle_kv_to_host = _fake_evict  # type: ignore[method-assign]

    # Case 1 (`resident_alpha = 20/28 < 1.0`): 56 super handles missing and sitting in `super_pool_free_handles`
    # waiting for async prefetch, plus 10 fine bundles (320 pages). For 2,048 MiB (32 slots) VAE encode,
    # usable slots = 56 + 10 - 56 = 10 -> exact deficit MUST be 22 x 64 MiB = 1,408 MiB (NOT 0!).
    stats_ref.clear()
    stats_ref.update(
        {
            "super_handle_bytes": 64 * MIB,
            "min_granularity_bytes": 2 * MIB,
            "super_pool_free_handles": 56,
            "fine_pool_free_pages": 320,
            "expert_mapped_handles_current": 140,
            "pool_total_bytes": 18_432 * MIB,
            "pool_free_bytes": (56 * 64 + 320 * 2) * MIB,
        }
    )
    reclaimed_1 = ad._ensure_scoped_vae_vmm_headroom(2048 * MIB, is_decode=False)
    assert reclaimed_1 == 22 * 64 * MIB
    assert len(evict_calls) == 1 and evict_calls[-1]["reclaim_delta_bytes"] == 22 * 64 * MIB
    assert flushed["n"] == 1

    # Case 2 (`resident_alpha < 1.0` spillover into fine bundles): 56 missing expert handles,
    # only 20 free super handles + 60 free fine bundles (1,920 pages). Reload needs 20 super + 36 fine
    # bundles, leaving 24 slots for VAE -> deficit for 32-slot VAE encode MUST be 8 x 64 MiB = 512 MiB.
    stats_ref.update(
        {
            "super_pool_free_handles": 20,
            "fine_pool_free_pages": 1920,
            "expert_mapped_handles_current": 140,
            "pool_free_bytes": (20 * 64 + 1920 * 2) * MIB,
        }
    )
    reclaimed_2 = ad._ensure_scoped_vae_vmm_headroom(2048 * MIB, is_decode=False)
    assert reclaimed_2 == 8 * 64 * MIB
    assert len(evict_calls) == 2 and evict_calls[-1]["reclaim_delta_bytes"] == 8 * 64 * MIB

    # Case 3 (`pool_free_bytes` fallback branch without split pool counters): same 56 missing handles,
    # 66 total free super slots -> 10 usable slots -> 22 x 64 MiB deficit.
    stats_ref.clear()
    stats_ref.update(
        {
            "super_handle_bytes": 64 * MIB,
            "min_granularity_bytes": 2 * MIB,
            "expert_mapped_handles_current": 140,
            "pool_total_bytes": 18_432 * MIB,
            "pool_free_bytes": 66 * 64 * MIB,
        }
    )
    reclaimed_3 = ad._ensure_scoped_vae_vmm_headroom(2048 * MIB, is_decode=False)
    assert reclaimed_3 == 22 * 64 * MIB

    # Case 4 (`resident_alpha == 1.0`): all 196 handles mapped -> 0 missing -> 32 free super handles suffice.
    stats_ref.clear()
    stats_ref.update(
        {
            "super_handle_bytes": 64 * MIB,
            "min_granularity_bytes": 2 * MIB,
            "super_pool_free_handles": 32,
            "fine_pool_free_pages": 0,
            "expert_mapped_handles_current": 196,
            "pool_total_bytes": 18_432 * MIB,
            "pool_free_bytes": 32 * 64 * MIB,
        }
    )
    reclaimed_4 = ad._ensure_scoped_vae_vmm_headroom(2048 * MIB, is_decode=False)
    assert reclaimed_4 == 0
    assert len(evict_calls) == 3

    # Case 5 (total_mirror_bytes-only pager mock & extreme deficit clamping): 10 free handles < 56 missing
    # -> usable_slots clamped to 0, deficit bounded by exact need (32 x 64 MiB = 2,048 MiB).
    ad.pager = SimpleNamespace(total_mirror_bytes=12_544 * MIB)
    stats_ref.clear()
    stats_ref.update(
        {
            "super_handle_bytes": 64 * MIB,
            "min_granularity_bytes": 2 * MIB,
            "super_pool_free_handles": 10,
            "fine_pool_free_pages": 0,
            "expert_mapped_handles_current": 140,
            "pool_total_bytes": 18_432 * MIB,
            "pool_free_bytes": 10 * 64 * MIB,
        }
    )
    reclaimed_5 = ad._ensure_scoped_vae_vmm_headroom(2048 * MIB, is_decode=False)
    assert reclaimed_5 == 2048 * MIB
    assert len(evict_calls) == 4

    # Case 6 (partial stats_dict omitting `expert_mapped_handles_current`): do NOT assume 0 mapped
    # (196 missing) and trigger a spurious 2,048 MiB eviction when 32 super handles are free.
    ad.pager = SimpleNamespace(num_layers=28, layer_stride_bytes=448 * MIB, total_mirror_bytes=12_544 * MIB)
    stats_ref.clear()
    stats_ref.update(
        {
            "super_handle_bytes": 64 * MIB,
            "min_granularity_bytes": 2 * MIB,
            "super_pool_free_handles": 32,
            "fine_pool_free_pages": 0,
            "pool_total_bytes": 18_432 * MIB,
        }
    )
    reclaimed_6 = ad._ensure_scoped_vae_vmm_headroom(2048 * MIB, is_decode=False)
    assert reclaimed_6 == 0
    assert len(evict_calls) == 4

    # Case 7 (`pool_free_bytes` fallback branch floors pool_free_bytes and grow_b independently):
    # 63 MiB free + 1 MiB growth -> 0 full 64 MiB super slots (must NOT merge into 1 phantom slot).
    stats_ref.clear()
    stats_ref.update(
        {
            "super_handle_bytes": 64 * MIB,
            "min_granularity_bytes": 2 * MIB,
            "expert_mapped_handles_current": 196,
            "pool_total_bytes": (18_432 - 1) * MIB,
            "pool_free_bytes": 63 * MIB,
        }
    )
    reclaimed_7 = ad._ensure_scoped_vae_vmm_headroom(64 * MIB, is_decode=False)
    assert reclaimed_7 == 64 * MIB
    assert len(evict_calls) == 5

    # Case 8 (`allow_vmm_overflow=False`): ungrowable `max_pool_bytes - pool_total_bytes` must NOT
    # be counted as free super slots.
    ad.policy = SimpleNamespace(
        use_scoped_vae=True, super_handle_mib=64, use_idle_kv_swap=True, allow_vmm_overflow=False
    )
    stats_ref.clear()
    stats_ref.update(
        {
            "super_handle_bytes": 64 * MIB,
            "min_granularity_bytes": 2 * MIB,
            "super_pool_free_handles": 0,
            "fine_pool_free_pages": 0,
            "expert_mapped_handles_current": 196,
            "pool_total_bytes": 16_384 * MIB,
        }
    )
    reclaimed_8 = ad._ensure_scoped_vae_vmm_headroom(2048 * MIB, is_decode=False)
    assert reclaimed_8 == 2048 * MIB
    assert len(evict_calls) == 6


def test_bagel_update_image_ctx_cuda_headroom_inside_generation_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_update_image_ctx` defines `is_cuda` and calls `_ensure_scoped_vae_vmm_headroom`
    strictly inside `pager.generation_mode(prefetch_all=True)` before `forward_cache_update_vae`."""
    from contextlib import contextmanager, nullcontext
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")
    from morphserve.models.bagel_adapter import BagelCPTGAdapter, MIB

    events: list[tuple[str, Any]] = []

    class _OrderedPager:
        num_layers = 28
        layer_stride_bytes = 448 * MIB
        total_mirror_bytes = 12_544 * MIB

        @contextmanager
        def generation_mode(
            self,
            *,
            prefetch_all: bool = True,
            pacer: Any = None,
            rank: int = 0,
            exclude_session_ids: Any = (),
        ):
            events.append(("gen_enter", bool(prefetch_all)))
            try:
                yield
            finally:
                events.append(("gen_exit", True))

    class _FakeBagel:
        @staticmethod
        def prepare_vae_images(**kw: Any) -> tuple[dict[str, Any], list[int], list[int]]:
            events.append(("prepare_vae", True))
            return {"dummy": 1}, [8], [8]

        @staticmethod
        def forward_cache_update_vae(_vae: Any, pkv: Any, **kw: Any) -> Any:
            events.append(("forward_vae", kw.get("dummy")))
            return pkv

    ad_ctx = BagelCPTGAdapter.__new__(BagelCPTGAdapter)
    ad_ctx.naive_offloader = None
    ad_ctx.device = torch.device("cuda:0")
    ad_ctx.rank = 0
    ad_ctx.pacer = None
    ad_ctx.vmm = SimpleNamespace(stats_dict=lambda: {})
    ad_ctx.pager = _OrderedPager()
    ad_ctx.pipeline = SimpleNamespace(bagel=_FakeBagel(), vae=object(), new_token_ids={})

    def _rec_headroom(vae_need_bytes: int, *, is_decode: bool, exclude_ctx_ids: Any = ()) -> int:
        events.append(("headroom", (int(vae_need_bytes), bool(is_decode))))
        return 0

    ad_ctx._ensure_scoped_vae_vmm_headroom = _rec_headroom  # type: ignore[method-assign]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda _s: None)
    monkeypatch.setattr(torch, "autocast", lambda **_kw: nullcontext())

    ctx_state: dict[str, Any] = {
        "kv_lens": [0],
        "ropes": [0],
        "past_key_values": SimpleNamespace(session_id=7),
    }
    ad_ctx._update_image_ctx(ctx_state, object(), update_vae=True, update_vit=False)
    assert events == [
        ("prepare_vae", True),
        ("gen_enter", True),
        ("headroom", (2048 * MIB, False)),
        ("forward_vae", 1),
        ("gen_exit", True),
    ]
    assert ctx_state["kv_lens"] == [8]
    assert ctx_state["ropes"] == [8]

    # CPU device with `torch.cuda.is_available() == True`: `is_cuda` MUST be False (skip headroom).
    events.clear()
    ad_ctx.device = torch.device("cpu")
    ad_ctx._update_image_ctx(ctx_state, object(), update_vae=True, update_vit=False)
    assert events == [
        ("prepare_vae", True),
        ("gen_enter", True),
        ("forward_vae", 1),
        ("gen_exit", True),
    ]

    # Fix 5 double-thrashing regression: when `vae.encode` and `padded_images` are present,
    # `vae.encode()` MUST execute BEFORE `generation_mode(prefetch_all=True)`!
    # Use `FakeGpuDeviceProbe(is_cuda=True, device=cpu)` so CPU-only hosts never call `torch._C._cuda_init()`.
    from morphserve.models.device_probe import FakeGpuDeviceProbe

    events.clear()
    ad_ctx.device = torch.device("cpu")
    ad_ctx._cuda_probe = FakeGpuDeviceProbe(is_cuda=True, device=torch.device("cpu"))

    class _RealVae:
        def encode(self, x: Any) -> str:
            events.append(("vae_encode", tuple(x.shape)))
            return "pre_encoded_lat"

    class _RealBagel:
        @staticmethod
        def prepare_vae_images(**_kw: Any) -> tuple[dict[str, Any], list[int], list[int]]:
            events.append(("prepare_vae", True))
            return {"padded_images": torch.zeros((1, 3, 512, 512))}, [16], [16]

        @staticmethod
        def forward_cache_update_vae(vae_arg: Any, pkv: Any, **kw: Any) -> Any:
            lat = vae_arg.encode(kw["padded_images"])
            events.append(("forward_vae_lat", lat))
            return pkv

    ad_ctx.pipeline = SimpleNamespace(bagel=_RealBagel(), vae=_RealVae(), new_token_ids={})
    from contextlib import contextmanager

    @contextmanager
    def _suppress_cm():
        events.append(("suppress_enter", True))
        try:
            yield None
        finally:
            events.append(("suppress_exit", True))

    ad_ctx.pager.suppress_vae_encode_restore = _suppress_cm
    ad_ctx._update_image_ctx(ctx_state, object(), update_vae=True, update_vit=False)
    assert events == [
        ("prepare_vae", True),
        ("headroom", (2048 * MIB, False)),
        ("suppress_enter", True),
        ("vae_encode", (1, 3, 512, 512)),
        ("suppress_exit", True),
        ("gen_enter", True),
        ("forward_vae_lat", "pre_encoded_lat"),
        ("gen_exit", True),
    ]


def test_bagel_generate_dit_pending_deferral_oom_retry_and_scoped_decode_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `generate_dit` wraps `_apply_pending_deferral` in bounded OOM reclaim+retry,
    preserves pre-forked CFG branches on VAE-only deferral rollback, and requests the true
    `6,144 MiB` (`96 x 64 MiB`) Arena-2 decode target when 1024px Scoped VAE is entered."""
    from contextlib import nullcontext
    torch = pytest.importorskip("torch")
    from morphserve.engine.config import EnginePolicyConfig
    from morphserve.models.bagel_adapter import BagelCPTGAdapter, MIB
    from morphserve.vmm.tripool import VmmOutOfMemoryError

    img_path = tmp_path / "src.png"
    Image.new("RGB", (32, 32), color=(80, 140, 200)).save(img_path)

    pipe, cache_cls = _build_bagel_stub(torch)
    pol = EnginePolicyConfig.from_preset(
        "monolithic_dp",
        num_gpus=1,
        use_tripool_vmm=False,
        use_expert_pager=False,
        use_scoped_vae=True,
        use_module3_cow_loopback=False,
        use_idle_kv_swap=True,
        preemption_mode="non_preemptive",
    )
    adapter = BagelCPTGAdapter(
        rank=0,
        policy=pol,
        bench_root=tmp_path,
        pipeline=pipe,
        naive_cache_cls=cache_cls,
        device=torch.device("cpu"),
    )
    try:
        adapter.bind_runtime_resources()

        # Case 1: `deferral.turn_cmd` hits VMM OOM on attempt 0 and CUDA OOM on attempt 1,
        # rolls back atomically, calls `_reclaim_for_oom`, and succeeds on attempt 2!
        adapter.prepare_turn("s_def", {"prompt": "base turn", "prepare_for_dit": False})
        sess = adapter._ctx_store["s_def"]
        orig_len = sess.main_seq_len()
        sess.ensure_deferral().turn_cmd = {
            "use_prev_image": False,
            "prev_image_path": None,
            "image_paths": [str(img_path)],
            "prompt": "edit sunset",
        }
        orig_update_img = adapter._update_image_ctx
        attempts = {"n": 0}
        reclaims: list[tuple[tuple[str, ...], str]] = []

        def _flaky_img(ctx: dict[str, Any], img_or_u8: Any, *args: Any, **kwargs: Any) -> None:
            attempts["n"] += 1
            orig_update_img(ctx, img_or_u8, *args, **kwargs)
            if attempts["n"] == 1:
                raise VmmOutOfMemoryError("fine kv pool full on attempt 1")
            if attempts["n"] == 2:
                raise RuntimeError("CUDA out of memory on attempt 2")

        def _rec_reclaim(exclude_ctx_ids: Any = (), *, exc: BaseException | None = None) -> bool:
            reclaims.append((tuple(exclude_ctx_ids), type(exc).__name__ if exc is not None else ""))
            return True

        adapter._update_image_ctx = _flaky_img  # type: ignore[method-assign]
        adapter._reclaim_for_oom = _rec_reclaim  # type: ignore[method-assign]
        try:
            res = adapter.generate_dit(
                "s_def",
                {"ctx_id": "s_def", "prompt": "edit sunset", "height": 512, "width": 512, "dit_steps": 1, "seed": 7},
            )
            assert res["status"] == "ok"
            assert attempts["n"] == 3
            assert reclaims == [(("s_def",), "VmmOutOfMemoryError"), (("s_def",), "RuntimeError")]
            assert not sess.has_pending_deferral
            # Atomic rollback on attempts 1 & 2 means main KV only grew ONCE (not 3x!).
            assert sess.main_seq_len() > orig_len
            expected_once_len = sess.main_seq_len()
        finally:
            adapter._update_image_ctx = orig_update_img  # type: ignore[method-assign]

        # Case 2: VAE-only deferral (`deferral.turn_cmd is None`, e.g. `static_nccl_fission`)
        # with pre-existing `cfg_text_ctx` & `cfg_img_ctx`: OOM rollback preserves CFG branches!
        adapter.prepare_turn("s_fis", {"prompt": "first turn", "prepare_for_dit": True})
        sess_f = adapter._ctx_store["s_fis"]
        assert sess_f.cfg_text_ctx is not None or sess_f.cfg_img_ctx is not None
        # Add a second turn so `cfg_text_ctx` is also non-None
        adapter.prepare_turn("s_fis", {"prompt": "second turn", "prepare_for_dit": True})
        assert sess_f.cfg_text_ctx is not None and sess_f.cfg_img_ctx is not None
        pre_main_len = sess_f.main_seq_len()
        pre_cfg_text_len = int(sess_f.cfg_text_ctx["kv_lens"][0])
        sess_f.ensure_deferral().vae_paths.append(str(img_path))

        fis_attempts = {"n": 0}
        fis_reclaims = {"n": 0}

        def _flaky_fis_img(ctx: dict[str, Any], img_or_u8: Any, *args: Any, **kwargs: Any) -> None:
            fis_attempts["n"] += 1
            orig_update_img(ctx, img_or_u8, *args, **kwargs)
            if fis_attempts["n"] == 2:
                # Fail on `cfg_text_ctx` AFTER `main_ctx` succeeded -> BOTH must roll back without dropping CFG!
                raise VmmOutOfMemoryError("cfg_text_ctx deferred VAE OOM")

        adapter._update_image_ctx = _flaky_fis_img  # type: ignore[method-assign]
        adapter._reclaim_for_oom = lambda **kw: (fis_reclaims.__setitem__("n", fis_reclaims["n"] + 1) or True)  # type: ignore[method-assign]
        try:
            res_f = adapter.generate_dit(
                "s_fis",
                {"ctx_id": "s_fis", "prompt": "second turn", "height": 512, "width": 512, "dit_steps": 1, "seed": 8},
            )
            assert res_f["status"] == "ok"
            assert fis_reclaims["n"] == 1
            # 2 calls on failed attempt 0 (main_ctx + cfg_text_ctx) + 2 calls on succeeded attempt 1 = 4 calls.
            assert fis_attempts["n"] == 4
            assert sess_f.main_seq_len() > pre_main_len
            assert pre_cfg_text_len > 0
            assert not sess_f.has_pending_deferral
        finally:
            adapter._update_image_ctx = orig_update_img  # type: ignore[method-assign]

        # Case 3: Retry exhaustion raises OOM and preserves `session.pending_deferral` + releases naive hold.
        sess_ex = adapter._ctx_store["s_def"]
        sess_ex.ensure_deferral().turn_cmd = {
            "use_prev_image": False,
            "prev_image_path": None,
            "image_paths": [str(img_path)],
            "prompt": "still oom",
        }
        ex_attempts = {"n": 0}
        released_holds: list[str] = []

        def _always_oom(*args: Any, **kwargs: Any) -> None:
            ex_attempts["n"] += 1
            raise VmmOutOfMemoryError("persistent deferral OOM")

        adapter._update_image_ctx = _always_oom  # type: ignore[method-assign]
        adapter._reclaim_for_oom = lambda **kw: True  # type: ignore[method-assign]
        adapter._release_naive_hold = lambda cid=None, **kw: released_holds.append(str(cid))  # type: ignore[method-assign]
        try:
            with pytest.raises(VmmOutOfMemoryError, match="persistent deferral OOM"):
                adapter.generate_dit(
                    "s_def",
                    {"ctx_id": "s_def", "prompt": "still oom", "height": 512, "width": 512, "dit_steps": 1, "seed": 9},
                )
            assert ex_attempts["n"] == 3  # 1 initial + 2 retries
            assert sess_ex.has_pending_deferral
            assert sess_ex.main_seq_len() == expected_once_len
            assert "s_def" in released_holds
        finally:
            adapter._update_image_ctx = orig_update_img  # type: ignore[method-assign]

        # Case 4: 1024px `generate_dit` Phase 2 requests `6,144 MiB` (`96 x 64 MiB`) decode headroom!
        headroom_reqs: list[tuple[int, bool]] = []
        adapter.vmm = type("_DummyVmm", (), {"stats_dict": lambda self: {}})()
        adapter._ensure_scoped_vae_vmm_headroom = lambda need_b, *, is_decode, exclude_ctx_ids=(): (  # type: ignore[method-assign]
            headroom_reqs.append((int(need_b), bool(is_decode))) or 0
        )
        adapter._ensure_cuda_driver_headroom_for_dit = lambda *a, **kw: 0  # type: ignore[method-assign]
        adapter._release_vmm_overflow_to_driver = lambda *a, **kw: 0  # type: ignore[method-assign]
        adapter._update_hwm = lambda: None  # type: ignore[method-assign]
        adapter.available_kv_bytes = lambda **kw: 1 << 40  # type: ignore[method-assign]
        adapter.device = torch.device("cuda:0")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (6536 * MIB, 40442 * MIB))
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: 15750 * MIB)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: 15750 * MIB)
        monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda dev=None: 15750 * MIB)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        monkeypatch.setattr(
            torch.cuda,
            "current_stream",
            lambda dev=None: type("_S", (), {"synchronize": lambda self: None})(),
        )
        monkeypatch.setattr(
            torch.cuda,
            "Event",
            lambda enable_timing=True: type(
                "_Ev", (), {"record": lambda self, s=None: None, "elapsed_time": lambda self, o: 1.0}
            )(),
        )
        monkeypatch.setattr(torch, "autocast", lambda **_kw: nullcontext())
        sess_ex.pending_deferral = None
        adapter._quota_constrained = True
        res_1024 = adapter.generate_dit(
            "s_def",
            {"ctx_id": "s_def", "prompt": "1024 decode", "height": 1024, "width": 1024, "dit_steps": 1, "seed": 10},
        )
        adapter._quota_constrained = False
        assert res_1024["status"] == "ok"
        assert (6144 * MIB, True) in headroom_reqs

        # Case 4b: Unconstrained 40 GB lazy host-mirror mode (`pager.mirror is None`) at 1024px MUST:
        #   - NOT call `_ensure_scoped_vae_vmm_headroom` when VMM+driver headroom is ALREADY >= 4,096 MiB (0 spurious swaps!)
        #   - Proactively request `4,096 MiB` (NOT `6,144 MiB`) when `_should_scope_vae_fn(True)` is True AND
        #     VMM+driver headroom is genuinely below `4,096 MiB`.
        headroom_reqs.clear()
        orig_pager_4b = adapter.pager
        orig_scope_4b = getattr(adapter, "_should_scope_vae_fn", None)
        adapter.pager = type(
            "_LazyPagerStub",
            (),
            {
                "mirror": None,
                "num_layers": 28,
                "layer_stride_bytes": 448 * MIB,
                "total_mirror_bytes": 12544 * MIB,
                "resident_alpha": lambda self: 1.0,
                "generation_mode": lambda self, **kw: nullcontext(),
                "restore_free_super_layers_async": lambda self: 0,
            },
        )()
        adapter._should_scope_vae_fn = lambda is_dec: bool(is_dec)
        try:
            # Plenty of free driver memory (6,536 MiB >= 4,096 MiB) -> 0 proactive swaps!
            res_1024_lazy_ok = adapter.generate_dit(
                "s_def",
                {"ctx_id": "s_def", "prompt": "1024 lazy decode ok", "height": 1024, "width": 1024, "dit_steps": 1, "seed": 11},
            )
            assert res_1024_lazy_ok["status"] == "ok"
            assert headroom_reqs == []

            # Tight VMM+driver headroom (3,200 MiB < 4,096 MiB) -> requests exactly 4,096 MiB!
            monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (3200 * MIB, 40442 * MIB))
            res_1024_lazy_tight = adapter.generate_dit(
                "s_def",
                {"ctx_id": "s_def", "prompt": "1024 lazy decode tight", "height": 1024, "width": 1024, "dit_steps": 1, "seed": 12},
            )
            assert res_1024_lazy_tight["status"] == "ok"
            assert (4096 * MIB, True) in headroom_reqs
        finally:
            adapter.pager = orig_pager_4b
            adapter.interceptor.pager = orig_pager_4b
            adapter._should_scope_vae_fn = orig_scope_4b

        # Case 4c (Fix A2): Under `_quota_constrained=True`, if fast-path PyTorch 1024px VAE decode
        # hits OOM on attempt 0, `generate_dit` latches `_force_scoped_vae_once=True`, reclaims 4096 MiB
        # VMM headroom, retries cleanly inside Scoped-VAE Arena-2, and resets `_force_scoped_vae_once=False`.
        headroom_reqs.clear()
        orig_dec_4c = adapter._decode_dit_latents
        seen_force_flags: list[bool] = []

        def _oom_then_ok_decode(*args, **kwargs):
            seen_force_flags.append(bool(getattr(adapter, "_force_scoped_vae_once", False)))
            if len(seen_force_flags) == 1:
                raise RuntimeError("CUDA out of memory during fast-path 1024px VAE decode")
            return orig_dec_4c(*args, **kwargs)

        adapter._decode_dit_latents = _oom_then_ok_decode  # type: ignore[method-assign]
        orig_pager_4c = adapter.pager
        adapter.pager = type("_DummyPager4c", (), {"generation_mode": lambda self, **kw: nullcontext(), "restore_free_super_layers_async": lambda self: 0})()
        adapter._quota_constrained = True
        try:
            res_4c = adapter.generate_dit(
                "s_def",
                {"ctx_id": "s_def", "prompt": "1024 oom fallback", "height": 1024, "width": 1024, "dit_steps": 1, "seed": 13},
            )
            assert res_4c["status"] == "ok"
            assert seen_force_flags == [False, True]
            assert (4096 * MIB, True) in headroom_reqs
            assert bool(getattr(adapter, "_force_scoped_vae_once", False)) is False
        finally:
            adapter._decode_dit_latents = orig_dec_4c  # type: ignore[method-assign]
            adapter.pager = orig_pager_4c
            adapter._quota_constrained = False

        # Case 5: `_reclaim_for_oom` returns True when `vmm.flush_kv_swaps()` reaps queued async swaps
        # (quota mode `allow_overflow=False`, `evict_idle_kv_to_host` returns 0 because idle sessions were
        # already SWAP_OUT_QUEUED, and `unused_pt` was already emptied).
        class _QueuedSwapVmm:
            def __init__(self) -> None:
                self.free_b = 0
                self.flushed = 0

            def stats_dict(self) -> dict[str, int]:
                return {"pool_free_bytes": self.free_b}

            def flush_kv_swaps(self) -> None:
                self.flushed += 1
                self.free_b = 336 * MIB

            def release_free_overflow_bytes(self, target: int = 0) -> int:
                return 0

        ad_vmm = BagelCPTGAdapter.__new__(BagelCPTGAdapter)
        ad_vmm.device = torch.device("cpu")
        ad_vmm.policy = type("_P", (), {"use_idle_kv_swap": True, "allow_vmm_overflow": False})()
        ad_vmm.vmm = _QueuedSwapVmm()
        ad_vmm.pager = None
        ad_vmm._quota_constrained = True
        ad_vmm._update_hwm = lambda: None  # type: ignore[method-assign]
        ad_vmm.evict_idle_kv_to_host = lambda *a, **kw: 0  # type: ignore[method-assign]
        assert ad_vmm._reclaim_for_oom(exclude_ctx_ids=("s0",), exc=VmmOutOfMemoryError("fine kv full")) is True
        assert ad_vmm.vmm.flushed == 1

        # Case 6: `atomic_kv_update` rollback releases oversized failed `torch.cat` storage on non-VMM
        # `NaiveCache` AND preserves CoW storage pointer identity on `cfg_text_ctx` when `preserve_existing_cfg=True`.
        from morphserve.models.bagel_adapter import BagelSessionContext, _FallbackNaiveCache

        n_lyrs = 4
        m_pkv = _FallbackNaiveCache(n_lyrs)
        for li in range(n_lyrs):
            m_pkv.key_cache[li] = torch.ones((6, 2, 4), dtype=torch.float32) * (li + 1)
            m_pkv.value_cache[li] = torch.ones((6, 2, 4), dtype=torch.float32) * (li + 10)
        sess_cow = BagelSessionContext({"kv_lens": [6], "ropes": [6], "past_key_values": m_pkv})
        sess_cow.fork_cfg_text(lambda n: _FallbackNaiveCache(n), use_cow=True)
        orig_ct_k0 = sess_cow.cfg_text_ctx["past_key_values"].key_cache[0]
        orig_ct_ptr = orig_ct_k0.untyped_storage().data_ptr()
        orig_ct_nbytes = orig_ct_k0.untyped_storage().nbytes()

        with pytest.raises(VmmOutOfMemoryError):
            with sess_cow.atomic_kv_update(preserve_existing_cfg=True):
                ct_pkv = sess_cow.cfg_text_ctx["past_key_values"]
                ct_pkv.key_cache[0] = torch.cat([ct_pkv.key_cache[0], torch.zeros((100, 2, 4))], dim=0)
                ct_pkv.value_cache[0] = torch.cat([ct_pkv.value_cache[0], torch.zeros((100, 2, 4))], dim=0)
                raise VmmOutOfMemoryError("cfg_text OOM layer 1")
        rolled_ct_k0 = sess_cow.cfg_text_ctx["past_key_values"].key_cache[0]
        assert tuple(rolled_ct_k0.shape) == (6, 2, 4)
        assert rolled_ct_k0.untyped_storage().data_ptr() == orig_ct_ptr
        assert rolled_ct_k0.untyped_storage().nbytes() == orig_ct_nbytes

        orig_m_nbytes = sess_cow.main_ctx["past_key_values"].key_cache[0].untyped_storage().nbytes()
        with pytest.raises(RuntimeError):
            with sess_cow.atomic_kv_update():
                m_pkv.key_cache[0] = torch.cat([m_pkv.key_cache[0], torch.zeros((100, 2, 4))], dim=0)
                raise RuntimeError("CUDA out of memory layer 1")
        rolled_m_k0 = sess_cow.main_ctx["past_key_values"].key_cache[0]
        assert tuple(rolled_m_k0.shape) == (6, 2, 4)
        assert rolled_m_k0.untyped_storage().nbytes() == orig_m_nbytes
    finally:
        adapter.device = torch.device("cpu")
        adapter.vmm = None
        adapter.close()


def test_bagel_mid_dit_preemption_strict_vmm_headroom_gate_and_oom_deferral() -> None:
    """Verify strict-quota (`allow_vmm_overflow=False`) mid-DiT preemption:
    (1) `_has_mid_dit_vmm_headroom_for_ar` rejects heavy/swapped/image ARs when free VMM +
        reclaimable unpinned thinking KV < demand (never counting pinned `moe_gen` or pinned DiT KV),
    (2) `generate_dit` wires the VMM gate even when `dit_slo_intact=False` so infeasible AR commands
        are cleanly deferred (0 OOM ACKs) instead of failing mid-DiT, and
    (3) defense-in-depth `_admit_preempt_cmd` rolls back partial `mark_active` pins & KV mutations
        and defers cleanly on `VmmOutOfMemoryError` up to the bounded deferral cap."""
    from contextlib import nullcontext
    import threading
    from morphserve.engine.config import EnginePolicyConfig
    from morphserve.models.bagel_adapter import BagelCPTGAdapter, BagelSessionContext, MIB, _FallbackNaiveCache
    from morphserve.vmm import VmmOutOfMemoryError
    from morphserve.worker import PreemptionSession, UnifiedPreemptiveScheduler

    torch = pytest.importorskip("torch")

    class _MockVmmCache:
        uses_vmm_backing = True

        def __init__(
            self,
            *,
            mapped_b: int = 0,
            swapped_b: int = 0,
            swapped: bool = False,
            seq_len: int = 16,
            fail_mark_active: bool = False,
        ) -> None:
            self._mapped_b = int(mapped_b)
            self._swapped_b = int(swapped_b)
            self._swapped = bool(swapped)
            self._seq_len = int(seq_len)
            self.fail_mark_active = bool(fail_mark_active)
            self.is_thinking = True
            self.is_pinned_active = False
            self.mark_active_calls = 0
            self.mark_thinking_calls = 0
            self.num_layers = 2
            self.key_cache = {0: torch.zeros((seq_len, 1, 2)), 1: torch.zeros((seq_len, 1, 2))}
            self.value_cache = {0: torch.zeros((seq_len, 1, 2)), 1: torch.zeros((seq_len, 1, 2))}

        @property
        def is_swapped(self) -> bool:
            return self._swapped

        @property
        def swapped_bytes(self) -> int:
            return self._swapped_b if self._swapped else 0

        @property
        def mapped_bytes(self) -> int:
            return 0 if self._swapped else self._mapped_b

        def set_fast_ar_mode(self, enabled: bool, *, reserve_tokens: int = 128) -> None:
            if enabled and getattr(self, "fail_fast_ar_vmm_oom", False):
                raise VmmOutOfMemoryError("TriPool cap during fast-AR pre-reserve")

        def peek_seq_len(self, layer_idx: int = 0) -> int:
            return self._seq_len

        def mark_active(self) -> None:
            self.mark_active_calls += 1
            if self.fail_mark_active:
                raise VmmOutOfMemoryError("ms_vmm_kv_session_mark_active(2) failed (rc=-1): TriPool cap")
            self.is_pinned_active = True
            self.is_thinking = False

        def mark_thinking(self, *, trigger_watermark_check: bool = False) -> None:
            self.mark_thinking_calls += 1
            self.is_pinned_active = False
            self.is_thinking = True

    class _MockStrictVmm:
        allow_overflow = False

        def __init__(self, dit_headroom_b: int) -> None:
            self.dit_headroom_b = int(dit_headroom_b)
            self.flushed = 0

        def stats_dict(self) -> dict[str, int]:
            return {
                "kv_dit_headroom_bytes": self.dit_headroom_b,
                "pool_free_bytes": self.dit_headroom_b,
                "expert_unpinned_bytes": 0,
            }

        def flush_kv_swaps(self) -> None:
            self.flushed += 1

    # --- Part A: Strict-quota VMM headroom gate math & pin exclusion ---
    pol_strict = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=1,
        allow_vmm_overflow=False,
        gpu_memory_quota_mib=34816.0,
        use_idle_kv_swap=True,
    )
    ad = BagelCPTGAdapter.__new__(BagelCPTGAdapter)
    ad.policy = pol_strict
    ad.rank = 0
    ad.device = torch.device("cpu")
    ad.vmm = _MockStrictVmm(dit_headroom_b=288 * MIB)  # 1,408 fine - 1,120 pinned bagelquota_0 = 288 MiB
    ad.pager = None
    ad._quota_constrained = True
    ad._ctx_lock = threading.RLock()
    ad._active_ctx_pins = {"dit_0": 1}
    ad._ctx_store = {
        "dit_0": BagelSessionContext(
            {"kv_lens": [19055], "ropes": [19055], "past_key_values": _MockVmmCache(mapped_b=1120 * MIB, seq_len=16)}
        ),
        "ar_swapped": BagelSessionContext(
            {
                "kv_lens": [12000],
                "ropes": [12000],
                "past_key_values": _MockVmmCache(swapped_b=640 * MIB, swapped=True, seq_len=16),
            }
        ),
        "ar_light": BagelSessionContext(
            {"kv_lens": [200], "ropes": [200], "past_key_values": _MockVmmCache(mapped_b=56 * MIB, seq_len=16)}
        ),
    }

    # Swapped 640 MiB -> page-aligned 672 MiB + 112 MiB headroom = 784 MiB > 288 MiB -> MUST reject!
    assert ad._estimate_preempt_ar_vmm_demand_bytes({"ctx_id": "ar_swapped", "prompt": "hi"}) == 784 * MIB
    assert ad._has_mid_dit_vmm_headroom_for_ar({"ctx_id": "ar_swapped", "prompt": "hi"}, enclosing_ctx_id="dit_0") is False
    # Image AR (1 image -> 672 + 112 = 784 MiB; 3 images -> 1,008 + 112 = 1,120 MiB) -> MUST reject!
    assert ad._estimate_preempt_ar_vmm_demand_bytes({"ctx_id": "new_img", "image_paths": ["a.png"]}) == 784 * MIB
    assert ad._has_mid_dit_vmm_headroom_for_ar({"ctx_id": "new_img", "image_paths": ["a.png"]}, enclosing_ctx_id="dit_0") is False
    assert ad._estimate_preempt_ar_vmm_demand_bytes({"ctx_id": "multi_img", "image_paths": ["a", "b", "c"]}) == 1120 * MIB
    assert ad._has_mid_dit_vmm_headroom_for_ar({"ctx_id": "multi_img", "image_paths": ["a", "b", "c"]}, enclosing_ctx_id="dit_0") is False
    # Light resident text AR (112 MiB <= 288 MiB) -> MUST admit!
    assert ad._estimate_preempt_ar_vmm_demand_bytes({"ctx_id": "ar_light", "prompt": "hi"}) == 112 * MIB
    assert ad._has_mid_dit_vmm_headroom_for_ar({"ctx_id": "ar_light", "prompt": "hi"}, enclosing_ctx_id="dit_0") is True
    # Pinned `dit_0` (1,120 MiB) and self `ar_light` MUST NOT be counted as reclaimable -> exact 288 MiB.
    assert ad._available_mid_dit_vmm_bytes(enclosing_ctx_id="dit_0", ar_ctx_id="ar_light") == 288 * MIB
    # For a distinct incoming AR (`new_img`), unpinned resident `ar_light` (56 MiB) IS reclaimable -> 344 MiB (< 784 MiB).
    assert ad._available_mid_dit_vmm_bytes(enclosing_ctx_id="dit_0", ar_ctx_id="new_img") == (288 + 56) * MIB

    # Adding an unpinned thinking VMM session (560 MiB via `@property mapped_bytes`) increases reclaimable headroom to 288 + 56 + 560 = 904 MiB -> fits 784 MiB!
    ad._ctx_store["idle_think"] = BagelSessionContext(
        {"kv_lens": [10000], "ropes": [10000], "past_key_values": _MockVmmCache(mapped_b=560 * MIB, seq_len=16)}
    )
    assert ad._available_mid_dit_vmm_bytes(enclosing_ctx_id="dit_0", ar_ctx_id="new_img") == (288 + 56 + 560) * MIB
    assert ad._has_mid_dit_vmm_headroom_for_ar({"ctx_id": "new_img", "image_paths": ["a.png"]}, enclosing_ctx_id="dit_0") is True
    # Pinning `idle_think` removes it from reclaimable headroom immediately -> drops back to 288 + 56 = 344 MiB < 784 MiB!
    ad._active_ctx_pins["idle_think"] = 1
    assert ad._available_mid_dit_vmm_bytes(enclosing_ctx_id="dit_0", ar_ctx_id="new_img") == (288 + 56) * MIB
    assert ad._has_mid_dit_vmm_headroom_for_ar({"ctx_id": "new_img", "image_paths": ["a.png"]}, enclosing_ctx_id="dit_0") is False
    ad._active_ctx_pins.pop("idle_think", None)
    ad._ctx_store.pop("idle_think", None)

    # Real `VmmNaiveCache` `@property mapped_bytes` (112 MiB physical pages despite tiny 10-token logical_bytes)
    # and exact per-region swapped demand (56 non-shared regions with 512 KiB each -> 112 MiB restore, NOT 56 MiB),
    # plus `prepare_for_dit=True` with `pending_vae_only_paths` -> >= 784 MiB!
    from morphserve.vmm import VmmNaiveCache

    class _PropAndRegionVmm:
        allow_overflow = False

        def kv_session_create(self) -> int:
            return 19

        def kv_session_destroy(self, sid: int) -> None:
            pass

        def kv_session_touch(self, sid: int) -> None:
            pass

        def kv_region_is_swapped(self, rid: int) -> bool:
            return rid >= 100

        def kv_region_mapped_bytes(self, rid: int) -> int:
            return 0 if rid >= 100 else (2 * MIB)

        def kv_region_swapped_bytes(self, rid: int) -> int:
            return (512 * 1024) if rid >= 100 else 0

        def stats_dict(self) -> dict[str, int]:
            return {"kv_dit_headroom_bytes": 288 * MIB, "min_granularity_bytes": 2 * MIB}

    prop_vmm = _PropAndRegionVmm()
    real_idle = VmmNaiveCache(num_layers=28, vmm=prop_vmm)
    real_swapped_56 = VmmNaiveCache(num_layers=28, vmm=prop_vmm)
    for lidx in range(28):
        real_idle._region_ids[("k", lidx)] = lidx
        real_idle._region_ids[("v", lidx)] = 28 + lidx
        real_idle._lengths[("k", lidx)] = 10
        real_idle._lengths[("v", lidx)] = 10
        real_swapped_56._region_ids[("k", lidx)] = 100 + lidx
        real_swapped_56._region_ids[("v", lidx)] = 128 + lidx
    real_idle._is_thinking = True
    real_swapped_56._swapped_flag = True
    prev_vmm = ad.vmm
    ad.vmm = prop_vmm
    ad._ctx_store["real_idle_vmm"] = BagelSessionContext({"kv_lens": [10], "ropes": [10], "past_key_values": real_idle})
    ad._ctx_store["real_swapped_56"] = BagelSessionContext(
        {"kv_lens": [512], "ropes": [512], "past_key_values": real_swapped_56},
        pending_vae_only_paths=["prev_src.png"],
    )
    assert real_idle.mapped_bytes == 112 * MIB
    assert ad._available_mid_dit_vmm_bytes(enclosing_ctx_id="dit_0", ar_ctx_id="new_img") == (288 + 56 + 112) * MIB
    assert ad._estimate_preempt_ar_vmm_demand_bytes({"ctx_id": "real_swapped_56", "prompt": "hi"}) == (112 + 112) * MIB
    assert (
        ad._estimate_preempt_ar_vmm_demand_bytes({"ctx_id": "real_swapped_56", "prompt": "edit", "prepare_for_dit": True})
        == (112 + 672 + 112) * MIB
    )
    ad._ctx_store.pop("real_idle_vmm", None)
    ad._ctx_store.pop("real_swapped_56", None)
    real_idle.close()
    real_swapped_56.close()
    ad.vmm = prev_vmm

    # When `dit_0` reaches 1,344 MiB (only 64 MiB left), even light text AR (112 MiB) MUST defer!
    ad.vmm.dit_headroom_b = 64 * MIB
    assert ad._has_mid_dit_vmm_headroom_for_ar({"ctx_id": "ar_light", "prompt": "hi"}, enclosing_ctx_id="dit_0") is False

    # Unconstrained 40 GB (`allow_vmm_overflow=True`, `_quota_constrained=False`): gate passes freely.
    ad.policy = EnginePolicyConfig.from_preset("morphserve", num_gpus=1, allow_vmm_overflow=True)
    ad._quota_constrained = False
    ad.vmm.allow_overflow = True
    assert ad._has_mid_dit_vmm_headroom_for_ar({"ctx_id": "new_img", "image_paths": ["a.png"]}, enclosing_ctx_id="dit_0") is True

    # --- Part B: `_pin_ctx_id` & real `VmmNaiveCache.mark_active`/`swap_in_async` atomic rollback on VmmOutOfMemoryError ---
    fail_cache = _MockVmmCache(swapped_b=672 * MIB, swapped=True, fail_mark_active=True)
    ad._ctx_store["ar_fail_pin"] = BagelSessionContext({"kv_lens": [100], "ropes": [100], "past_key_values": fail_cache})
    with pytest.raises(VmmOutOfMemoryError):
        ad._pin_ctx_id("ar_fail_pin")
    assert ad._active_ctx_pins.get("ar_fail_pin", 0) == 0
    assert fail_cache.is_pinned_active is False
    assert fail_cache.mark_thinking_calls == 1

    vmm_rb_events: list[tuple[str, Any]] = []

    class _FailActiveRealVmm:
        def __init__(self) -> None:
            self.swapped = {0: False, 1: True}  # region 0 resident, region 1 swapped
            self.evictable = {0: True, 1: False}

        def kv_session_create(self) -> int:
            return 7

        def kv_session_touch(self, sid: int) -> None:
            pass

        def kv_region_is_swapped(self, rid: int) -> bool:
            return bool(self.swapped.get(rid, True))

        def kv_session_mark_active(self, sid: int, stream_ptr: int = 0) -> None:
            # Mirrors C++ `TriPoolVMM::kv_session_mark_active`: clears `reg.evictable` on all regions before OOM!
            for r in self.evictable:
                self.evictable[r] = False
            vmm_rb_events.append(("mark_active", sid))
            raise VmmOutOfMemoryError("TriPool cap on mark_active")

        def kv_session_mark_thinking(self, sid: int, rids: list[int], vbytes: list[int], *, trigger_watermark: bool = True, stream_ptr: int = 0) -> int:
            vmm_rb_events.append(("mark_thinking", (sid, list(rids), list(vbytes), trigger_watermark)))
            for r in rids:
                self.evictable[r] = True
            return 0

        def flush_kv_swaps(self) -> None:
            vmm_rb_events.append(("flush", True))

        def kv_session_destroy(self, sid: int) -> None:
            pass

    rb_vmm = _FailActiveRealVmm()
    real_pkv = VmmNaiveCache(num_layers=1, vmm=rb_vmm)
    real_pkv._region_ids = {("k", 0): 0, ("v", 0): 1}
    real_pkv._lengths = {("k", 0): 128, ("v", 0): 128}
    real_pkv._row_bytes = {("k", 0): 1024, ("v", 0): 1024}
    real_pkv._is_thinking = True
    real_pkv._is_pinned_active = False
    real_pkv._c_evictable = True
    real_pkv._swapped_flag = True
    with pytest.raises(VmmOutOfMemoryError):
        real_pkv.mark_active()
    assert real_pkv.is_pinned_active is False
    assert real_pkv.is_thinking is True
    assert real_pkv._c_evictable is True
    assert real_pkv._swapped_flag is True
    assert rb_vmm.evictable[0] is True  # Resident region 0 MUST stay evictable!
    # `flush` MUST happen BEFORE `mark_thinking` so rolled-back regions finish unmapping first!
    assert vmm_rb_events == [
        ("mark_active", 7),
        ("flush", True),
        ("mark_thinking", (7, [0], [128 * 1024], False)),
    ]
    # Verify `swap_in_async()` uses the same atomic rollback on `VmmOutOfMemoryError`.
    vmm_rb_events.clear()
    with pytest.raises(VmmOutOfMemoryError):
        real_pkv.swap_in_async()
    assert real_pkv.is_pinned_active is False
    assert real_pkv.is_thinking is True
    assert rb_vmm.evictable[0] is True
    assert vmm_rb_events == [
        ("mark_active", 7),
        ("flush", True),
        ("mark_thinking", (7, [0], [128 * 1024], False)),
    ]
    real_pkv.close()

    # --- Part C: End-to-end `generate_dit` preemption gate + defense-in-depth VmmOutOfMemoryError deferral ---
    class _FakeGenBagel:
        def __init__(self, on_gen: Any) -> None:
            self._on_gen = on_gen
            self.language_model = type(
                "_LM",
                (),
                {"model": type("_M", (), {"layers": [object(), object()]})(), "lm_head": None},
            )()

        def forward_cache_update_text(self, pkv, **kw):
            if kw.get("fail_vmm_oom"):
                pkv.key_cache[0] = torch.cat([pkv.key_cache[0], torch.ones((4, 1, 2))], dim=0)
                raise VmmOutOfMemoryError("ms_vmm_kv_region_ensure: TriPool cap during prefill")
            return pkv

        def prepare_prompts(self, curr_kvlens, curr_rope, prompts, tokenizer, new_token_ids):
            return {
                "packed_text_ids": torch.tensor([1, 2]),
                "fail_vmm_oom": any("TRIGGER_PREP_OOM" in p for p in prompts),
            }, [curr_kvlens[0] + 2], [curr_rope[0] + 2]

        def prepare_start_tokens(self, kv_lens, ropes, new_token_ids):
            return {
                "packed_start_tokens": torch.tensor([7], dtype=torch.long),
                "packed_query_position_ids": torch.tensor([kv_lens[0]], dtype=torch.long),
            }

        def generate_image(self, **_kw):
            self._on_gen()
            return (torch.zeros((1, 1, 4, 4)),)

    class _FakeGenPipe:
        def __init__(self, on_gen: Any) -> None:
            self.bagel = _FakeGenBagel(on_gen)
            self.vae = None
            self.scheduler = None
            self.scheduler_kwargs: dict[str, Any] = {}
            self.new_token_ids = {"eos_token_id": 99}
            self.tokenizer = type("_Tok", (), {"decode": lambda self, ids: "ok"})()

        def _forward_single(self, _req, sampling, prepare_only=True):
            gp = type(
                "_GP",
                (),
                {
                    "num_timesteps": 1,
                    "timestep_shift": 3.0,
                    "cfg_text_scale": 1.0,
                    "cfg_img_scale": 1.0,
                    "cfg_interval": [0.4, 1.0],
                    "cfg_renorm_min": 0.0,
                    "cfg_renorm_type": "global",
                },
            )()
            return {
                "gen_params": gp,
                "image_shape": (512, 512),
                "gen_context": {"past_key_values": sampling.past_key_values},
                "cfg_text_context": {"past_key_values": None},
                "cfg_img_context": {"past_key_values": None},
                "generation_input": {},
                "cfg_text_packed_position_ids": None,
                "cfg_img_packed_position_ids": None,
            }

        def _decode_image_from_latent(self, *_a, **_kw):
            return None

    class _FakeInterceptor:
        def generation_session(self, **_kw):
            return nullcontext()

    captured_sessions: list[PreemptionSession] = []
    pol_e2e = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=1,
        allow_vmm_overflow=False,
        gpu_memory_quota_mib=34816.0,
        use_idle_kv_swap=True,
        use_module3_cow_loopback=False,
        preemption_mode="layer_chunk",
    )
    ad_e2e = BagelCPTGAdapter.__new__(BagelCPTGAdapter)
    ad_e2e.policy = pol_e2e
    ad_e2e.rank = 0
    ad_e2e.role = "hybrid"
    ad_e2e.device = torch.device("cpu")
    ad_e2e.num_expert_layers = 2
    ad_e2e._naive_cache_cls = _FallbackNaiveCache
    ad_e2e.vmm = _MockStrictVmm(dit_headroom_b=256 * MIB)
    ad_e2e.pager = None
    ad_e2e.pacer = None
    ad_e2e.naive_offloader = None
    ad_e2e._naive_offload_held_ctx_ids = set()
    ad_e2e._quota_constrained = True
    ad_e2e._ctx_lock = threading.RLock()
    ad_e2e._active_ctx_pins = {}
    ad_e2e._ctx_last_used_s = {}
    ad_e2e._pending_h2d_weight_ms = {}
    ad_e2e._pending_vae_encode_ms = {}
    ad_e2e._pending_loaded_layers = {}
    ad_e2e._pending_h2d_weight_bytes = {}
    ad_e2e._calibrated_layer_ms_by_hw = {}
    ad_e2e._calibrated_ar_step_ms = 20.0
    ad_e2e._max_pytorch_reserved_mib = 0.0
    ad_e2e._max_reserved_mib = 0.0
    ad_e2e.interceptor = _FakeInterceptor()
    ad_e2e._update_hwm = lambda: None  # type: ignore[method-assign]
    ad_e2e.resident_alpha = lambda: 1.0  # type: ignore[method-assign]
    ad_e2e.reported_kv_free_bytes = lambda: 256 * MIB  # type: ignore[method-assign]
    ad_e2e.available_kv_bytes = lambda **kw: 256 * MIB  # type: ignore[method-assign]
    ad_e2e.evict_idle_kv_to_host = lambda *a, **kw: 0  # type: ignore[method-assign]
    ad_e2e._ensure_cuda_driver_headroom_for_dit = lambda *a, **kw: 0  # type: ignore[method-assign]

    fast_ar_oom_pkv = _MockVmmCache(mapped_b=56 * MIB, seq_len=8)
    fast_ar_oom_pkv.fail_fast_ar_vmm_oom = True  # type: ignore[attr-defined]
    ad_e2e._ctx_store = {
        "dit_0": BagelSessionContext({"kv_lens": [16], "ropes": [16], "past_key_values": _MockVmmCache(mapped_b=1120 * MIB)}),
        "ar_oom_once": BagelSessionContext(
            {"kv_lens": [8], "ropes": [8], "past_key_values": _MockVmmCache(mapped_b=56 * MIB, fail_mark_active=True)}
        ),
        "ar_oom_exhausted": BagelSessionContext(
            {"kv_lens": [8], "ropes": [8], "past_key_values": _MockVmmCache(mapped_b=56 * MIB, fail_mark_active=True)}
        ),
        "ar_prep_oom": BagelSessionContext(
            {"kv_lens": [8], "ropes": [8], "past_key_values": _MockVmmCache(mapped_b=56 * MIB, seq_len=8)}
        ),
        "ar_fast_ar_oom": BagelSessionContext(
            {"kv_lens": [8], "ropes": [8], "past_key_values": fast_ar_oom_pkv}
        ),
        "ar_light_ok": BagelSessionContext(
            {"kv_lens": [8], "ropes": [8], "past_key_values": _MockVmmCache(mapped_b=56 * MIB, seq_len=8)}
        ),
    }

    def _on_gen_step() -> None:
        assert ad_e2e.sched is not None
        ad_e2e.sched.admit_due_arrivals(ad_e2e.sched.begin_session_clock())
        if ad_e2e.sched.external_arrival_poll is not None:
            owner = getattr(ad_e2e.sched.external_arrival_poll, "__self__", None)
            if isinstance(owner, PreemptionSession):
                captured_sessions.append(owner)

    ad_e2e.pipeline = _FakeGenPipe(_on_gen_step)

    def _step_exec(task: Any) -> None:
        task.generated_token_ids.append(99)
        task.finished = True

    ad_e2e.sched = UnifiedPreemptiveScheduler(ad_e2e.pipeline, mode="layer_chunk", step_executor=_step_exec)

    # Queue AR commands mid-DiT (with `dit_slo_intact=False`!):
    #  1. `cmd_img_gate`: image AR (784 MiB > 256 MiB) -> rejected proactively by `_can_admit_preempt_cmd`!
    #  2. `cmd_oom_defer`: resident AR (112 MiB <= 256 MiB) whose `mark_active` throws `VmmOutOfMemoryError` ->
    #     defense-in-depth rolls back pins and defers to `rejected_cmds` with `_preempt_oom_defer_count=1` (0 OOM ACKs)!
    #  3. `cmd_prep_oom`: `prepare_turn` throws `VmmOutOfMemoryError` -> `atomic_kv_update` rolls back & defers!
    #  4. `cmd_fast_ar_oom`: `prepare_turn(..., prepare_for_dit=True)` succeeds creating CFG branches, then
    #     `_try_enable_fast_ar(..., raise_on_vmm_oom=True)` throws `VmmOutOfMemoryError` -> rolls back KV & drops CFG branches & defers!
    #  5. `cmd_oom_outside` & `cmd_oom_capped`: infinite-loop guards abort with `status="oom"`.
    #  6. `cmd_late_not_polled`: stays in second poll batch and MUST NOT be polled during `drain()` under strict quota!
    cmd_img_gate = {"cmd_id": "cmd_img_gate", "ctx_id": "new_img", "prompt": "describe", "image_paths": ["x.png"]}
    cmd_oom_defer = {"cmd_id": "cmd_oom_defer", "ctx_id": "ar_oom_once", "prompt": "hi", "max_ar_tokens": 1}
    cmd_prep_oom = {"cmd_id": "cmd_prep_oom", "ctx_id": "ar_prep_oom", "prompt": "TRIGGER_PREP_OOM", "max_ar_tokens": 1}
    cmd_fast_ar_oom = {
        "cmd_id": "cmd_fast_ar_oom",
        "ctx_id": "ar_fast_ar_oom",
        "prompt": "cot",
        "prepare_for_dit": True,
        "max_ar_tokens": 4,
    }
    cmd_light_ok = {"cmd_id": "cmd_light_ok", "ctx_id": "ar_light_ok", "prompt": "hello", "max_ar_tokens": 1}
    cmd_oom_outside = {
        "cmd_id": "cmd_oom_outside",
        "ctx_id": "ar_oom_once",
        "prompt": "hi",
        "max_ar_tokens": 1,
        "_oom_failed_outside_dit": True,
    }
    cmd_oom_capped = {
        "cmd_id": "cmd_oom_capped",
        "ctx_id": "ar_oom_exhausted",
        "prompt": "hi",
        "max_ar_tokens": 1,
        "_preempt_oom_defer_count": 2,
    }
    cmd_late_not_polled = {"cmd_id": "cmd_late_not_polled", "ctx_id": "new_late", "prompt": "late", "image_paths": ["z.png"]}
    polled_batches = [
        [cmd_img_gate, cmd_oom_defer, cmd_prep_oom, cmd_fast_ar_oom, cmd_light_ok, cmd_oom_outside, cmd_oom_capped],
        [cmd_late_not_polled],
    ]
    acks: list[dict[str, Any]] = []

    dit_out = ad_e2e.generate_dit(
        "dit_0",
        {"ctx_id": "dit_0", "prompt": "draw", "height": 512, "width": 512, "dit_steps": 1, "seed": 7, "dit_slo_intact": False},
        poll_preempt_cmds=lambda: polled_batches.pop(0) if polled_batches else [],
        emit_preempt_ack=acks.append,
    )
    assert dit_out["status"] == "ok"
    assert len(captured_sessions) == 1
    assert [c["cmd_id"] for c in captured_sessions[0].rejected_cmds] == [
        "cmd_img_gate",
        "cmd_oom_defer",
        "cmd_prep_oom",
        "cmd_fast_ar_oom",
    ]
    assert "_preempt_oom_defer_count" not in cmd_oom_defer
    assert "_preempt_oom_defer_count" not in cmd_prep_oom
    assert "_preempt_oom_defer_count" not in cmd_fast_ar_oom
    assert captured_sessions[0].admitter.oom_defer_count(cmd_oom_defer) == 1
    assert captured_sessions[0].admitter.oom_defer_count(cmd_prep_oom) == 1
    assert captured_sessions[0].admitter.oom_defer_count(cmd_fast_ar_oom) == 1
    # Verify `cmd_late_not_polled` was NOT polled during `drain()` under strict VMM quota!
    assert len(polled_batches) == 1 and polled_batches[0][0]["cmd_id"] == "cmd_late_not_polled"
    # Verify `atomic_kv_update` rolled back `ar_prep_oom` cleanly to its original 8 tokens!
    assert int(ad_e2e._ctx_store["ar_prep_oom"].main_ctx["past_key_values"].key_cache[0].shape[0]) == 8
    assert ad_e2e._ctx_store["ar_prep_oom"].main_ctx["kv_lens"] == [8]
    # Verify `_admit_preempt_cmd` rolled back `ar_fast_ar_oom` KV AND dropped its temporary CFG branches!
    assert ad_e2e._ctx_store["ar_fast_ar_oom"].main_ctx["kv_lens"] == [8]
    assert ad_e2e._ctx_store["ar_fast_ar_oom"].cfg_text_ctx is None
    assert ad_e2e._ctx_store["ar_fast_ar_oom"].cfg_img_ctx is None
    # Check ACKs: light text AR succeeded mid-DiT; only outside-failed and capped commands aborted; deferred cmds emitted 0 OOM ACKs!
    ack_by_id = {a["cmd_id"]: a["status"] for a in acks}
    assert ack_by_id == {
        "cmd_light_ok": "ok",
        "cmd_oom_outside": "oom",
        "cmd_oom_capped": "oom",
    }
    assert ad_e2e._active_ctx_pins.get("ar_oom_once", 0) == 0
    assert ad_e2e._active_ctx_pins.get("ar_prep_oom", 0) == 0
    assert ad_e2e._active_ctx_pins.get("ar_fast_ar_oom", 0) == 0
    assert ad_e2e._active_ctx_pins.get("ar_light_ok", 0) == 0
    assert ad_e2e._active_ctx_pins.get("ar_oom_exhausted", 0) == 0


def test_bagel_reset_for_new_suite_coalesces_carved_super_handles_and_resets_vmm_counters(
    tmp_path: Path,
) -> None:
    """Verify `BagelCPTGAdapter.reset_for_new_suite()` prevents cross-QPS contamination:
    1. Releases lingering contexts, flushes swaps, unmaps fine-bundled experts, and coalesces ALL
       carved super-handles back to clean super handles before restoring initial `alpha`.
    2. Resets BOTH C++ TriPool-VMM cumulative counters (`super_to_fine_carves`, `kv_swap_outs_total`,
       `expert_auto_evictions_*`, `expert_manual_evictions`, `fine_to_super_bundles`, `overflow_creates`)
       AND Python swap/recompute counters to exact 0 for the next QPS point."""
    import numpy as np
    torch = pytest.importorskip("torch")
    from morphserve.models.bagel_adapter import BagelSessionContext, MIB
    from morphserve.vmm import LayerExpertPager, LayerPackPlan, NumaMemfdMirror, ParamSlice, TriPoolVMM, VmmNaiveCache

    vmm = TriPoolVMM(
        device=0,
        super_pool_mib=16,   # 2 x 8 MiB super handles
        fine_kv_pool_mib=4,  # 2 x 2 MiB fine pages
        super_handle_mib=8,
        transient_va_gib=1,
        kv_va_gib=1,
        allow_overflow=False,
        simulated=True,
        materialize_va_bytes=True,
        kv_swap_high_watermark=0.85,
        kv_swap_low_watermark=0.65,
        kv_swap_min_idle_s=0.0,
        init_torch_cuda=False,
    )
    plans = [
        LayerPackPlan(
            layer_idx=lid,
            used_bytes=4096,
            params=[ParamSlice(name=f"w{lid}", offset=0, nbytes=4096, shape=(1024,), dtype_str="float32")],
        )
        for lid in range(2)
    ]
    spec = ExpertPartitionSpec(
        name="bagel_reset_suite_exp",
        plans=plans,
        layer_stride_bytes=8 * MIB,
        hook_modules=[],
        vae_module=None,
        install_module_hooks=False,
        vae_encode_restore="none",
    )
    pager = LayerExpertPager(spec, numa_node=0)
    mirror = NumaMemfdMirror.create(nbytes=16 * MIB, numa_node=0, name="bagel_reset_suite_mirror")
    pipe, cache_cls = _build_bagel_stub(torch, num_layers=2, hidden=8)
    pol = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=1,
        use_tripool_vmm=False,
        use_expert_pager=False,
        preemption_mode="non_preemptive",
        initial_alphas={0: 1.0},
    )
    ad = BagelCPTGAdapter(
        rank=0,
        policy=pol,
        bench_root=tmp_path,
        pipeline=pipe,
        naive_cache_cls=cache_cls,
        device=torch.device("cpu"),
    )
    try:
        pager.attach_mirror(mirror, owns_mirror=True)
        pager.bind_vmm(vmm, initial_alpha=1.0)
        ad.vmm = vmm
        ad.pager = pager
        ad._initial_bound_alpha = 1.0

        # Suite 1: allocate 2 x 4 MiB KV caches (8 MiB > 4 MiB fine pool -> forces expert auto-eviction
        # + super->fine carving!), swap one cache out, release the other, and reload experts onto fine bundles!
        c1 = VmmNaiveCache(num_layers=1, vmm=vmm, max_seq_len=128, max_row_bytes=65536)
        c2 = VmmNaiveCache(num_layers=1, vmm=vmm, max_seq_len=128, max_row_bytes=65536)
        k_blk = np.ones((32, 128, 128), dtype=np.float32)  # 2 MiB
        v_blk = np.ones((32, 128, 128), dtype=np.float32)  # 2 MiB
        c1.append_kv(0, k_blk, v_blk)
        c2.append_kv(0, k_blk, v_blk)
        c1.swap_out_async()
        vmm.flush_kv_swaps()
        c2.close()
        # Reload evicted expert layer -> must bundle carved fine pages into a SuperSlot (`expert_fine_bundles_current >= 1`)!
        pager.set_residency_alpha(1.0)
        ad._ctx_store["leaked_suite1_ctx"] = BagelSessionContext({"kv_lens": [32], "ropes": [32], "past_key_values": c1})
        ad._kv_host_swap_outs = 7
        ad._kv_host_swap_ins = 3
        ad._kv_recompute_evictions = 2

        st_dirty = ad.memory_and_vmm_stats()
        v_dirty = st_dirty["vmm_stats"]
        assert v_dirty["super_to_fine_carves"] >= 1
        assert v_dirty["expert_auto_evictions_for_kv"] >= 1
        assert v_dirty["kv_swap_outs_total"] >= 1
        assert v_dirty["super_pool_total_handles"] < 2
        assert v_dirty["expert_fine_bundles_current"] >= 1
        assert st_dirty["kv_host_swap_outs"] >= 8

        # Cross-QPS boundary: `reset_for_new_suite()` MUST coalesce ALL carved super-handles back,
        # restore `alpha == 1.0` on clean super handles, and zero EVERY cumulative counter!
        alpha_after = ad.reset_for_new_suite()
        assert alpha_after == pytest.approx(1.0)
        assert len(ad._ctx_store) == 0

        st_clean = ad.memory_and_vmm_stats()
        v_clean = st_clean["vmm_stats"]
        assert v_clean["super_pool_total_handles"] == 2
        assert v_clean["fine_pool_total_pages"] == 2
        assert v_clean["expert_fine_bundles_current"] == 0
        assert v_clean["expert_resident_layers_total"] == 2
        assert v_clean["super_to_fine_carves"] == 0
        assert v_clean["fine_to_super_bundles"] == 0
        assert v_clean["expert_auto_evictions_for_kv"] == 0
        assert v_clean["expert_auto_evictions_for_transient"] == 0
        assert v_clean["expert_manual_evictions"] == 0
        assert v_clean["overflow_creates"] == 0
        assert v_clean["kv_swap_outs_total"] == 0
        assert v_clean["kv_swap_ins_total"] == 0
        assert st_clean["kv_host_swap_outs"] == 0
        assert st_clean["kv_host_swap_ins"] == 0
        assert st_clean["kv_recompute_evictions"] == 0
    finally:
        ad.vmm = None
        ad.pager = None
        pager.close()
        vmm.shutdown()
        ad.close()


def test_bagel_40gb_tpot_and_swap_fixes_preempt_heavy_defrag_and_no_premature_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Item 4 (`diag-m1v4` 40 GB `q=0.40` AR TPOT & swap regression fixes):
    1. `_is_heavy_preempt_cmd` allows tiny `<= 128 MiB` swapped text turns when `has_live_ar == False`,
       while still classifying ANY swapped context as heavy when `has_live_ar == True` (protecting active AR TPOT)
       and classifying `> 128 MiB` swapped or recompute-dropped contexts as heavy regardless of `has_live_ar`.
    2. Unconstrained 40 GB VMM skips premature Python swaps in `_ensure_ctx_resident` (both resident & native
       VMM-swapped) / `_prepare_turn_inner` and only evicts exact deficit (`est_b - avail_dit`, no 512 MiB
       phantom pad) in `prepare_stream_recv` / `unpack_state`.
    3. Phase-2 1024px `generate_dit` runs pre-`vae.decode` `torch.cuda.empty_cache()` whenever `free_drv < 5,632 MiB`
       (including `4,096 MiB`) and `unused_pt >= 384 MiB` (catching multi-1 GiB `vae.decode` `CUDACachingAllocator`
       OOM syncs), and skips when `free_drv >= 5,632 MiB` or `unused_pt < 384 MiB`.
    4. `VmmNaiveCache.close()` and `truncate(0)` free all regions via ONE `kv_regions_free_batch` call."""
    from contextlib import nullcontext
    torch = pytest.importorskip("torch")
    from morphserve.models.bagel_adapter import BagelSessionContext, MIB, _FallbackNaiveCache
    from morphserve.vmm import VmmNaiveCache
    from morphserve.worker import PreemptionSession, UnifiedPreemptiveScheduler

    # --- 1. Unconstrained 40 GB VMM: no premature Python swaps in `_ensure_ctx_resident` / `_prepare_turn_inner`,
    #        and exact-deficit only in `prepare_stream_recv` (no 512 MiB phantom pad)! ---
    evict_calls: list[dict[str, Any]] = []
    pipe, cache_cls = _build_bagel_stub(torch, num_layers=2, hidden=8)
    pol40 = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=8,
        use_tripool_vmm=False,
        use_expert_pager=False,
        use_idle_kv_swap=True,
        preemption_mode="non_preemptive",
    )
    ad = BagelCPTGAdapter(
        rank=0,
        policy=pol40,
        bench_root=tmp_path,
        pipeline=pipe,
        naive_cache_cls=cache_cls,
        device=torch.device("cpu"),
    )
    try:
        ad.vmm = SimpleNamespace(stats_dict=lambda: {}, allow_overflow=True)
        ad.pager = SimpleNamespace(
            num_layers=28,
            layer_stride_bytes=448 * MIB,
            total_mirror_bytes=12544 * MIB,
            resident_alpha=lambda: 1.0,
        )
        ad._quota_constrained = False
        ad._main_cache_factory = lambda: cache_cls  # type: ignore[method-assign]
        ad.available_kv_bytes = lambda *, for_dit=False: 400 * MIB  # type: ignore[method-assign]

        def _rec_evict(
            target_b: int,
            exclude_ctx_ids: Any = (),
            *,
            for_dit: bool = False,
            reclaim_delta_bytes: int | None = None,
        ) -> int:
            evict_calls.append(
                {
                    "target_b": int(target_b),
                    "for_dit": bool(for_dit),
                    "reclaim_delta_bytes": reclaim_delta_bytes,
                }
            )
            return int(reclaim_delta_bytes or target_b)

        ad.evict_idle_kv_to_host = _rec_evict  # type: ignore[method-assign]

        # `_prepare_turn_inner` (new session) and `_ensure_ctx_resident` (both resident & native VMM-swapped)
        # with 400 MiB free MUST NOT trigger premature Python swaps on unconstrained 40 GB VMM!
        ad.prepare_turn("s_new", {"prompt": "hello world", "prepare_for_dit": False})
        ad._ensure_ctx_resident("s_new", extra_needed_bytes=320 * MIB)
        assert evict_calls == []

        class _NativeSwappedStubCache(_FallbackNaiveCache):
            def __init__(self, n_layers: int) -> None:
                super().__init__(n_layers)
                self._swapped = True

            @property
            def is_swapped(self) -> bool:
                return self._swapped

            def logical_bytes(self) -> int:
                return 800 * MIB

            def ensure_resident(self) -> int:
                self._swapped = False
                return 800 * MIB

        ad._ctx_store["s_native_swapped"] = BagelSessionContext(
            {"kv_lens": [16], "ropes": [16], "past_key_values": _NativeSwappedStubCache(2)}
        )
        ad._ensure_ctx_resident("s_native_swapped", extra_needed_bytes=320 * MIB)
        assert evict_calls == []
        assert ad._ctx_store["s_native_swapped"].is_swapped is False

        # `prepare_stream_recv` with `est_b = 350 MiB <= 400 MiB` MUST NOT swap (previously swapped at `350 + 512 = 862 MiB`!).
        empty_sec = {
            "main": {
                "meta": {"num_layers": 2, "kv_lens": [0], "ropes": [0], "total_bytes": 0, "layers": [None, None]},
                "offset": 0,
                "nbytes": 0,
            }
        }
        meta_fit = {"logical_bytes": 350 * MIB, "total_bytes": 0, "sections": empty_sec, "image_sections": {}}
        part_fit, _ = ad.prepare_stream_recv("rx_fit", meta_fit)
        ad.abort_stream_recv("rx_fit", part_fit)
        assert evict_calls == []

        # `prepare_stream_recv` with `est_b = 600 MiB > 400 MiB` evicts ONLY exact `200 MiB` deficit!
        meta_over = {"logical_bytes": 600 * MIB, "total_bytes": 0, "sections": empty_sec, "image_sections": {}}
        part_over, _ = ad.prepare_stream_recv("rx_over", meta_over)
        ad.abort_stream_recv("rx_over", part_over)
        assert len(evict_calls) == 1
        assert evict_calls[0]["for_dit"] is True
        assert evict_calls[0]["reclaim_delta_bytes"] == 200 * MIB

        # --- 2. `_is_heavy_preempt_cmd` allows tiny `<= 128 MiB` swapped text turns when `has_live_ar == False`,
        #        defers ALL swapped turns when `has_live_ar == True` or `swapped_bytes > 128 MiB`, AND Phase-2
        #        1024px `generate_dit` runs pre-`vae.decode` `empty_cache()` at `free_drv < 5,632 MiB` (incl. 4,096 MiB)
        #        with `unused_pt >= 384 MiB`! ---
        captured_sessions_heavy: list[PreemptionSession] = []
        empty_cache_calls: list[str] = []
        dit_phase = ["pre_dit"]

        class _SizedSwappedCache(_FallbackNaiveCache):
            def __init__(self, n_layers: int, sw_bytes: int) -> None:
                super().__init__(n_layers)
                self._sw_bytes = int(sw_bytes)

            @property
            def is_swapped(self) -> bool:
                return True

            @property
            def swapped_bytes(self) -> int:
                return self._sw_bytes

        ad.pager = None
        ad.policy = EnginePolicyConfig.from_preset(
            "morphserve",
            num_gpus=8,
            use_tripool_vmm=False,
            use_expert_pager=False,
            use_idle_kv_swap=False,
            use_scoped_vae=True,
            use_module3_cow_loopback=False,
            preemption_mode="layer_chunk",
        )
        ad.sched = UnifiedPreemptiveScheduler(pipe, mode="layer_chunk", step_executor=lambda t: setattr(t, "finished", True))
        ad._ctx_store["small_swapped"] = BagelSessionContext(
            {"kv_lens": [16], "ropes": [16], "past_key_values": _SizedSwappedCache(2, 64 * MIB)}
        )
        ad._ctx_store["boundary_swapped"] = BagelSessionContext(
            {"kv_lens": [16], "ropes": [16], "past_key_values": _SizedSwappedCache(2, 128 * MIB)}
        )
        ad._ctx_store["large_swapped"] = BagelSessionContext(
            {"kv_lens": [16], "ropes": [16], "past_key_values": _SizedSwappedCache(2, 256 * MIB)}
        )
        drop_sess = BagelSessionContext({"kv_lens": [16], "ropes": [16], "past_key_values": _FallbackNaiveCache(2)})
        drop_sess.is_dropped_for_recompute = True
        ad._ctx_store["dropped_recomp"] = drop_sess
        ad._ctx_store["hot_text"] = BagelSessionContext(
            {"kv_lens": [16], "ropes": [16], "past_key_values": _FallbackNaiveCache(2)}
        )
        ad._ctx_store["dit_1024"] = BagelSessionContext(
            {"kv_lens": [16], "ropes": [16], "past_key_values": _FallbackNaiveCache(2)}
        )

        orig_gen = pipe.bagel.generate_image

        def _capture_gen(**kw: Any):
            if ad.sched is not None and ad.sched.active_session is not None:
                captured_sessions_heavy.append(ad.sched.active_session)
            out = orig_gen(**kw)
            dit_phase[0] = "post_dit"
            return out

        pipe.bagel.generate_image = _capture_gen  # type: ignore[method-assign]
        ad._ensure_scoped_vae_vmm_headroom = lambda *a, **kw: 0  # type: ignore[method-assign]
        ad._ensure_cuda_driver_headroom_for_dit = lambda *a, **kw: 0  # type: ignore[method-assign]
        ad._update_hwm = lambda: None  # type: ignore[method-assign]
        ad.device = torch.device("cuda:0")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        # 4,096 MiB free_drv (< 5,632 MiB, >= old 2,560 MiB!) and 512 MiB unused_pt (>= 384 MiB) -> MUST trigger Phase-2 pre-VAE `empty_cache()`!
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (4096 * MIB, 40442 * MIB))
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: 15750 * MIB)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: (15750 + 512) * MIB)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.append(dit_phase[0]))
        monkeypatch.setattr(
            torch.cuda,
            "current_stream",
            lambda dev=None: type("_S", (), {"cuda_stream": 0, "synchronize": lambda self: None})(),
        )
        monkeypatch.setattr(
            torch.cuda,
            "Event",
            lambda enable_timing=True: type(
                "_Ev",
                (),
                {
                    "record": lambda self, s=None: None,
                    "synchronize": lambda self: None,
                    "elapsed_time": lambda self, o: 1.0,
                },
            )(),
        )
        monkeypatch.setattr(torch, "autocast", lambda **_kw: nullcontext())
        res_dit = ad.generate_dit(
            "dit_1024",
            {"ctx_id": "dit_1024", "prompt": "1024 test", "height": 1024, "width": 1024, "dit_steps": 1, "seed": 1},
            poll_preempt_cmds=lambda: [],
            emit_preempt_ack=lambda _a: None,
        )
        assert res_dit["status"] == "ok"
        assert empty_cache_calls == ["post_dit"]
        assert len(captured_sessions_heavy) == 1
        ps_heavy = captured_sessions_heavy[0]
        # `has_live_ar == False`: tiny <= 128 MiB swapped text turns are NOT heavy; > 128 MiB / recompute ARE heavy!
        assert ps_heavy.admitter.is_heavy({"ctx_id": "small_swapped", "prompt": "hi"}, has_live_ar=False) is False
        assert ps_heavy.admitter.is_heavy({"ctx_id": "boundary_swapped", "prompt": "hi"}, has_live_ar=False) is False
        assert ps_heavy.admitter.is_heavy({"ctx_id": "large_swapped", "prompt": "hi"}, has_live_ar=False) is True
        assert ps_heavy.admitter.is_heavy({"ctx_id": "dropped_recomp", "prompt": "hi"}, has_live_ar=False) is True
        assert ps_heavy.admitter.is_heavy({"ctx_id": "hot_text", "prompt": "hi"}, has_live_ar=False) is False
        assert ps_heavy.admitter.is_heavy({"ctx_id": "hot_text", "prompt": "hi", "image_paths": ["a.png"]}, has_live_ar=False) is True
        # `has_live_ar == True` (both active AR and same-wave admission): even tiny 64 MiB swapped context IS heavy!
        assert ps_heavy.admitter.is_heavy({"ctx_id": "small_swapped", "prompt": "hi"}, has_live_ar=True) is True
        assert ps_heavy.admitter.is_heavy({"ctx_id": "hot_text", "prompt": "hi"}, has_live_ar=True) is False
        # Sub-layer trigger parity: `BagelArTurnAdmitter.has_pending_commands()` MUST return False!
        assert ps_heavy.admitter.has_pending_commands() is False

        # Negative boundary 1: `unused_pt = 256 MiB < 384 MiB` at `free_drv = 4,096 MiB` MUST NOT trigger.
        empty_cache_calls.clear()
        dit_phase[0] = "pre_dit"
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: (15750 + 256) * MIB)
        res_dit_low_u = ad.generate_dit(
            "dit_1024",
            {"ctx_id": "dit_1024", "prompt": "1024 test", "height": 1024, "width": 1024, "dit_steps": 1, "seed": 2},
            poll_preempt_cmds=lambda: [],
            emit_preempt_ack=lambda _a: None,
        )
        assert res_dit_low_u["status"] == "ok"
        assert empty_cache_calls == []

        # Negative boundary 2: `free_drv = 5,700 MiB >= 5,632 MiB` with `unused_pt = 512 MiB` MUST NOT trigger.
        empty_cache_calls.clear()
        dit_phase[0] = "pre_dit"
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (5700 * MIB, 40442 * MIB))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: (15750 + 512) * MIB)
        res_dit2 = ad.generate_dit(
            "dit_1024",
            {"ctx_id": "dit_1024", "prompt": "1024 test", "height": 1024, "width": 1024, "dit_steps": 1, "seed": 3},
            poll_preempt_cmds=lambda: [],
            emit_preempt_ack=lambda _a: None,
        )
        assert res_dit2["status"] == "ok"
        assert empty_cache_calls == []
    finally:
        ad.device = torch.device("cpu")
        ad.vmm = None
        ad.pager = None
        ad.close()

    # --- 3. `VmmNaiveCache.truncate(0)` and `close()` use ONE `kv_regions_free_batch` call ---
    batch_calls: list[list[int]] = []
    single_calls: list[int] = []

    class _BatchSpyVmm:
        is_simulated = True

        def kv_session_create(self) -> int:
            return 1

        def kv_session_destroy(self, _sid: int) -> None:
            pass

        def kv_regions_free_batch(self, rids: list[int], stream_ptr: int = 0) -> None:
            batch_calls.append(sorted(int(r) for r in rids))

        def kv_region_free(self, rid: int, stream_ptr: int = 0) -> None:
            single_calls.append(int(rid))

    spy_vmm = _BatchSpyVmm()
    c_trunc = VmmNaiveCache(num_layers=4, vmm=spy_vmm)
    for lidx in range(4):
        c_trunc._region_ids[("k", lidx)] = lidx
        c_trunc._region_ids[("v", lidx)] = 4 + lidx
    c_trunc.truncate(0)
    assert batch_calls == [[0, 1, 2, 3, 4, 5, 6, 7]]
    assert single_calls == []
    c_trunc.close()

    batch_calls.clear()
    c_close = VmmNaiveCache(num_layers=4, vmm=spy_vmm)
    for lidx in range(4):
        c_close._region_ids[("k", lidx)] = 10 + lidx
        c_close._region_ids[("v", lidx)] = 20 + lidx
    c_close.close()
    assert batch_calls == [[10, 11, 12, 13, 20, 21, 22, 23]]
    assert single_calls == []


def test_osdi27_r1_quota35g_reset_suite_stats_and_batch_free_pure_python() -> None:
    """Pure-Python (no torch, no .so) verification for Items 1, 3, and 4:
    1. `TriPoolVMM.reset_suite_stats()` both via native C symbol AND fallback delta-baseline subtraction.
    2. `bagel_quota_cuda_reserve_mib` and `WorkerBudgetPlanner.compute_bagel_quota_overrides` at 32..35 GiB.
    3. `VmmNaiveCache.truncate(0)` and `close()` calling `kv_regions_free_batch` once."""
    import ctypes
    from morphserve._core import UnifiedVmmStatsC
    from morphserve.engine.config import WorkerBudgetPlanner, bagel_quota_cuda_reserve_mib
    import morphserve.vmm.tripool as tripool_mod
    from morphserve.vmm.kv_cache import VmmNaiveCache

    # 1. `bagel_quota_cuda_reserve_mib` & 35.0 GiB BAGEL quota planner math
    assert bagel_quota_cuda_reserve_mib(1, use_tripool_vmm=True) == 1216.0
    assert bagel_quota_cuda_reserve_mib(1, use_tripool_vmm=False) == 1152.0
    assert bagel_quota_cuda_reserve_mib(8, use_tripool_vmm=True) == 1408.0
    assert bagel_quota_cuda_reserve_mib(8, use_tripool_vmm=False) == 1344.0
    assert bagel_quota_cuda_reserve_mib(16, use_tripool_vmm=True) == 1664.0

    for q_gib, ngpus, exp_fine, exp_res, exp_pt in (
        (32.0, 8, 512, 1408.0, 18304.0),
        (33.0, 1, 1024, 1216.0, 19008.0),
        (33.0, 8, 1024, 1408.0, 18816.0),
        (34.0, 1, 1408, 1216.0, 19648.0),
        (34.0, 8, 1408, 1408.0, 19456.0),
        (35.0, 1, 1920, 1216.0, 20160.0),
        (35.0, 8, 1920, 1408.0, 19968.0),
    ):
        ov, bud = WorkerBudgetPlanner.compute_bagel_quota_overrides("morphserve", num_gpus=ngpus, constrained_gib=q_gib)
        assert ov["super_pool_mib"] == 12544
        assert ov["fine_kv_pool_mib"] == exp_fine
        assert ov["allow_vmm_overflow"] is False
        assert bud["vmm_physical_pool_mib"] == float(12544 + exp_fine)
        assert bud["cuda_nccl_reserve_mib"] == exp_res
        assert bud["runtime_pytorch_budget_mib"] == exp_pt
        assert bud["vmm_physical_pool_mib"] + bud["runtime_pytorch_budget_mib"] + bud["cuda_nccl_reserve_mib"] == pytest.approx(
            q_gib * 1024.0
        )

    _, bud_mono = WorkerBudgetPlanner.compute_bagel_quota_overrides("monolithic_dp", num_gpus=8, constrained_gib=35.0)
    assert bud_mono["cuda_nccl_reserve_mib"] == 1344.0
    assert bud_mono["runtime_pytorch_budget_mib"] == 34496.0

    # 2a. `TriPoolVMM.reset_suite_stats()` fallback delta-baseline subtraction (older .so without C symbol)
    raw_counters = {
        "super_pool_total_handles": 196,
        "fine_pool_total_pages": 896,
        "super_to_fine_carves": 186,
        "kv_swap_outs_total": 21806,
        "kv_swap_ins_total": 19049,
        "expert_auto_evictions_for_transient": 42,
        "expert_auto_evictions_for_kv": 11,
        "overflow_creates": 5,
    }

    class _LegacyLib:
        @staticmethod
        def ms_vmm_get_stats(_h: Any, out_ptr: Any) -> None:
            st = ctypes.cast(out_ptr, ctypes.POINTER(UnifiedVmmStatsC)).contents
            for k, v in raw_counters.items():
                setattr(st, k, v)

    vmm_fb = tripool_mod.TriPoolVMM.__new__(tripool_mod.TriPoolVMM)
    vmm_fb.lib = _LegacyLib()
    vmm_fb._handle = 1
    vmm_fb._closed = False
    vmm_fb._suite_stats_baseline = {}
    assert vmm_fb.stats_dict()["super_to_fine_carves"] == 186
    assert vmm_fb.stats_dict()["kv_swap_outs_total"] == 21806

    vmm_fb.reset_suite_stats()
    d0 = vmm_fb.stats_dict()
    assert d0["super_pool_total_handles"] == 196  # live gauge preserved!
    assert d0["fine_pool_total_pages"] == 896
    assert d0["super_to_fine_carves"] == 0
    assert d0["kv_swap_outs_total"] == 0
    assert d0["kv_swap_ins_total"] == 0
    assert d0["expert_auto_evictions_for_transient"] == 0
    assert d0["expert_auto_evictions_for_kv"] == 0
    assert d0["overflow_creates"] == 0

    # Subsequent Suite 2 activity reports exact delta only!
    raw_counters["super_to_fine_carves"] += 3
    raw_counters["kv_swap_outs_total"] += 56
    d1 = vmm_fb.stats_dict()
    assert d1["super_to_fine_carves"] == 3
    assert d1["kv_swap_outs_total"] == 56

    # 2b. `TriPoolVMM.reset_suite_stats()` native C symbol path
    native_resets: list[int] = []

    class _NativeLib(_LegacyLib):
        @staticmethod
        def ms_vmm_reset_suite_stats(_h: Any) -> None:
            native_resets.append(1)
            for k in ("super_to_fine_carves", "kv_swap_outs_total", "kv_swap_ins_total", "expert_auto_evictions_for_transient", "expert_auto_evictions_for_kv", "overflow_creates"):
                raw_counters[k] = 0

    vmm_nat = tripool_mod.TriPoolVMM.__new__(tripool_mod.TriPoolVMM)
    vmm_nat.lib = _NativeLib()
    vmm_nat._handle = 1
    vmm_nat._closed = False
    vmm_nat._suite_stats_baseline = {"super_to_fine_carves": 99}
    vmm_nat.reset_suite_stats()
    assert native_resets == [1]
    assert vmm_nat._suite_stats_baseline == {}
    assert vmm_nat.stats_dict()["super_to_fine_carves"] == 0
    assert vmm_nat.stats_dict()["super_pool_total_handles"] == 196

    # 3. `VmmNaiveCache.truncate(0)` resolves stream BEFORE clearing caches, and `close(stream_ptr=...)`
    #    forwards non-blocking explicit `stream_ptr` via ONE `kv_regions_free_batch` call.
    batch_calls: list[tuple[list[int], int]] = []
    single_calls: list[int] = []

    class _BatchSpyVmm:
        is_simulated = True

        def kv_session_create(self) -> int:
            return 1

        def kv_session_destroy(self, _sid: int) -> None:
            pass

        def kv_regions_free_batch(self, rids: list[int], stream_ptr: int = 0) -> None:
            batch_calls.append((sorted(int(r) for r in rids), int(stream_ptr)))

        def kv_region_free(self, rid: int, stream_ptr: int = 0) -> None:
            single_calls.append(int(rid))

    spy = _BatchSpyVmm()
    c = VmmNaiveCache(num_layers=28, vmm=spy)
    for lidx in range(28):
        c._region_ids[("k", lidx)] = lidx
        c._region_ids[("v", lidx)] = 28 + lidx
    # Verify `_resolve_stream_ptr(None)` inspects `key_cache` BEFORE `truncate(0)` clears it!
    saw_nonempty_key_cache: list[bool] = []
    orig_resolve = c._resolve_stream_ptr

    def _spy_resolve(sp: int | None) -> int:
        saw_nonempty_key_cache.append(any(v is not None for v in dict.values(c.key_cache)))
        return 0x1234 if sp is None else int(sp)

    dict.__setitem__(c.key_cache, 0, object())
    c._resolve_stream_ptr = _spy_resolve  # type: ignore[method-assign]
    c.truncate(0)
    assert saw_nonempty_key_cache == [True]
    assert len(batch_calls) == 1 and len(batch_calls[0][0]) == 56 and batch_calls[0][1] == 0x1234
    assert single_calls == []
    c._resolve_stream_ptr = orig_resolve  # type: ignore[method-assign]
    c.close()

    batch_calls.clear()
    c2 = VmmNaiveCache(num_layers=28, vmm=spy)
    for lidx in range(28):
        c2._region_ids[("k", lidx)] = 100 + lidx
        c2._region_ids[("v", lidx)] = 200 + lidx
    c2.close(stream_ptr=0xBEEF)
    assert len(batch_calls) == 1 and len(batch_calls[0][0]) == 56 and batch_calls[0][1] == 0xBEEF
    assert single_calls == []

    # 4. `WorkerRuntime` `UNPIN_STREAM_CTX` forwards non-blocking `_xfer_send_stream.cuda_stream` after
    #    completed `STREAM_SEND_NCCL` (`not was_unsent`), and passes `stream_ptr=None` on aborted/unsent stream_id!
    from morphserve.engine.worker_runtime import WorkerRuntime

    fin_calls: list[tuple[str, bool, int | None]] = []

    class _StubFinishAdapter:
        def finish_stream_send(
            self,
            ctx_id: str,
            *,
            release_ctx: bool = False,
            stream_ptr: int | None = None,
        ) -> None:
            fin_calls.append((str(ctx_id), bool(release_ctx), stream_ptr))

        def resident_alpha(self) -> float:
            return 1.0

        def available_kv_bytes(self, *, for_dit: bool = False) -> int:
            return 0

        def reported_kv_free_bytes(self) -> int:
            return 0

    rt = WorkerRuntime(
        rank=0,
        policy=SimpleNamespace(),
        adapter=_StubFinishAdapter(),  # type: ignore[arg-type]
        peer_mesh=None,
        ack_sink=lambda _ack: None,
    )
    rt._xfer_send_stream = SimpleNamespace(cuda_stream=0xCAFE)
    # 4a. Completed send (`stream_id` already popped by `STREAM_SEND_NCCL`) -> forwards `0xCAFE`!
    ack_ok = rt._dispatch_xfer_cmd(
        {"op": "UNPIN_STREAM_CTX", "cmd_id": "u1", "ctx_id": "c_sent", "stream_id": "st_done", "release_ctx": True}
    )
    assert ack_ok is not None and ack_ok["status"] == "ok"
    assert fin_calls == [("c_sent", True, 0xCAFE)]

    # 4b. Aborted/unsent send (`stream_id` still in `_stream_send_store`) -> MUST pass `stream_ptr=None`!
    fin_calls.clear()
    rt._stream_send_store["st_aborted"] = ("c_abort", [], None, 0)
    ack_ab = rt._dispatch_xfer_cmd(
        {"op": "UNPIN_STREAM_CTX", "cmd_id": "u2", "ctx_id": "c_abort", "stream_id": "st_aborted", "release_ctx": True}
    )
    assert ack_ab is not None and ack_ab["status"] == "ok"
    assert fin_calls == [("c_abort", True, None)]

    # 5. `TriPoolVMM.run_in_transient_scope`: exception inside `cloner()` MUST NOT pollute
    #    `last_scope_default_peak_bytes` with private MemPool bytes AND must still restore quota after `del pool`!
    from contextlib import contextmanager

    MIB_B = 1024 * 1024
    c_state = {
        "default_b": 16000 * MIB_B,
        "pool_live_b": 0,
        "peak_b": 16000 * MIB_B,
        "frac_events": [],
        "resets": 0,
    }

    class _ExcPool:
        def __del__(self) -> None:
            c_state["pool_live_b"] = 0

    class _ExcCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def set_per_process_memory_fraction(frac: float, _dev: int) -> None:
            c_state["frac_events"].append((float(frac), int(c_state["pool_live_b"])))

        @staticmethod
        def MemPool(_alloc: Any) -> object:
            return _ExcPool()

        @staticmethod
        @contextmanager
        def use_mem_pool(_pool: Any):
            yield

        @staticmethod
        def empty_cache() -> None:
            pass

        @staticmethod
        def memory_reserved(_dev: int) -> int:
            return int(c_state["default_b"] + c_state["pool_live_b"])

        @staticmethod
        def max_memory_reserved(_dev: int) -> int:
            return int(c_state["peak_b"])

        @staticmethod
        def reset_peak_memory_stats(_dev: int) -> None:
            c_state["resets"] += 1
            c_state["peak_b"] = int(c_state["default_b"] + c_state["pool_live_b"])

    class _ExcTorch:
        cuda = _ExcCuda

    class _ExcLib:
        @staticmethod
        def ms_vmm_scope_begin(_h: Any) -> int:
            return 0

        @staticmethod
        def ms_vmm_scope_end(_h: Any, _s: Any) -> int:
            return 0

    vmm_exc = tripool_mod.TriPoolVMM.__new__(tripool_mod.TriPoolVMM)
    vmm_exc.lib = _ExcLib()
    vmm_exc._handle = 1
    vmm_exc.device = 0
    vmm_exc._pluggable = SimpleNamespace(allocator=lambda: object())
    vmm_exc._pt_quota_fraction = 0.48
    vmm_exc._pre_scope_hwm_cb = lambda: None
    vmm_exc._last_scope_default_peak_bytes = 0
    vmm_exc._scope_depth = 0
    vmm_exc._raw_transient_frames = []
    vmm_exc._current_stream_ptr = lambda: 0  # type: ignore[method-assign]
    vmm_exc.maybe_evict_thinking_kv_on_high_watermark = lambda **kw: 0  # type: ignore[method-assign]
    vmm_exc._release_raw_transient_frame = lambda popped, sp: None  # type: ignore[method-assign]
    vmm_exc._torch_cuda_ready = lambda: True  # type: ignore[method-assign]

    def _fn_pool_live() -> object:
        c_state["pool_live_b"] = 2847 * MIB_B
        c_state["peak_b"] = c_state["default_b"] + c_state["pool_live_b"]
        return object()

    def _failing_cloner(_x: Any) -> Any:
        raise RuntimeError("injected cloner failure")

    orig_torch = tripool_mod._TORCH
    tripool_mod._TORCH = _ExcTorch
    try:
        with pytest.raises(RuntimeError, match="injected cloner failure"):
            vmm_exc.run_in_transient_scope(_fn_pool_live, clone_fn=_failing_cloner)
        assert vmm_exc.last_scope_default_peak_bytes == 0
        assert c_state["resets"] == 2
        assert c_state["frac_events"] == [(1.0, 0), (0.48, 0)]
    finally:
        tripool_mod._TORCH = orig_torch

    # 6. `BagelCPTGAdapter.reset_for_new_suite()` drains `sync_expert_h2d` BEFORE inspecting
    #    `expert_fine_bundles_current`, so in-flight background expert H2D prefetches cannot race past reset.
    import threading
    from morphserve.models.bagel_adapter import BagelCPTGAdapter

    order: list[str] = []
    fine_bundles = {"n": 0}

    class _OrderVmm:
        allow_overflow = False

        def flush_kv_swaps(self) -> int:
            order.append("flush_kv_swaps")
            return 0

        def sync_expert_h2d(self, eid: int) -> None:
            order.append(f"sync_expert_h2d:{eid}")
            # Simulate a background prefetch finishing right as we sync, exposing a fine bundle!
            fine_bundles["n"] = 2

        def stats_dict(self) -> dict[str, int]:
            order.append(f"stats_dict:{fine_bundles['n']}")
            return {"expert_fine_bundles_current": fine_bundles["n"], "pool_total_bytes": 1024}

        def coalesce_fine_to_super(self, max_super: int = 0) -> int:
            order.append(f"coalesce:{max_super}")
            return 2

        def reset_suite_stats(self) -> None:
            order.append("reset_suite_stats")

        def reset_scope_default_peak(self) -> None:
            order.append("reset_scope_default_peak")

    class _OrderPager:
        expert_id = 0

        def set_residency_alpha(self, alpha: float) -> None:
            order.append(f"set_alpha:{alpha:.1f}")
            if alpha == 0.0:
                fine_bundles["n"] = 0

        def resident_alpha(self) -> float:
            return 1.0

    ad_ord = BagelCPTGAdapter.__new__(BagelCPTGAdapter)
    ad_ord._pending_h2d_weight_ms = {}
    ad_ord._pending_vae_encode_ms = {}
    ad_ord._pending_loaded_layers = {}
    ad_ord._pending_h2d_weight_bytes = {}
    ad_ord._ctx_lock = threading.RLock()
    ad_ord._ctx_store = {}
    ad_ord._active_ctx_pins = {}
    ad_ord._ctx_last_used_s = {}
    ad_ord._naive_offload_held_ctx_ids = set()
    ad_ord.naive_offloader = None
    ad_ord._kv_host_pinned_bytes = 0
    ad_ord._kv_host_swap_outs = 5
    ad_ord._kv_host_swap_ins = 5
    ad_ord._kv_recompute_evictions = 1
    ad_ord._kv_recompute_restores = 1
    ad_ord._kv_recompute_total_ms = 12.0
    ad_ord.vmm = _OrderVmm()
    ad_ord.pager = _OrderPager()
    ad_ord.device = SimpleNamespace(type="cpu")
    ad_ord._initial_bound_alpha = 1.0
    ad_ord.policy = SimpleNamespace(initial_alphas={0: 1.0}, super_handle_mib=64)
    ad_ord.rank = 0
    ad_ord._vmm_initial_pool_mib = 1.0

    # Patch `reset_peak_memory_stats` superclass CUDA check cleanly without requiring torch installed
    import sys

    fake_torch_mod = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    prev_torch_mod = sys.modules.get("torch")
    if prev_torch_mod is None:
        sys.modules["torch"] = fake_torch_mod  # type: ignore[assignment]
    try:
        alpha_out = ad_ord.reset_for_new_suite()
    finally:
        if prev_torch_mod is None:
            sys.modules.pop("torch", None)

    assert alpha_out == pytest.approx(1.0)
    assert ad_ord._kv_host_swap_outs == 0
    assert ad_ord._kv_host_swap_ins == 0
    assert ad_ord._kv_recompute_evictions == 0
    assert order.index("sync_expert_h2d:0") < order.index("stats_dict:2")
    assert order.index("stats_dict:2") < order.index("set_alpha:0.0")
    assert order.index("set_alpha:0.0") < order.index("coalesce:0")
    assert order.index("coalesce:0") < order.index("set_alpha:1.0")
    last_reset_idx = max(i for i, ev in enumerate(order) if ev == "reset_suite_stats")
    assert last_reset_idx > order.index("set_alpha:1.0")

    # 7. Partially-swapped VmmNaiveCache (`is_swapped == True` with `mapped_bytes > 0`) MUST STILL report
    #    `has_live_main_kv() == True` and be cleanly evicted by `BagelSessionContext.swap_out()`, while
    #    fully-swapped (`mapped_bytes == 0`) returns `False` and `(0, False)`.
    from morphserve.models.bagel_adapter import BagelSessionContext

    swapped_rids: set[int] = {0}
    mapped_by_rid: dict[int, int] = {0: 0, 1: 4 * MIB_B}
    flushes: list[int] = []

    class _PartialSwapVmm:
        is_simulated = True
        _closed = False

        def kv_session_create(self) -> int:
            return 7

        def kv_session_destroy(self, _sid: int) -> None:
            pass

        def kv_region_is_swapped(self, rid: int) -> bool:
            return int(rid) in swapped_rids

        def kv_region_mapped_bytes(self, rid: int) -> int:
            return int(mapped_by_rid.get(int(rid), 0))

        def kv_region_swap_out_async(self, rid: int, _valid_b: int, stream_ptr: int = 0) -> int:
            swapped_rids.add(int(rid))
            prev_b = mapped_by_rid.get(int(rid), 0)
            mapped_by_rid[int(rid)] = 0
            return prev_b // (2 * MIB_B)

        def flush_kv_swaps(self) -> None:
            flushes.append(1)

        def kv_regions_free_batch(self, _rids: list[int], stream_ptr: int = 0) -> None:
            pass

    pvmm = _PartialSwapVmm()
    pcache = VmmNaiveCache(num_layers=1, vmm=pvmm)
    pcache._region_ids[("k", 0)] = 0
    pcache._region_ids[("v", 0)] = 1
    pcache._mapped_bytes[("k", 0)] = 0
    pcache._mapped_bytes[("v", 0)] = 4 * MIB_B
    pcache._lengths[("k", 0)] = 16
    pcache._lengths[("v", 0)] = 16
    pcache._row_bytes[("k", 0)] = 1024
    pcache._row_bytes[("v", 0)] = 1024
    psess = BagelSessionContext({"kv_lens": [16], "ropes": [16], "past_key_values": pcache})
    assert psess.is_swapped is True
    assert pcache.mapped_bytes == 4 * MIB_B
    assert psess.has_live_main_kv() is True
    recl_b, used_bundle = psess.swap_out(vmm=pvmm, use_cow=True)
    assert used_bundle is False
    assert recl_b == 4 * MIB_B
    assert flushes == [1]
    assert pcache.mapped_bytes == 0
    assert psess.has_live_main_kv() is False
    assert psess.swap_out(vmm=pvmm, use_cow=True) == (0, False)
    pcache.close()


def test_bagel_quota_mode_pre_and_mid_dit_defrag_oom_retry_and_pager_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Gate 2A `35.0 GiB` quota fragmentation fixes & `LayerExpertPager` unscoped retry:
    1. Under `_quota_constrained == True` with `free_drv == 5.5 GiB` (>> 2 GiB), pre-DiT & text `prep_dit`
       defrag trigger whenever `unused_pt >= 256 MiB` (and skip when `< 256 MiB`), never gated on `free_drv < 2 GiB`.
    2. Inside DiT step loop (`on_dit_step_done`), pre-admit (`_admit_preempt_cmd`), & after mid-DiT AR burst
       completion, quota-mode defrag triggers at the configured thresholds (`256/384 MiB` or `pt_cap - alloc < 1,280 MiB`).
    3. Phase-1 DiT OOM retry catches `444/888 MiB` fragmentation OOM (`allocated + req < pt_cap`), clears `prep`,
       calls `empty_cache()`, and succeeds cleanly on retry.
    4. `BagelSessionContext.swap_out()` and quota-mode Phase-2 `decode_latent_to_u8_gpu` offload `last_img_u8` to
       CPU so 3 MiB image tensors never pin PyTorch caching allocator segments across multi-turn think time.
    5. `LayerExpertPager._wrap_vae_callable` clears `exc.__traceback__` frames + GC before `empty_cache()`, freeing
       real activation objects held in the failing frame and retrying unscoped `orig_fn` before touching Arena-2."""
    from contextlib import nullcontext
    import weakref

    torch = pytest.importorskip("torch")
    from morphserve.models.bagel_adapter import BagelSessionContext, MIB, _FallbackNaiveCache
    from morphserve.vmm.pager import LayerExpertPager
    from morphserve.worker import PreemptionSession, UnifiedPreemptiveScheduler

    pipe, cache_cls = _build_bagel_stub(torch, num_layers=2, hidden=8)
    pol35 = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=8,
        gpu_memory_quota_mib=35840.0,
        use_tripool_vmm=False,
        use_expert_pager=False,
        use_idle_kv_swap=True,
        use_scoped_vae=True,
        use_module3_cow_loopback=False,
        preemption_mode="layer_chunk",
    )
    ad = BagelCPTGAdapter(
        rank=0,
        policy=pol35,
        bench_root=tmp_path,
        pipeline=pipe,
        naive_cache_cls=cache_cls,
        device=torch.device("cpu"),
    )
    try:
        ad.vmm = SimpleNamespace(
            stats_dict=lambda: {"pool_free_bytes": 1920 * MIB, "kv_dit_headroom_bytes": 1920 * MIB},
            allow_overflow=False,
            flush_kv_swaps=lambda: None,
        )
        ad._main_cache_factory = lambda: cache_cls  # type: ignore[method-assign]
        ad._quota_constrained = True
        ad._memory_plan = {
            "quota_constrained": True,
            "pytorch_cap_mib": 19968.0,
            "vmm_physical_pool_mib": 14464,
        }
        ad.sched = UnifiedPreemptiveScheduler(pipe, mode="layer_chunk", step_executor=lambda t: setattr(t, "finished", True))
        ad._ctx_store["dit_q35"] = BagelSessionContext(
            {"kv_lens": [16], "ropes": [16], "past_key_values": _FallbackNaiveCache(2)}
        )
        ad._update_hwm = lambda: None  # type: ignore[method-assign]
        ad._ensure_scoped_vae_vmm_headroom = lambda *a, **kw: 0  # type: ignore[method-assign]
        ad._ensure_cuda_driver_headroom_for_dit = lambda *a, **kw: 0  # type: ignore[method-assign]
        ad.device = torch.device("cuda:0")

        # Always keep CPU stub tensors on CPU even when running on real-CUDA hosts (avoids CPU/CUDA device mismatch!).
        orig_tensor_to = torch.Tensor.to

        def _cpu_safe_to(self_t: Any, *args: Any, **kwargs: Any):
            if args and getattr(args[0], "type", None) == "cuda":
                return self_t
            if getattr(kwargs.get("device"), "type", None) == "cuda":
                return self_t
            return orig_tensor_to(self_t, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "to", _cpu_safe_to)

        mem_state = {"alloc": 17640 * MIB, "unused": 512 * MIB, "free_drv": 5632 * MIB}  # 5.5 GiB free_drv!
        empty_events: list[str] = []
        phase = ["init"]
        step_cb_holder: list[Any] = []
        oom_attempts = [0]

        def _fake_empty_cache() -> None:
            empty_events.append(f"{phase[0]}:{mem_state['unused'] // MIB}")
            mem_state["unused"] = 0

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (mem_state["free_drv"], 40442 * MIB))
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: mem_state["alloc"])
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: mem_state["alloc"] + mem_state["unused"])
        monkeypatch.setattr(torch.cuda, "empty_cache", _fake_empty_cache)
        monkeypatch.setattr(
            torch.cuda,
            "current_stream",
            lambda dev=None: type("_S", (), {"cuda_stream": 0, "synchronize": lambda self: None})(),
        )
        monkeypatch.setattr(
            torch.cuda,
            "Event",
            lambda enable_timing=True: type(
                "_Ev",
                (),
                {
                    "record": lambda self, s=None: None,
                    "synchronize": lambda self: None,
                    "elapsed_time": lambda self, o: 1.0,
                },
            )(),
        )
        monkeypatch.setattr(torch, "autocast", lambda **_kw: nullcontext())

        orig_fwd_single = pipe._forward_single

        def _tracked_fwd_single(*args: Any, **kwargs: Any):
            phase[0] = "after_prep"
            out = orig_fwd_single(*args, **kwargs)
            # Simulate prep leaving 300 MiB fragmented unused cache while free_drv == 5.5 GiB!
            mem_state["unused"] = 300 * MIB
            return out

        orig_gen = pipe.bagel.generate_image

        def _tracked_gen(**kwargs: Any):
            phase[0] = "in_dit"
            if ad.sched is not None and ad.sched.on_dit_step_done is not None:
                step_cb_holder.append(ad.sched.on_dit_step_done)
            # Simulate mid-DiT step fragmentation (`400 MiB` unused, `free_drv == 5.5 GiB`).
            mem_state["unused"] = 400 * MIB
            if ad.sched is not None:
                ad.sched.on_dit_step_complete(step_start_s=0.0, ar_compute_before_ms=0.0)
            # Simulate low cap headroom (`pt_cap - alloc = 1,000 MiB < 1,280 MiB`) + `280 MiB` unused even with active AR!
            mem_state["alloc"] = 18968 * MIB
            mem_state["unused"] = 280 * MIB
            ad.sched.active_ar_tasks.append(
                SimpleNamespace(req_id="busy_ar", next_deadline_s=lambda: 1e18)
            )  # type: ignore[arg-type]
            try:
                ad.sched.on_dit_step_complete(step_start_s=0.0, ar_compute_before_ms=0.0)
            finally:
                ad.sched.active_ar_tasks.clear()
                mem_state["alloc"] = 17640 * MIB
            # First attempt raises 888 MiB PyTorch cap fragmentation OOM -> retry MUST clear cache & succeed!
            oom_attempts[0] += 1
            if oom_attempts[0] == 1:
                mem_state["unused"] = 600 * MIB
                raise RuntimeError("CUDA out of memory. Tried to allocate 888.00 MiB.")
            out = orig_gen(**kwargs)
            phase[0] = "post_dit"
            return out

        pipe._forward_single = _tracked_fwd_single  # type: ignore[method-assign]
        pipe.bagel.generate_image = _tracked_gen  # type: ignore[method-assign]

        # Test pre-DiT (`init:512`, `after_prep:300`), mid-DiT (`in_dit:400`, `in_dit:280`), and Phase-1 OOM retry!
        res = ad.generate_dit(
            "dit_q35",
            {"ctx_id": "dit_q35", "prompt": "quota 1024", "height": 1024, "width": 1024, "dit_steps": 1, "seed": 1},
            poll_preempt_cmds=lambda: [],
            emit_preempt_ack=lambda _a: None,
        )
        assert res["status"] == "ok"
        assert oom_attempts[0] == 2
        assert "init:512" in empty_events
        assert "after_prep:300" in empty_events
        assert "in_dit:400" in empty_events
        assert "in_dit:280" in empty_events
        assert len(step_cb_holder) >= 1

        # Negative boundary: `< 256 MiB` unused under quota MUST NOT call `empty_cache()`.
        empty_events.clear()
        mem_state["unused"] = 200 * MIB
        assert ad._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB) is False
        assert empty_events == []

        # Text-only `prepare_turn(prepare_for_dit=True)` under quota defrags before allocating persistent `cfg_img_ctx`!
        empty_events.clear()
        mem_state["unused"] = 300 * MIB
        phase[0] = "prep_dit_text"
        ad.prepare_turn("dit_t2i_q35", {"prompt": "draw a cat", "prepare_for_dit": True})
        assert "prep_dit_text:300" in empty_events

        # `release_context()` under quota mode defrags when `unused_pt >= 384 MiB` regardless of `free_drv == 5.5 GiB`!
        empty_events.clear()
        ad._ctx_store["done_ctx"] = BagelSessionContext(
            {"kv_lens": [8], "ropes": [8], "past_key_values": _FallbackNaiveCache(2)}
        )
        mem_state["unused"] = 400 * MIB
        phase[0] = "release_ctx"
        ad.release_context("done_ctx")
        assert "done_ctx" not in ad._ctx_store
        assert empty_events == ["release_ctx:400"]

        # Mid-DiT AR preemption pre-admit (`>= 256 MiB`) & post-burst completion (`>= 384 MiB`) quota defrag!
        preempt_acks: list[dict[str, Any]] = []
        ar_queue = [
            {
                "cmd_id": "ar_pre_1",
                "op": "EXEC_AR_PREEMPT",
                "ctx_id": "ar_ctx_1",
                "prompt": "describe",
                "max_ar_tokens": 1,
            },
        ]

        def _gen_with_preempt(**kwargs: Any):
            if ad.sched is not None and ad.sched.external_arrival_poll is not None:
                owner = getattr(ad.sched.external_arrival_poll, "__self__", None)
                assert isinstance(owner, PreemptionSession)
                mem_state["unused"] = 300 * MIB
                phase[0] = "before_admit_ar"
                ad.sched.admit_due_arrivals(0.0)
                if ad.sched.active_ar_tasks:
                    t = ad.sched.active_ar_tasks.popleft()
                    t.generated_token_ids.append(1)
                    t.finished = True
                    mem_state["unused"] = 420 * MIB
                    phase[0] = f"after_ar_{t.req_id}"
                    ad.sched._finalize_task_if_done(t)
            return orig_gen(**kwargs)

        pipe.bagel.generate_image = _gen_with_preempt  # type: ignore[method-assign]
        pipe._forward_single = orig_fwd_single  # type: ignore[method-assign]
        empty_events.clear()
        mem_state["unused"] = 0
        res2 = ad.generate_dit(
            "dit_q35",
            {"ctx_id": "dit_q35", "prompt": "quota 512", "height": 512, "width": 512, "dit_steps": 1, "seed": 2},
            poll_preempt_cmds=lambda: [ar_queue.pop(0)] if ar_queue else [],
            emit_preempt_ack=lambda a: preempt_acks.append(a),
        )
        assert res2["status"] == "ok"
        assert len(preempt_acks) == 1 and preempt_acks[0]["status"] == "ok"
        assert "before_admit_ar:300" in empty_events  # Pre-admit `256 MiB` quota defrag fired!
        assert "after_ar_ar_pre_1:420" in empty_events  # Post-burst quota defrag fired!

        # `BagelSessionContext.swap_out()` offloads CUDA `last_img_u8` to CPU so idle sessions never pin PyTorch segments!
        class _FakeCudaImg:
            is_cuda = True

            def __init__(self) -> None:
                self.moved_cpu = False

            def detach(self):
                return self

            def cpu(self):
                out = _FakeCudaImg()
                out.is_cuda = False
                out.moved_cpu = True
                return out

        sw_sess = BagelSessionContext(
            {"kv_lens": [2], "ropes": [2], "past_key_values": _FallbackNaiveCache(2)},
            last_img_u8=_FakeCudaImg(),
        )
        sw_sess.main_pkv.key_cache[0] = torch.zeros((2, 2, 4), dtype=torch.float32)
        sw_sess.main_pkv.value_cache[0] = torch.zeros((2, 2, 4), dtype=torch.float32)
        sw_sess.main_pkv.key_cache[1] = torch.zeros((2, 2, 4), dtype=torch.float32)
        sw_sess.main_pkv.value_cache[1] = torch.zeros((2, 2, 4), dtype=torch.float32)
        reclaimed_b, used_bundle = sw_sess.swap_out(vmm=None, pin_memory=False)
        assert used_bundle is True and reclaimed_b > 0
        assert sw_sess.last_img_u8 is not None and sw_sess.last_img_u8.is_cuda is False
    finally:
        ad.device = torch.device("cpu")
        ad.vmm = None
        ad.pager = None
        ad.close()

    # 5. Verify `LayerExpertPager._wrap_vae_callable` clears `exc.__traceback__` frames + GC BEFORE
    #    `empty_cache()` (freeing a live activation object referenced only inside the OOM frame!),
    #    and retries unscoped `orig_fn` once before touching Arena-2 (`run_in_transient_scope` == 0).
    transient_calls: list[int] = []

    class _FakeVmmForPager:
        device = 0

        def expert_resident_count(self, _eid: int) -> int:
            return 28

        def set_expert_pinned(self, _eid: int, _p: bool) -> None:
            pass

        def run_in_transient_scope(self, fn: Any, *args: Any, clone_fn: Any = None, **kwargs: Any) -> Any:
            transient_calls.append(1)
            return fn(*args, **kwargs)

    pager_stub = object.__new__(LayerExpertPager)
    pager_stub.vmm = _FakeVmmForPager()
    pager_stub.expert_id = 0
    pager_stub._vae_output_cloner = None
    pager_stub._should_scope_vae_predicate = lambda _is_dec: False
    pager_stub._generation_active = False
    pager_stub._has_pending_async_prefetch = False
    pager_stub._all_resident_synced = False
    pager_stub._waited_layers = set()
    pager_stub.spec = SimpleNamespace(vae_encode_restore="none", install_module_hooks=False, hook_modules=())
    pager_stub.num_layers = 28

    class _FakeBigActivation:
        pass

    act_ref: list[Any] = []
    act_freed_before_empty: list[bool] = []
    res_box = [2000 * MIB]
    fn_calls = [0]

    def _flaky_vae(x: int) -> int:
        fn_calls[0] += 1
        if fn_calls[0] == 1:
            local_big_act = _FakeBigActivation()
            act_ref.append(weakref.ref(local_big_act))
            raise RuntimeError("CUDA out of memory. Tried to allocate 1024.00 MiB.")
        return x + 1

    def _pager_empty_cache() -> None:
        # `traceback.clear_frames` + `gc.collect()` MUST have already freed `local_big_act`!
        act_freed_before_empty.append(bool(act_ref and act_ref[0]() is None))
        if act_freed_before_empty[-1]:
            res_box[0] = 1200 * MIB

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: res_box[0])
    monkeypatch.setattr(torch.cuda, "empty_cache", _pager_empty_cache)

    wrapped = pager_stub._wrap_vae_callable(_flaky_vae, is_decode=True)
    assert wrapped(41) == 42
    assert fn_calls[0] == 2
    assert act_freed_before_empty == [True]
    assert transient_calls == []  # Recovered unscoped without evicting experts!


def test_causal_priority_release_ctx_and_dit_oom_preempt_requeue_pure_python() -> None:
    """Pure-Python (torch-free) regression covering:
    1. Causal priority `RELEASE_CTX` jumps ahead of queued `EXEC_DIT` in `WorkerRuntime.step_once()`,
       respects `_pending_ctx_ops` ordering for the same `ctx_id`, and drains mid-DiT with `defrag=False`.
    2. `BagelCPTGAdapter.evict_idle_kv_to_host()` drains pending causal `RELEASE_CTX` BEFORE swapping any live session.
    3. `WorkerRuntime` re-queues unadmitted `pending_inflight` preempted AR commands onto `ar_preempt_q` on
       `EXEC_DIT` OOM (zero collateral `'aborted mid-dit'` OOM kills), while non-OOM fatal DiT errors still abort orphans.
    4. `PreemptionSession._poll_external()` updates `scheduler._poll_has_live_ar` mid-wave so a tiny swapped AR
       command arriving right behind a light text AR command in the SAME wave is deferred (protecting TPOT)."""
    from collections import deque
    from morphserve.engine.worker_runtime import WorkerRuntime
    from morphserve.models.bagel_adapter import BagelCPTGAdapter
    from morphserve.models.base import SyntheticCPTGAdapter
    from morphserve.worker.preemptive_scheduler import ArDecodeTask, PreemptionSession

    # --- 1. Causal priority RELEASE_CTX (queue jump + same-ctx ordering guard + mid-DiT drain) ---
    pol = EnginePolicyConfig(policy_name="morphserve", num_gpus=1, preemption_mode="layer_chunk")
    release_calls: list[tuple[str, bool]] = []
    dit_saw_released: list[bool] = []
    acks: list[dict[str, Any]] = []

    class _CausalReleaseAdapter(SyntheticCPTGAdapter):
        def __init__(self) -> None:
            super().__init__(rank=0, policy=pol)
            self._release_drain_cb: Any = None
            self._fail_dit_exc: BaseException | None = None

        def set_release_drain_cb(self, cb: Any) -> None:
            self._release_drain_cb = cb

        def release_context(self, ctx_id: str, *, defrag: bool = True) -> None:
            release_calls.append((str(ctx_id), bool(defrag)))
            super().release_context(ctx_id)

        def generate_dit(self, ctx_id: str, cmd: dict[str, Any], poll_preempt_cmds=None, emit_preempt_ack=None):
            if poll_preempt_cmds is not None:
                _ = poll_preempt_cmds()
            dit_saw_released.append("c_mid_dit_done" not in self._contexts)
            if self._fail_dit_exc is not None:
                raise self._fail_dit_exc
            return super().generate_dit(ctx_id, cmd, poll_preempt_cmds=None, emit_preempt_ack=None)

    ad = _CausalReleaseAdapter()
    rt = WorkerRuntime(rank=0, policy=pol, adapter=ad, peer_mesh=None, ack_sink=acks.append)
    try:
        # 1a. `RELEASE_CTX(c_dead)` jumps ahead of queued `EXEC_DIT(c_dit)`!
        rt.handle_command({"cmd_id": "p_dead", "op": "PREP_DIT", "ctx_id": "c_dead", "prompt": "a"})
        rt.handle_command({"cmd_id": "p_dit", "op": "PREP_DIT", "ctx_id": "c_dit", "prompt": "b"})
        assert "c_dead" in ad._contexts and "c_dit" in ad._contexts
        acks.clear()
        release_calls.clear()

        rt.enqueue_command({"cmd_id": "d_wait", "op": "EXEC_DIT", "ctx_id": "c_dit", "prompt": "b", "dit_steps": 1})
        rt.enqueue_command({"cmd_id": "r_dead", "op": "RELEASE_CTX", "ctx_id": "c_dead"})
        assert rt.step_once(timeout_s=0.01) is True
        assert [a["cmd_id"] for a in acks] == ["r_dead"]
        assert "c_dead" not in ad._contexts
        assert release_calls == [("c_dead", True)]

        # 1b. Same-ctx ordering guard: `RELEASE_CTX(c_dit)` MUST wait until queued `d_wait` finishes!
        rt.enqueue_command({"cmd_id": "r_same", "op": "RELEASE_CTX", "ctx_id": "c_dit"})
        # Also prepare another dead session to be released mid-DiT via `_tracked_poll()` (`defrag=False`)!
        ad._contexts["c_mid_dit_done"] = ad._contexts["c_dit"]
        rt.enqueue_command({"cmd_id": "r_mid", "op": "RELEASE_CTX", "ctx_id": "c_mid_dit_done"})
        # First step drains `r_mid` (no pending op), leaves `r_same` deferred because `d_wait` is pending for `c_dit`!
        assert rt.step_once(timeout_s=0.01) is True
        assert acks[-1]["cmd_id"] == "r_mid"
        assert "c_dit" in ad._contexts
        # Next step runs `d_wait` (which clears pending op for `c_dit`), then next step runs `r_same`!
        assert rt.step_once(timeout_s=0.01) is True
        assert acks[-1]["cmd_id"] == "d_wait" and acks[-1]["status"] == "ok"
        assert rt.step_once(timeout_s=0.01) is True
        assert acks[-1]["cmd_id"] == "r_same" and "c_dit" not in ad._contexts

        # 1c. Mid-DiT causal drain inside `_tracked_poll()` uses `defrag=False`!
        rt.handle_command({"cmd_id": "p_dit2", "op": "PREP_DIT", "ctx_id": "c_dit2", "prompt": "c"})
        ad._contexts["c_mid_dit_done"] = ad._contexts["c_dit2"]
        release_calls.clear()
        dit_saw_released.clear()
        rt.enqueue_command({"cmd_id": "r_mid2", "op": "RELEASE_CTX", "ctx_id": "c_mid_dit_done"})
        res_mid = rt.handle_command({"cmd_id": "d_mid2", "op": "EXEC_DIT", "ctx_id": "c_dit2", "prompt": "c", "dit_steps": 1})
        assert res_mid is not None and res_mid["status"] == "ok"
        assert dit_saw_released == [True]
        assert release_calls == [("c_mid_dit_done", False)]

        # --- 2. `EXEC_DIT` OOM re-queues unadmitted `pending_inflight` AR (no collateral OOM kill);
        #        non-OOM fatal DiT error still aborts orphans with `status='error'`! ---
        acks.clear()
        ad._fail_dit_exc = MemoryError("CUDA out of memory. Tried to allocate 444.00 MiB.")
        rt.enqueue_command({"cmd_id": "ar_bystander", "op": "EXEC_AR_PREEMPT", "ctx_id": "c_ar_ok", "prompt": "hi", "max_ar_tokens": 2})
        oom_ack = rt.handle_command({"cmd_id": "d_oom", "op": "EXEC_DIT", "ctx_id": "c_dit2", "prompt": "c", "dit_steps": 1})
        assert oom_ack is not None and oom_ack["status"] == "oom"
        # Bystander was NOT killed with `aborted mid-dit`; it was cleanly re-queued onto `ar_preempt_q`!
        assert [a["cmd_id"] for a in acks] == ["d_oom"]
        requeued = rt._poll_preempt_cmds()
        assert [m["cmd_id"] for m in requeued] == ["ar_bystander"]

        acks.clear()
        ad._fail_dit_exc = RuntimeError("fatal kernel bug")
        rt.enqueue_command({"cmd_id": "ar_err_orphan", "op": "EXEC_AR_PREEMPT", "ctx_id": "c_ar_err", "prompt": "hi", "max_ar_tokens": 2})
        err_ack = rt.handle_command({"cmd_id": "d_err", "op": "EXEC_DIT", "ctx_id": "c_dit2", "prompt": "c", "dit_steps": 1})
        assert err_ack is not None and err_ack["status"] == "error"
        by_id = {a["cmd_id"]: a for a in acks}
        assert by_id["ar_err_orphan"]["status"] == "error"
        assert "aborted mid-dit" in by_id["ar_err_orphan"]["error"]
        ad._fail_dit_exc = None
    finally:
        rt.handle_command({"cmd_id": "sh", "op": "SHUTDOWN"})

    # --- 3. `BagelCPTGAdapter.evict_idle_kv_to_host()` drains pending causal releases BEFORE swapping live KV! ---
    import threading

    bagel_stub = object.__new__(BagelCPTGAdapter)
    bagel_stub._ctx_lock = threading.RLock()
    bagel_stub._active_ctx_pins = {}
    bagel_stub._ctx_last_used_s = {"live_sess": 1.0}
    bagel_stub.vmm = SimpleNamespace()
    bagel_stub.policy = SimpleNamespace(use_module3_cow_loopback=True, kv_eviction_mode="swap")
    bagel_stub._kv_host_swap_outs = 0
    bagel_stub._kv_host_pinned_bytes = 0
    bagel_stub._kv_recompute_evictions = 0
    avail_box = [100 * 1024 * 1024]
    live_swaps: list[str] = []

    class _LiveSess:
        def has_live_main_kv(self) -> bool:
            return True

        def swap_out(self, **_kw: Any) -> tuple[int, bool]:
            live_swaps.append("live_sess")
            avail_box[0] += 512 * 1024 * 1024
            return 512 * 1024 * 1024, False

    bagel_stub._ctx_store = {"live_sess": _LiveSess()}
    bagel_stub.available_kv_bytes = lambda *, for_dit=False: avail_box[0]  # type: ignore[method-assign]

    def _drain_dead() -> int:
        avail_box[0] += 600 * 1024 * 1024  # Dead session freed 600 MiB!
        return 1

    bagel_stub.set_release_drain_cb(_drain_dead)
    reclaimed = bagel_stub.evict_idle_kv_to_host(500 * 1024 * 1024, reclaim_delta_bytes=400 * 1024 * 1024)
    assert reclaimed == 600 * 1024 * 1024
    assert live_swaps == []  # ZERO live sessions swapped because causal release freed the deficit!

    # --- 4. Same-wave `_poll_external` defers tiny swapped AR right behind a light text AR in the SAME wave,
    #        AND `PreemptionSession.__exit__` clears `exc_val.__traceback__` frames before `drain()` on OOM! ---
    from contextlib import nullcontext
    import weakref

    sched_stub = SimpleNamespace(
        active_ar_tasks=deque(),
        completed_ar_tasks=[],
        ema_ar_step_ms=20.0,
        guard_ms=5.0,
        tpot_slo_ms=100.0,
        _poll_has_live_ar=False,
        ar_yield_guard=nullcontext,
        external_arrival_poll=None,
        on_task_complete=None,
        on_oom_reclaim=None,
        on_dit_step_done=None,
        reset_telemetry=lambda preserve_layer_calibration=False: None,
        compute_adaptive_chunk_layers=lambda: 4,
        admit_due_arrivals=lambda _now: None,
        drain_remaining_ar_tasks=lambda: None,
    )
    wave_cmds = [
        {"cmd_id": "t0", "ctx_id": "light_text", "prompt": "hi"},
        {"cmd_id": "t1", "ctx_id": "small_swapped", "prompt": "hi"},
    ]
    admitted_ids: list[str] = []

    def _is_heavy_wave(msg: dict[str, Any]) -> bool:
        if msg["ctx_id"] != "small_swapped":
            return False
        return bool(sched_stub.active_ar_tasks or getattr(sched_stub, "_poll_has_live_ar", False))

    def _admit_wave(msg: dict[str, Any], now_s: float):
        admitted_ids.append(msg["cmd_id"])
        t = ArDecodeTask(
            req_id=msg["cmd_id"],
            kv_cache=None,
            curr_tokens=None,
            pos_ids=None,
            max_tokens=4,
            end_token_id=0,
            tpot_slo_ms=100.0,
            arrival_time_s=now_s,
        )
        return t, (msg["cmd_id"],)

    ps = PreemptionSession(
        sched_stub,  # type: ignore[arg-type]
        poll_cmds=lambda: [wave_cmds.pop(0) for _ in range(len(wave_cmds))],
        admit_cmd=_admit_wave,
        is_heavy_cmd=_is_heavy_wave,
    )
    admitted = ps._poll_external(10.0)
    assert [t.req_id for t in admitted] == ["t0"]
    assert admitted_ids == ["t0"]
    assert [c["cmd_id"] for c in ps._deferred_cmds] == ["t1"]
    assert sched_stub._poll_has_live_ar is False

    # Verify `PreemptionSession.__exit__` clears OOM traceback local frames BEFORE running `drain()`!
    class _DitFrameAct:
        pass

    dit_act_ref: list[Any] = []
    freed_before_drain: list[bool] = []

    def _check_drain() -> None:
        freed_before_drain.append(bool(dit_act_ref and dit_act_ref[0]() is None))
        sched_stub.active_ar_tasks.clear()

    sched_stub.drain_remaining_ar_tasks = _check_drain
    ps_oom = PreemptionSession(sched_stub)  # type: ignore[arg-type]

    def _raise_dit_oom() -> None:
        local_dit_act = _DitFrameAct()
        dit_act_ref.append(weakref.ref(local_dit_act))
        raise MemoryError("CUDA out of memory. Tried to allocate 888.00 MiB.")

    try:
        with ps_oom:
            sched_stub.active_ar_tasks.append(admitted[0])
            _raise_dit_oom()
    except MemoryError:
        pass
    assert freed_before_drain == [True]


def test_prism_kv_vmm_only_pre_vae_1024px_releases_overflow_and_defrags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P0-Code-4: Unconstrained `kv_vmm_only` releases idle VMM overflow & defrags PyTorch before 1024px `vae.decode`."""
    torch = pytest.importorskip("torch")

    MIB = 1024**2
    pipe, cache_cls = _build_bagel_stub(torch)
    pol = EnginePolicyConfig.from_preset(
        "prism_tetriserve_coloc",
        num_gpus=1,
        use_tripool_vmm=False,
        use_expert_pager=False,
        preemption_mode="non_preemptive",
    )
    pol.kv_vmm_only = True
    pol.use_scoped_vae = False
    adapter = BagelCPTGAdapter(
        rank=0,
        policy=pol,
        bench_root=tmp_path,
        pipeline=pipe,
        naive_cache_cls=cache_cls,
        device=torch.device("cpu"),
    )
    try:
        adapter.bind_runtime_resources()
        adapter.prepare_turn("p0", {"prompt": "hi res scene", "prepare_for_dit": True})

        overflow_calls: list[int] = []
        empty_cache_calls: list[int] = []
        headroom_calls: list[int] = []

        class _StubVmm:
            allow_overflow = True

            def stats_dict(self) -> dict[str, Any]:
                return {"pool_total_bytes": 2048 * MIB, "pool_free_bytes": 1024 * MIB}

            def release_free_overflow_bytes(self, target: int = 0) -> int:
                overflow_calls.append(int(target))
                return 0

        adapter.vmm = _StubVmm()
        adapter._quota_constrained = False
        adapter._is_cuda_device = lambda: True  # type: ignore[method-assign]
        adapter._ensure_cuda_driver_headroom_for_dit = lambda needed, **kw: headroom_calls.append(int(needed)) or 0  # type: ignore[method-assign]
        adapter._cuda_unused_reserved_bytes = lambda: 512 * MIB  # type: ignore[method-assign]
        adapter._update_hwm = lambda: None  # type: ignore[method-assign]
        adapter.reported_kv_free_bytes = lambda: 4096 * MIB  # type: ignore[method-assign]

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (3072 * MIB, 40442 * MIB))
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.append(1))
        monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: SimpleNamespace(synchronize=lambda: None))
        monkeypatch.setattr(
            torch.cuda,
            "Event",
            lambda enable_timing=True: SimpleNamespace(record=lambda _s=None: None, elapsed_time=lambda _o: 1.0),
        )
        from contextlib import nullcontext

        monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())

        res = adapter.generate_dit("p0", {"height": 1024, "width": 1024, "dit_steps": 1, "prompt": "hi res scene"})
        assert res["status"] == "ok"
        assert headroom_calls == [5632 * MIB]
        assert overflow_calls[-1] == (5632 - 3072) * MIB
        assert len(empty_cache_calls) >= 1
    finally:
        adapter.vmm = None
        adapter._is_cuda_device = lambda: False  # type: ignore[method-assign]
        adapter.close()


def test_internvlu_naive_host_offload_vlm_cpu_offload_and_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-4 fairness: Under constrained quota (e.g., 12 GiB), `InternVLUCPTGAdapter` with
    `naive_host_offload` genuinely offloads the VLM weights to CPU before DiT+VAE and reloads
    them synchronously afterward so VLM and DiT are never co-resident on GPU."""
    torch = pytest.importorskip("torch")
    import morphserve.models.internvl_u_adapter as iv_mod

    pipe = _build_internvlu_stub(torch)
    orig_vlm_w = pipe.vlm.w.detach().clone()
    orig_dec_ws = [b.w.detach().clone() for b in pipe.generation_decoder.transformer_blocks]

    pol_q = EnginePolicyConfig.from_preset(
        "naive_host_offload",
        num_gpus=8,
        model_family="internvl_u",
        gpu_memory_fraction=0.27,
    )
    adapter = InternVLUCPTGAdapter(
        rank=0,
        policy=pol_q,
        bench_root=tmp_path,
        pipeline=pipe,
        device=torch.device("cpu"),
    )
    try:
        assert adapter.naive_offloader is not None
        assert adapter.vlm_naive_offloader is not None
        assert adapter.naive_offloader.total_bytes > 0
        assert adapter.vlm_naive_offloader.total_bytes > 0
        # Initially both offloaded until `bind_runtime_resources()` brings VLM onto GPU.
        assert adapter.naive_offloader.is_resident is False
        assert adapter.vlm_naive_offloader.is_resident is False
        assert pipe.vlm.w.numel() == 0
        assert all(b.w.numel() == 0 for b in pipe.generation_decoder.transformer_blocks)

        adapter.bind_runtime_resources()
        assert adapter.vlm_naive_offloader.is_resident is True
        assert adapter.naive_offloader.is_resident is False
        assert torch.equal(pipe.vlm.w.detach(), orig_vlm_w)
        assert all(b.w.numel() == 0 for b in pipe.generation_decoder.transformer_blocks)

        # Observe residency DURING DiT denoising AND during VAE decode:
        # (1) During DiT (`output_type="latent"`): VLM MUST be dropped while Decoder is resident & bit-exact!
        # (2) During VAE (`latents_to_pixels`): BOTH VLM and Decoder MUST be dropped before 1024px VAE decode!
        # Use a proper callable wrapper class (assigning `instance.__call__` is ignored by Python's special-method lookup).
        seen_during_dit: list[tuple[bool, bool, int, list[int]]] = []
        seen_during_vae: list[tuple[bool, bool, int, list[int]]] = []
        orig_img_pipe = pipe.image_pipeline

        class _SpyImagePipeline:
            def __init__(self, inner: Any, *, raise_on_call: bool = False) -> None:
                self._inner = inner
                self._raise_on_call = raise_on_call

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

            def __call__(self, **kwargs: Any) -> Any:
                if self._raise_on_call:
                    raise RuntimeError("injected_dit_boom")
                assert kwargs.get("output_type") == "latent"
                assert all(
                    torch.equal(b.w.detach(), orig)
                    for b, orig in zip(pipe.generation_decoder.transformer_blocks, orig_dec_ws)
                )
                seen_during_dit.append((
                    adapter.vlm_naive_offloader.is_resident if adapter.vlm_naive_offloader is not None else True,
                    adapter.naive_offloader.is_resident if adapter.naive_offloader is not None else False,
                    int(pipe.vlm.w.numel()),
                    [int(b.w.numel()) for b in pipe.generation_decoder.transformer_blocks],
                ))
                return self._inner(**kwargs)

            def latents_to_pixels(self, lat: Any) -> Any:
                seen_during_vae.append((
                    adapter.vlm_naive_offloader.is_resident if adapter.vlm_naive_offloader is not None else True,
                    adapter.naive_offloader.is_resident if adapter.naive_offloader is not None else False,
                    int(pipe.vlm.w.numel()),
                    [int(b.w.numel()) for b in pipe.generation_decoder.transformer_blocks],
                ))
                return self._inner.latents_to_pixels(lat)

        pipe.image_pipeline = _SpyImagePipeline(orig_img_pipe)

        adapter.prepare_turn("s0", {"prompt": "draw a bridge", "prepare_for_dit": True, "height": 512, "width": 512})
        assert adapter.vlm_naive_offloader.is_resident is True
        assert adapter.naive_offloader.is_resident is False

        out = adapter.generate_dit("s0", {"height": 512, "width": 512, "dit_steps": 2, "prompt": "draw a bridge"})
        assert out["status"] == "ok"
        assert seen_during_dit == [(False, True, 0, [16, 16])]
        assert seen_during_vae == [(False, False, 0, [0, 0])]
        # After DiT+VAE: Decoder dropped, VLM bit-exact reloaded, and H2D bytes cover Decoder + VLM.
        assert adapter.naive_offloader.is_resident is False
        assert adapter.vlm_naive_offloader.is_resident is True
        assert all(b.w.numel() == 0 for b in pipe.generation_decoder.transformer_blocks)
        assert torch.equal(pipe.vlm.w.detach(), orig_vlm_w)
        assert out["h2d_weight_ms"] > 0.0
        assert out["h2d_weight_bytes"] == adapter.naive_offloader.total_bytes + adapter.vlm_naive_offloader.total_bytes

        # Subsequent AR turn runs cleanly with VLM already resident (no redundant swap-in).
        prev_vlm_swaps = adapter.vlm_naive_offloader.swap_in_count
        ar_out = adapter.decode_ar("s0", max_tokens=4)
        assert ar_out["tokens"] >= 1
        assert adapter.vlm_naive_offloader.swap_in_count == prev_vlm_swaps

        # Mid-DiT exception still drops Decoder and reloads VLM cleanly without masking the error.
        pipe.image_pipeline = _SpyImagePipeline(orig_img_pipe, raise_on_call=True)
        with pytest.raises(RuntimeError, match="injected_dit_boom"):
            adapter.generate_dit("s0", {"height": 512, "width": 512, "dit_steps": 2, "prompt": "boom"})
        assert adapter.naive_offloader.is_resident is False
        assert adapter.vlm_naive_offloader.is_resident is True
        assert torch.equal(pipe.vlm.w.detach(), orig_vlm_w)

        # Suite reset restores clean VLM-resident / Decoder-offloaded invariant even if VLM was dropped.
        adapter.vlm_naive_offloader.drop_from_gpu(force=True)
        assert adapter.vlm_naive_offloader.is_resident is False
        adapter.reset_for_new_suite()
        assert adapter.naive_offloader.is_resident is False
        assert adapter.vlm_naive_offloader.is_resident is True
        assert torch.equal(pipe.vlm.w.detach(), orig_vlm_w)
    finally:
        adapter.close()
        assert adapter.vlm_naive_offloader is None

    # Verify `load_internvlu_pipeline` receives `defer_vlm_gpu=True` under quota-constrained `naive_host_offload`.
    load_kwargs_seen: list[dict[str, Any]] = []
    stub_pipe_2 = _build_internvlu_stub(torch)

    def _fake_loader(model_dir: Path, **kw: Any) -> Any:
        del model_dir
        load_kwargs_seen.append(dict(kw))
        return stub_pipe_2

    monkeypatch.setattr(iv_mod, "load_internvlu_pipeline", _fake_loader)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ad_load = InternVLUCPTGAdapter(rank=0, policy=pol_q, model_dir=tmp_path, bench_root=tmp_path, device=torch.device("cpu"))
    try:
        assert len(load_kwargs_seen) == 1
        assert load_kwargs_seen[0]["defer_decoder_gpu"] is True
        assert load_kwargs_seen[0]["defer_vlm_gpu"] is True
        assert ad_load.vlm_naive_offloader is not None
    finally:
        ad_load.close()

    # Unconstrained `naive_host_offload` (40 GB Regime A) keeps VLM resident (`vlm_naive_offloader is None`).
    pol_unc = EnginePolicyConfig.from_preset("naive_host_offload", num_gpus=8, model_family="internvl_u")
    pipe_unc = _build_internvlu_stub(torch)
    ad_unc = InternVLUCPTGAdapter(rank=0, policy=pol_unc, bench_root=tmp_path, pipeline=pipe_unc, device=torch.device("cpu"))
    try:
        assert ad_unc.naive_offloader is not None
        assert ad_unc.vlm_naive_offloader is None
        assert pipe_unc.vlm.w.numel() == 16
    finally:
        ad_unc.close()


def test_dit_slo_preempt_guard_toggle_on_bagel_and_internvlu(tmp_path: Path) -> None:
    """Verify `enable_dit_slo_preempt_guard` cleanly toggles the 5th DiT-SLO guard in both adapters."""
    torch = pytest.importorskip("torch")
    from morphserve.models.internvl_u_adapter import InternVLUCPTGAdapter

    # 1. BAGEL: global default is guard OFF (`morphserve` / `no_dit_slo_guard` / `prism_tetriserve_whole_turn`);
    #    explicit guard ON (`morphserve` with override / `prism_tetriserve_wt_guard`) installs can_poll/can_admit gates
    #    while keeping strict VMM quota safety gate intact when `_is_strict_vmm_quota_mode()` is True.
    pipe_b, cache_cls = _build_bagel_stub(torch, num_layers=2, hidden=8)
    for preset, extra_ov, expect_guard in (
        ("morphserve", {}, False),
        ("morphserve", {"enable_dit_slo_preempt_guard": True}, True),
        ("no_dit_slo_guard", {}, False),
        ("prism_tetriserve_whole_turn", {}, False),
        ("prism_tetriserve_wt_guard", {}, True),
    ):
        pol = EnginePolicyConfig.from_preset(preset, num_gpus=8, use_tripool_vmm=False, use_expert_pager=False, **extra_ov)
        assert pol.enable_dit_slo_preempt_guard is expect_guard
        ad = BagelCPTGAdapter(rank=0, policy=pol, bench_root=tmp_path, pipeline=pipe_b, naive_cache_cls=cache_cls, device=torch.device("cpu"))
        try:
            ps = ad._make_dit_preempt_session(
                "dit_0",
                {"dit_slo_intact": True, "dit_slo_slack_ms": 500.0},
                (512, 512),
                poll_preempt_cmds=lambda: [],
                emit_preempt_ack=lambda _a: None,
            )
            if expect_guard:
                assert ps.policy.dit_budget is not None and ps.policy.dit_budget.dit_slo_intact is True
                assert ps.can_poll() is False
                assert ps.can_admit({"ctx_id": "ar_1", "max_ar_tokens": 32}) is False
            else:
                assert ps.policy.dit_budget is None or ps.policy.dit_budget.dit_slo_intact is False
                assert ps.can_poll() is True
                assert ps.can_admit({"ctx_id": "ar_1", "max_ar_tokens": 32}) is True
        finally:
            ad.close()

    # 2. InternVL-U: guard ON (`morphserve`) blocks low-slack preemption (`100 < 1600`), while
    #    guard OFF (`no_dit_slo_guard`) allows mid-DiT preemption even when `dit_slo_slack_ms < est_wave_ms`.
    from PIL import Image

    class _StepSched:
        def step(self, *_args: Any, **_kwargs: Any) -> tuple[str]:
            return ("ok",)

    class _ImgPipe:
        def __init__(self) -> None:
            self.scheduler = _StepSched()

        def __call__(self, *, num_inference_steps: int = 3, **_kwargs: Any) -> Any:
            for _ in range(int(num_inference_steps)):
                self.scheduler.step()
            return SimpleNamespace(images=[Image.new("RGB", (32, 32), color=(10, 20, 30))])

    for iv_preset, iv_ov, expect_yields, expect_ids in (
        ("morphserve", {"enable_dit_slo_preempt_guard": True}, 0, []),
        ("morphserve", {}, 1, ["ar_low"]),
        ("no_dit_slo_guard", {}, 1, ["ar_low"]),
    ):
        pipe_iv = SimpleNamespace(
            processor=SimpleNamespace(image_gen_processor=SimpleNamespace(merge_size=1, patch_size=1)),
            image_pipeline=_ImgPipe(),
            generation_decoder=None,
            vlm=None,
            vae=None,
        )
        pol_iv = EnginePolicyConfig.from_preset(
            iv_preset, num_gpus=1, model_family="internvl_u", use_tripool_vmm=False, use_expert_pager=False, **iv_ov
        )
        ad_iv = InternVLUCPTGAdapter(rank=0, policy=pol_iv, bench_root=tmp_path, pipeline=pipe_iv, device=torch.device("cpu"))
        try:
            ad_iv._ctx_store["dit_s"] = {"prompt": "cat", "diff_inp": {}, "gh": 512, "gw": 512, "bridge_bytes": 64}
            ad_iv.decode_ar_batch = lambda cmds: [  # type: ignore[method-assign]
                {"text": "ok", "tokens": 2, "ttft_ms": 10.0, "tpots_ms": [5.0], "kv_bytes": 64} for _ in cmds
            ]
            now_s = time.perf_counter()
            polled = [[{"cmd_id": "ar_low", "ctx_id": "c1", "prompt": "p", "image_paths": [], "_slo_intact": True, "_slo_budget_ms": 250.0, "_worker_recv_s": now_s}]]
            acks: list[dict[str, Any]] = []
            res = ad_iv.generate_dit(
                "dit_s",
                {"height": 512, "width": 512, "dit_steps": 3, "seed": 1, "dit_slo_intact": True, "dit_slo_slack_ms": 100.0},
                poll_preempt_cmds=lambda: polled.pop(0) if polled else [],
                emit_preempt_ack=acks.append,
            )
            assert res["status"] == "ok" and res["yield_count"] == expect_yields and [a["cmd_id"] for a in acks] == expect_ids
        finally:
            ad_iv.close()


def test_bagel_r2_guard_margin_bounded_deferral_and_ar_compute_ack(tmp_path: Path) -> None:
    """Fix 1 + Fix 2 + Fix 3 worker seams on `BagelCPTGAdapter` and `InternVLUCPTGAdapter`."""
    torch = pytest.importorskip("torch")
    from morphserve.models.bagel_adapter import BagelSessionContext
    from morphserve.models.internvl_u_adapter import InternVLUCPTGAdapter
    from morphserve.worker import ArDecodeTask

    pipe_b, cache_cls = _build_bagel_stub(torch, num_layers=4, hidden=8)
    pol = EnginePolicyConfig.from_preset(
        "morphserve", num_gpus=8, use_tripool_vmm=False, use_expert_pager=False, enable_dit_slo_preempt_guard=True
    )
    ad = BagelCPTGAdapter(rank=0, policy=pol, bench_root=tmp_path, pipeline=pipe_b, naive_cache_cls=cache_cls, device=torch.device("cpu"))
    try:
        ad.bind_runtime_resources()
        # Fix B: P95 jitter margin `guard_ms == 22.0` and initial `ema_ar_step_ms >= 51.0` (both init & post-warmup).
        assert ad.sched is not None
        assert ad.sched.guard_ms == pytest.approx(22.0)
        assert ad.sched.ema_ar_step_ms >= 51.0
        # At 512px (ema_layer=10.5, ema_ar=51.0, guard=22.0): k=2 and Eq. (4) w_coal(B=2)=97.5 < D_ar=101.4 (non-vacuous!).
        assert ad.sched.compute_adaptive_chunk_layers() == 2
        import ctypes
        dls_coal = (ctypes.c_double * 2)(10.0 + 0.080, 10.0 + 0.096)
        due_i, def_i = (ctypes.c_size_t * 2)(), (ctypes.c_size_t * 2)()
        due_n, def_n = ctypes.c_size_t(0), ctypes.c_size_t(0)
        ad.sched._lib.ms_edf_select_microbatch(
            ctypes.c_void_p(ad.sched._edf_handle), ctypes.c_double(10.0), dls_coal, ctypes.c_size_t(2),
            0, due_i, ctypes.byref(due_n), def_i, ctypes.byref(def_n),
        )
        assert int(due_n.value) == 2 and int(def_n.value) == 0
        dls_defer = (ctypes.c_double * 2)(10.0 + 0.080, 10.0 + 0.098)
        ad.sched._lib.ms_edf_select_microbatch(
            ctypes.c_void_p(ad.sched._edf_handle), ctypes.c_double(10.0), dls_defer, ctypes.c_size_t(2),
            0, due_i, ctypes.byref(due_n), def_i, ctypes.byref(def_n),
        )
        assert int(due_n.value) == 1 and int(def_n.value) == 1

        # Simulate fast warmup TPOT (< 51 ms): warmup MUST clamp `_calibrated_ar_step_ms >= 51.0` and keep `guard_ms == 22.0`.
        ad.decode_ar = lambda _cid, max_tokens=3: {"tpots_ms": [12.5, 11.0]}  # type: ignore[method-assign]
        ad.role = "und"
        ad.warmup()
        assert ad._calibrated_ar_step_ms == pytest.approx(51.0)
        assert ad.sched.ema_ar_step_ms == pytest.approx(51.0)
        assert ad.sched.guard_ms == pytest.approx(22.0)

        # Fix C: Worker-side bounded-deferral guard on tight-slack 1024px DiT (`slack=500`, `est_dit_ms=19000`, `dit_steps=20`).
        acks: list[dict[str, Any]] = []
        ps = ad._make_dit_preempt_session(
            "dit_1024",
            {"dit_slo_intact": True, "dit_slo_slack_ms": 500.0, "est_dit_ms": 19000.0, "dit_steps": 20},
            (1024, 1024),
            poll_preempt_cmds=lambda: [],
            emit_preempt_ack=acks.append,
        )
        assert ps.policy.dit_budget is not None and ps.policy.dit_budget.dit_slo_intact is True
        # Early in 1024px DiT (`rem ~ 19000 > 5000`): polling open; BOTH intact and non-intact AR admitted!
        assert ps.can_poll() is True
        assert ps.can_admit({"ctx_id": "ar_ok", "max_ar_tokens": 32, "_slo_intact": True, "_slo_budget_ms": 2800.0}) is True
        assert ps.can_admit({"ctx_id": "ar_dead", "max_ar_tokens": 32, "_slo_intact": False, "_slo_budget_ms": 2800.0}) is True

        # Late in 1024px DiT (17 of 20 steps done @ 950 ms/step -> `rem = 2850 ms`):
        # Polling stays open (`2850 > 125`) so `can_admit` evaluates per-AR bounds:
        # - Intact: `min(3500, 0.5*budget)` -> text (125) & 512px-image (1400) admit; large (3000) defers.
        # - Non-intact: `min(5000, 0.8*budget)` -> text (200) & 512px-image (2240) admit; large (4800) defers.
        ad.sched.step_times_ms = [950.0] * 17
        assert ps.can_poll() is True
        assert ps.can_admit({"ctx_id": "ar_ok_txt", "max_ar_tokens": 32, "_slo_intact": True, "_slo_budget_ms": 250.0}) is True
        assert ps.can_admit({"ctx_id": "ar_ok_img512", "max_ar_tokens": 32, "_slo_intact": True, "_slo_budget_ms": 2800.0}) is True
        assert ps.can_admit({"ctx_id": "ar_ok_big", "max_ar_tokens": 32, "_slo_intact": True, "_slo_budget_ms": 6000.0}) is False
        assert ps.can_admit({"ctx_id": "ar_dead_txt", "max_ar_tokens": 32, "_slo_intact": False, "_slo_budget_ms": 250.0}) is True
        assert ps.can_admit({"ctx_id": "ar_dead_img512", "max_ar_tokens": 32, "_slo_intact": False, "_slo_budget_ms": 2800.0}) is True
        assert ps.can_admit({"ctx_id": "ar_dead_big", "max_ar_tokens": 32, "_slo_intact": False, "_slo_budget_ms": 6000.0}) is False

        # Very late (`19/20` -> `rem = 950 ms`): non-intact 512px (`max_defer=2240`) defers cleanly while text (`200`) admits.
        ad.sched.step_times_ms = [950.0] * 19
        assert ps.can_admit({"ctx_id": "ar_dead_img512_late", "max_ar_tokens": 32, "_slo_intact": False, "_slo_budget_ms": 2800.0}) is False
        assert ps.can_admit({"ctx_id": "ar_dead_txt_late", "max_ar_tokens": 32, "_slo_intact": False, "_slo_budget_ms": 250.0}) is True

        # Final step completed (`20/20` -> `rem = 0 <= 125`): polling closes and even text-only intact AR defers.
        ad.sched.step_times_ms = [950.0] * 20
        assert ps.can_poll() is False
        assert ps.can_admit({"ctx_id": "ar_ok_done", "max_ar_tokens": 32, "_slo_intact": True, "_slo_budget_ms": 250.0}) is False

        # Fix C Bypass 2 (worker `remaining_wall_ms`): overrunning DiT with remaining steps MUST NOT falsely clamp to 0.0!
        ad.sched.step_times_ms = [950.0] * 10
        ps_overrun = ad._make_dit_preempt_session(
            "dit_overrun",
            {"dit_slo_intact": True, "dit_slo_slack_ms": 500.0, "est_dit_ms": 50.0, "dit_steps": 20},
            (1024, 1024),
            poll_preempt_cmds=lambda: [],
            emit_preempt_ack=acks.append,
        )
        time.sleep(0.06)
        assert ps_overrun.can_poll() is True
        assert ps_overrun.can_admit({"ctx_id": "ar_over_intact", "max_ar_tokens": 32, "_slo_intact": True, "_slo_budget_ms": 6000.0}) is True
        assert ps_overrun.can_admit({"ctx_id": "ar_over_dead", "max_ar_tokens": 32, "_slo_intact": False, "_slo_budget_ms": 6000.0}) is True

        # Step-0 overrunning DiT (`step_times_ms == []`, 0 of 20 steps completed yet) MUST ALSO return > 5000 ms
        # (not 1000 ms, which would trap intact/non-intact image ARs with max_defer_ms in 1400..4800 ms!).
        ad.sched.step_times_ms = []
        ps_overrun_step0 = ad._make_dit_preempt_session(
            "dit_overrun_s0",
            {"dit_slo_intact": True, "dit_slo_slack_ms": 500.0, "est_dit_ms": 50.0, "dit_steps": 20},
            (1024, 1024),
            poll_preempt_cmds=lambda: [],
            emit_preempt_ack=acks.append,
        )
        time.sleep(0.06)
        assert ps_overrun_step0.can_poll() is True
        assert ps_overrun_step0.can_admit({"ctx_id": "ar_over_s0_intact", "max_ar_tokens": 32, "_slo_intact": True, "_slo_budget_ms": 6000.0}) is True
        assert ps_overrun_step0.can_admit({"ctx_id": "ar_over_s0_dead", "max_ar_tokens": 32, "_slo_intact": False, "_slo_budget_ms": 6000.0}) is True
        # Explicit `_slo_budget_ms=None` degrades gracefully to 6000 ms default instead of crashing with TypeError.
        assert ps_overrun_step0.can_admit({"ctx_id": "ar_over_s0_none", "max_ar_tokens": 32, "_slo_intact": False, "_slo_budget_ms": None}) is True

        # Zeroed `step_times_ms` (e.g. AR stall over-subtract) falls back to `rem_steps * (est_dit_ms / total_dit_steps)`.
        ad.sched.step_times_ms = [0.0] * 10
        ps_zero_steps = ad._make_dit_preempt_session(
            "dit_zero_steps",
            {"dit_slo_intact": True, "dit_slo_slack_ms": 500.0, "est_dit_ms": 19000.0, "dit_steps": 20},
            (1024, 1024),
            poll_preempt_cmds=lambda: [],
            emit_preempt_ack=acks.append,
        )
        assert ps_zero_steps.can_admit({"ctx_id": "ar_zero_steps", "max_ar_tokens": 32, "_slo_intact": False, "_slo_budget_ms": 6000.0}) is True

        # Malformed empty `est_dit_ms=""` does not crash `_make_dit_preempt_session`.
        ad.sched.step_times_ms = []
        ps_empty_est = ad._make_dit_preempt_session(
            "dit_empty_est",
            {"dit_slo_intact": True, "dit_slo_slack_ms": 500.0, "est_dit_ms": ""},
            (512, 512),
            poll_preempt_cmds=lambda: [],
            emit_preempt_ack=acks.append,
        )
        assert ps_empty_est.can_poll() is False

        # Strict VMM quota headroom check MUST remain FIRST and UNCONDITIONAL even for intact/non-intact AR mid-1024px DiT!
        ad.sched.step_times_ms = []
        ad._is_strict_vmm_quota_mode = lambda: True  # type: ignore[method-assign]
        ad._has_mid_dit_vmm_headroom_for_ar = lambda _msg, enclosing_ctx_id="": False  # type: ignore[method-assign]
        ps_vmm = ad._make_dit_preempt_session(
            "dit_1024_q",
            {"dit_slo_intact": True, "dit_slo_slack_ms": 500.0, "est_dit_ms": 19000.0, "dit_steps": 20},
            (1024, 1024),
            poll_preempt_cmds=lambda: [],
            emit_preempt_ack=acks.append,
        )
        assert ps_vmm.can_admit({"ctx_id": "ar_vmm", "max_ar_tokens": 32, "_slo_intact": True, "_slo_budget_ms": 250.0}) is False
        assert ps_vmm.can_admit({"ctx_id": "ar_vmm_dead", "max_ar_tokens": 32, "_slo_intact": False, "_slo_budget_ms": 250.0}) is False

        # Fix 1: `BagelArTurnAdmitter.on_complete` emits `"ar_compute_ms"` matching `task.dit_stall_charge_ms`.
        ar_sess = BagelSessionContext({"kv_lens": [4], "ropes": [4], "past_key_values": cache_cls(4)})
        done_task = ArDecodeTask(
            req_id="c_ack1", kv_cache=ar_sess.main_ctx["past_key_values"], curr_tokens=None, pos_ids=None,
            max_tokens=2, end_token_id=None, tpot_slo_ms=101.4,
            generated_token_ids=[1, 2], token_timestamps_s=[10.0, 10.05], arrival_time_s=9.95,
            max_batch_width=2, dit_stall_charge_ms=137.45,
        )
        ps.admitter.on_complete(done_task, ("c_ack1", "ar_ack1", ar_sess))
        assert len(acks) == 1
        assert acks[0]["ar_compute_ms"] == pytest.approx(137.45)
    finally:
        ad.close()

    # Fix 1 on InternVL-U: `_serve_preempted_wave` includes `ar_compute_ms` in ack payload.
    pipe_iv = SimpleNamespace(
        processor=SimpleNamespace(image_gen_processor=SimpleNamespace(merge_size=1, patch_size=1)),
        image_pipeline=SimpleNamespace(scheduler=None),
        generation_decoder=None, vlm=None, vae=None,
    )
    pol_iv = EnginePolicyConfig.from_preset("morphserve", num_gpus=1, model_family="internvl_u", use_tripool_vmm=False, use_expert_pager=False)
    ad_iv = InternVLUCPTGAdapter(rank=0, policy=pol_iv, bench_root=tmp_path, pipeline=pipe_iv, device=torch.device("cpu"))
    try:
        def _slow_batch(cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
            time.sleep(0.01)
            return [{"text": "hi", "tokens": 2, "ttft_ms": 10.0, "tpots_ms": [5.0], "kv_bytes": 64} for _ in cmds]

        ad_iv.decode_ar_batch = _slow_batch  # type: ignore[method-assign]
        iv_acks: list[dict[str, Any]] = []
        n_srv = ad_iv._serve_preempted_wave(
            [{"cmd_id": "iv1", "ctx_id": "c1"}, {"cmd_id": "iv2", "ctx_id": "c2"}],
            iv_acks.append,
        )
        assert n_srv == 2 and len(iv_acks) == 2
        assert all("ar_compute_ms" in a and float(a["ar_compute_ms"]) > 0.0 for a in iv_acks)
    finally:
        ad_iv.close()


def test_bagel_ar_turn_admitter_never_mutates_caller_cmd_and_caps_defers(tmp_path: Path) -> None:
    """`BagelArTurnAdmitter.should_defer_admit_oom` must track deferrals privately without
    mutating the caller's `cmd` dict, and cap retries at 2 per command."""
    from copy import deepcopy
    from morphserve.models.bagel_adapter import BagelArTurnAdmitter, _BagelCtxSnapshot
    from morphserve.vmm import VmmOutOfMemoryError

    torch = pytest.importorskip("torch")
    pipe, cache_cls = _build_bagel_stub(torch)
    pol = EnginePolicyConfig.from_preset("morphserve", num_gpus=1, use_tripool_vmm=False, use_expert_pager=False)
    ad = BagelCPTGAdapter(
        rank=0, policy=pol, bench_root=tmp_path, pipeline=pipe, naive_cache_cls=cache_cls, device=torch.device("cpu")
    )
    try:
        admitter = BagelArTurnAdmitter(ad, enclosing_ctx_id="dit0", strict_vmm_quota=True)
        cmd = {"cmd_id": "ar_immut_1", "ctx_id": "c_immut", "prompt": "hello", "max_ar_tokens": 4}
        before = deepcopy(cmd)

        assert admitter.should_defer_admit_oom(cmd, VmmOutOfMemoryError("vmm full")) is True
        assert cmd == before and "_preempt_oom_defer_count" not in cmd
        assert admitter.oom_defer_count(cmd) == 1

        assert admitter.should_defer_admit_oom(cmd, VmmOutOfMemoryError("vmm full")) is True
        assert cmd == before and "_preempt_oom_defer_count" not in cmd
        assert admitter.oom_defer_count(cmd) == 2

        assert admitter.should_defer_admit_oom(cmd, VmmOutOfMemoryError("vmm full")) is False
        assert cmd == before and "_preempt_oom_defer_count" not in cmd

        # Bonus Fowler Data Clump check: `_snapshot_ctx_state` returns typed `_BagelCtxSnapshot`
        snap = admitter._snapshot_ctx_state("c_immut")
        assert isinstance(snap, _BagelCtxSnapshot)
        assert snap.had_entry is False
    finally:
        ad.close()


def test_bagel_and_internvlu_respect_vllm_cumem_empty_cache_suppression(tmp_path: Path) -> None:
    """When `vllm_cumem` allocator scope is active on `HbmBudgetCoordinator`, non-OOM
    `BagelCPTGAdapter` and `InternVLUCPTGAdapter` paths MUST suppress `empty_cache()`."""
    from morphserve.vmm import FakeGpuDeviceProbe, HbmBudgetCoordinator

    torch = pytest.importorskip("torch")

    # 1) BagelCPTGAdapter non-OOM paths suppress empty_cache under `vllm_cumem`
    pipe_b, cache_cls = _build_bagel_stub(torch)
    pol_b = EnginePolicyConfig.from_preset(
        "monolithic_dp", num_gpus=1, use_tripool_vmm=False, use_expert_pager=False, gpu_memory_quota_mib=35840.0
    )
    probe_b = FakeGpuDeviceProbe(total_mib=40_442.0, free_mib=10_000.0, allocated_mib=10_000.0, reserved_mib=11_500.0, is_cuda=True)
    ad_b = BagelCPTGAdapter(
        rank=0, policy=pol_b, bench_root=tmp_path, pipeline=pipe_b, naive_cache_cls=cache_cls, cuda_probe=probe_b
    )
    try:
        ad_b._quota_constrained = True
        with ad_b.budget.allocator_scope("vllm_cumem"):
            ad_b._maybe_empty_cache(min_unused_mib=256)
            ad_b.release_context("nonexistent_ctx", defrag=True)
            ad_b._drop_unused_gen_rank_modules()
        assert probe_b.empty_cache_calls == 0
        assert sum(ad_b.budget.allocator.suppressed_empty_cache_by_reason.values()) >= 2
    finally:
        ad_b.close()

    # 2) InternVLUCPTGAdapter owns `self.budget` (`HbmBudgetCoordinator`), suppresses non-OOM empty_cache
    #    under `vllm_cumem`, and routes `set_per_process_memory_fraction` through `budget`!
    pipe_iv = _build_internvlu_stub(torch)
    pol_iv = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=1,
        model_family="internvl_u",
        use_tripool_vmm=False,
        use_expert_pager=False,
        gpu_memory_quota_mib=12288.0,
    )
    probe_iv = FakeGpuDeviceProbe(total_mib=40_960.0, free_mib=20_000.0, allocated_mib=3_000.0, reserved_mib=4_000.0, is_cuda=True)
    ad_iv = InternVLUCPTGAdapter(
        rank=0, policy=pol_iv, bench_root=tmp_path, pipeline=pipe_iv, cuda_probe=probe_iv
    )
    try:
        assert isinstance(ad_iv.budget, HbmBudgetCoordinator)
        with ad_iv.budget.allocator_scope("vllm_cumem"):
            ad_iv._maybe_empty_cache(min_unused_mib=256)
            ad_iv.release_context("nonexistent_iv")
            ad_iv.reset_peak_memory_stats()
        assert probe_iv.empty_cache_calls == 0
        assert sum(ad_iv.budget.allocator.suppressed_empty_cache_by_reason.values()) >= 3

        # Outside `vllm_cumem`, release_context and _maybe_empty_cache route through budget -> probe
        ad_iv.release_context("nonexistent_iv")
        assert probe_iv.empty_cache_calls == 1
    finally:
        ad_iv.close()


# ==================== Workstream 4 Regressions: Q13, BUG-03, PERF-1, InternVL-U ====================


def test_q13_transactional_ar_microbatch_rollback_and_zero_cmd_mutation(tmp_path: Path) -> None:
    """Q13: AR microbatch OOM (B==1 and B>1) rolls back ALL items to pre-`prepare_turn` snapshots
    with ZERO mutation of caller `cmd` dicts (no `_skip_prepare` injected), across both BAGEL & InternVL-U."""
    from copy import deepcopy

    torch = pytest.importorskip("torch")
    from morphserve.vmm import VmmOutOfMemoryError

    # 1) BAGEL: B==1 and B==2 OOM rollback + zero caller dict mutation
    pipe_b, cache_cls = _build_bagel_stub(torch)
    pol_b = EnginePolicyConfig.from_preset(
        "monolithic_dp",
        num_gpus=1,
        use_tripool_vmm=False,
        use_expert_pager=False,
        use_scoped_vae=False,
        kv_eviction_mode="recompute",
    )
    ad_b = BagelCPTGAdapter(
        rank=0, policy=pol_b, bench_root=tmp_path, pipeline=pipe_b, naive_cache_cls=cache_cls, device=torch.device("cpu")
    )
    try:
        # Establish baseline turn on s_exist
        ad_b.prepare_turn("s_exist", {"prompt": "initial context"})
        s_exist = ad_b._ctx_store["s_exist"]
        base_seq = s_exist.main_seq_len()
        base_kv = list(s_exist.main_ctx["kv_lens"])  # type: ignore[index]
        base_rep = len(s_exist.replay_events)
        assert base_seq > 0 and base_rep > 0

        # B == 1 OOM during AR step
        pipe_b.bagel.language_model.model.fail_ar_oom = True
        cmd1 = {"ctx_id": "s_exist", "prompt": "turn 2 will fail", "max_ar_tokens": 2}
        cmd1_copy = deepcopy(cmd1)
        with pytest.raises(VmmOutOfMemoryError):
            ad_b.decode_ar_batch([cmd1])
        assert cmd1 == cmd1_copy and "_skip_prepare" not in cmd1
        assert s_exist.main_seq_len() == base_seq
        assert list(s_exist.main_ctx["kv_lens"]) == base_kv  # type: ignore[index]
        assert len(s_exist.replay_events) == base_rep

        # B == 2 (existing + brand new ctx) OOM during decode: existing rolls back AND new ctx is popped!
        cmd_a = {"ctx_id": "s_exist", "prompt": "batch item 0", "max_ar_tokens": 2}
        cmd_b = {"ctx_id": "s_brand_new", "prompt": "batch item 1", "max_ar_tokens": 2}
        cmd_a_copy, cmd_b_copy = deepcopy(cmd_a), deepcopy(cmd_b)
        with pytest.raises(VmmOutOfMemoryError):
            ad_b.decode_ar_batch([cmd_a, cmd_b])
        assert cmd_a == cmd_a_copy and "_skip_prepare" not in cmd_a
        assert cmd_b == cmd_b_copy and "_skip_prepare" not in cmd_b
        assert s_exist.main_seq_len() == base_seq
        assert len(s_exist.replay_events) == base_rep
        assert "s_brand_new" not in ad_b._ctx_store

        # Retry after clearing OOM succeeds cleanly without duplicate prompt tokens/replay events
        pipe_b.bagel.language_model.model.fail_ar_oom = False
        outs = ad_b.decode_ar_batch([cmd_a, cmd_b])
        assert len(outs) == 2 and all(o["tokens"] >= 1 for o in outs)
        assert cmd_a == cmd_a_copy and cmd_b == cmd_b_copy
        assert "s_brand_new" in ad_b._ctx_store
    finally:
        ad_b.close()

    # 2) InternVL-U: transactional history/context rollback on mid-batch OOM
    pipe_iv = _build_internvlu_stub(torch)
    pol_iv = EnginePolicyConfig.from_preset(
        "monolithic_dp",
        num_gpus=1,
        model_family="internvl_u",
        use_tripool_vmm=False,
        use_expert_pager=False,
        use_scoped_vae=False,
    )
    ad_iv = InternVLUCPTGAdapter(
        rank=0, policy=pol_iv, bench_root=tmp_path, pipeline=pipe_iv, device=torch.device("cpu")
    )
    try:
        ad_iv.prepare_turn("iv_exist", {"prompt": "seed turn", "prepare_for_dit": False})
        ad_iv._ctx_store["iv_exist"]["history"] = [("seed turn", "seed reply")]
        orig_hist = list(ad_iv._ctx_store["iv_exist"]["history"])

        # Force OOM on the 2nd item of a prepare_for_dit batch AFTER item 0 already appended to history!
        orig_decode = ad_iv.decode_ar
        call_n = {"n": 0}

        def _fail_second_decode(ctx_id: str, max_tokens: int) -> dict[str, Any]:
            call_n["n"] += 1
            if call_n["n"] == 2:
                raise RuntimeError("CUDA out of memory during item 1 decode")
            return orig_decode(ctx_id, max_tokens)

        ad_iv.decode_ar = _fail_second_decode  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="out of memory"):
            ad_iv.decode_ar_batch(
                [
                    {"ctx_id": "iv_exist", "prompt": "turn 2", "max_ar_tokens": 2, "prepare_for_dit": True, "height": 32, "width": 32},
                    {"ctx_id": "iv_new", "prompt": "new turn", "max_ar_tokens": 2, "prepare_for_dit": True, "height": 32, "width": 32},
                ]
            )
        # Item 0's history MUST be rolled back to orig_hist, and newly created iv_new MUST be popped!
        assert ad_iv._ctx_store["iv_exist"]["history"] == orig_hist
        assert "iv_new" not in ad_iv._ctx_store
    finally:
        ad_iv.close()


def test_bug03_cow_vmm_va_lifecycle_and_direct_swapped_safety(tmp_path: Path) -> None:
    """BUG-03:
    (1) `fork_cfg_text` / `fork_cfg_img_from_main` / `rebind_cow_branches` register CoW children on `VmmNaiveCache` parents;
    (2) `rebind_cow_branches` also rebinds `cfg_img_ctx` aliasing `main_ctx` VAs even when `cfg_text_prefix_len > 0`;
    (3) `BagelSessionContext.swap_out` refuses VMM-only swap when `cfg_text_ctx` has diverged private tokens;
    (4) `collect_bagel_stream_views(..., include_cfg_text_dup=True, allow_vmm_host_swapped=True)` refuses unmapped CUDA views."""
    del tmp_path
    torch = pytest.importorskip("torch")
    from morphserve.models.bagel_context import (
        BagelSessionContext,
        collect_bagel_stream_views,
    )
    from morphserve.models.base import NeedsMainThreadRecomputeError
    from morphserve.vmm.kv_cache import VmmNaiveCache

    class _MockVmmParentCache(VmmNaiveCache):
        def __init__(self, seq_len: int = 4) -> None:
            super().__init__(num_layers=1, vmm=None)
            self.key_cache[0] = torch.arange(seq_len * 2, dtype=torch.float32).reshape(seq_len, 1, 2)
            self.value_cache[0] = torch.arange(seq_len * 2, dtype=torch.float32).reshape(seq_len, 1, 2)
            self.registered_children: list[tuple[Any, int]] = []
            self.swap_out_async_calls = 0
            self._mock_swapped = False

        @property
        def is_swapped(self) -> bool:  # type: ignore[override]
            return self._mock_swapped

        def mapped_bytes(self) -> int:
            return 0 if self._mock_swapped else 64

        def register_cow_child(self, child: Any, prefix_len: int) -> None:
            self.registered_children.append((child, int(prefix_len)))

        def swap_out_async(self, **_kw: Any) -> int:
            self.swap_out_async_calls += 1
            self._mock_swapped = True
            return 64

        def collect_direct_stream_views(self) -> tuple[list[Any], list[Any]]:
            buf = torch.zeros((32,), dtype=torch.uint8)
            return [([4, 1, 2], "float32", 32, [4, 1, 2], "float32", 32)], [buf, buf]

    class _SimpleAuxCache:
        def __init__(self, n_layers: int = 1) -> None:
            self.num_layers = n_layers
            self.key_cache: dict[int, Any] = {i: None for i in range(n_layers)}
            self.value_cache: dict[int, Any] = {i: None for i in range(n_layers)}

    # (1) fork_cfg_text & fork_cfg_img_from_main register CoW children on VmmNaiveCache parent
    parent_pkv = _MockVmmParentCache(seq_len=4)
    main_ctx = {"past_key_values": parent_pkv, "kv_lens": [4], "ropes": [4]}
    sess = BagelSessionContext(main_ctx=main_ctx)
    assert sess.fork_cfg_text(_SimpleAuxCache, use_cow=True) == 4
    sess.fork_cfg_img_from_main(_SimpleAuxCache, use_cow=True)
    assert sess.cfg_text_ctx is not None and sess.cfg_img_ctx is not None
    assert len(parent_pkv.registered_children) == 2
    assert parent_pkv.registered_children[0] == (sess.cfg_text_ctx["past_key_values"], 4)
    assert parent_pkv.registered_children[1] == (sess.cfg_img_ctx["past_key_values"], 4)

    # (2) rebind_cow_branches rebinds BOTH cfg_text_ctx AND aliasing cfg_img_ctx even when cfg_text_prefix_len > 0
    new_k = torch.full((6, 1, 2), 9.0, dtype=torch.float32)
    new_v = torch.full((6, 1, 2), 7.0, dtype=torch.float32)
    old_img_ptr = sess.cfg_img_ctx["past_key_values"].key_cache[0].data_ptr()
    parent_pkv.key_cache[0] = new_k
    parent_pkv.value_cache[0] = new_v
    sess.rebind_cow_branches(use_cow=True)
    assert sess.cfg_text_ctx["past_key_values"].key_cache[0].data_ptr() == new_k.data_ptr()
    assert sess.cfg_img_ctx["past_key_values"].key_cache[0].data_ptr() == new_k.data_ptr()
    assert sess.cfg_img_ctx["past_key_values"].key_cache[0].data_ptr() != old_img_ptr

    # (3) swap_out refuses VMM-only swap when cfg_text_ctx has diverged private tokens (> prefix_len),
    #     even with cfg_img_ctx=None and an isinstance(VmmNaiveCache) parent!
    sess.cfg_img_ctx = None
    sess.cfg_text_ctx["past_key_values"].key_cache[0] = torch.cat(
        [sess.cfg_text_ctx["past_key_values"].key_cache[0], torch.ones((2, 1, 2), dtype=torch.float32)], dim=0
    )
    sess.cfg_text_ctx["past_key_values"].value_cache[0] = torch.cat(
        [sess.cfg_text_ctx["past_key_values"].value_cache[0], torch.ones((2, 1, 2), dtype=torch.float32)], dim=0
    )
    sess.cfg_text_ctx["kv_lens"] = [6]
    reclaimed, used_bundle = sess.swap_out(vmm=object(), use_cow=True, pin_memory=False)
    assert reclaimed > 0
    assert used_bundle is True
    assert parent_pkv.swap_out_async_calls == 0

    # Pure CoW cfg_text_ctx (no diverged tokens, cfg_img_ctx=None) DOES allow VMM-only swap_out_async!
    pure_pkv = _MockVmmParentCache(seq_len=4)
    pure_sess = BagelSessionContext(main_ctx={"past_key_values": pure_pkv, "kv_lens": [4], "ropes": [4]})
    pure_sess.fork_cfg_text(_SimpleAuxCache, use_cow=True)
    reclaimed_pure, used_bundle_pure = pure_sess.swap_out(vmm=object(), use_cow=True, pin_memory=False)
    assert reclaimed_pure == 64
    assert used_bundle_pure is False
    assert pure_pkv.swap_out_async_calls == 1

    # (4) collect_bagel_stream_views refuses unmapped cfg_text views when main_ctx is VMM-swapped
    swapped_pkv = _MockVmmParentCache(seq_len=4)
    swapped_pkv._mock_swapped = True
    swapped_main = {"past_key_values": swapped_pkv, "kv_lens": [4], "ropes": [4]}
    aux_cfg = _SimpleAuxCache(1)
    aux_cfg.key_cache[0] = torch.ones((4, 1, 2), dtype=torch.float32)
    aux_cfg.value_cache[0] = torch.ones((4, 1, 2), dtype=torch.float32)
    swapped_sess = BagelSessionContext(
        main_ctx=swapped_main,
        cfg_text_ctx={"past_key_values": aux_cfg, "kv_lens": [4], "ropes": [4]},
        cfg_text_prefix_len=4,
    )
    with pytest.raises(NeedsMainThreadRecomputeError):
        collect_bagel_stream_views(
            swapped_sess, include_cfg_text_dup=True, device=torch.device("cpu"), allow_vmm_host_swapped=True
        )


def test_perf1_gpu_loopback_skips_cpu_copy_when_replay_disabled(tmp_path: Path) -> None:
    """PERF-1: When `kv_eviction_mode != 'recompute'` (`rec_replay=False`), GPU-loopback paths MUST NOT
    trigger a synchronous `.detach().cpu()` copy of `session.last_img_u8`."""
    torch = pytest.importorskip("torch")
    from morphserve.models.bagel_context import BagelSessionContext

    pipe, cache_cls = _build_bagel_stub(torch)
    pol = EnginePolicyConfig.from_preset(
        "monolithic_dp",
        num_gpus=1,
        use_tripool_vmm=False,
        use_expert_pager=False,
        use_scoped_vae=False,
        kv_eviction_mode="swap",
    )
    ad = BagelCPTGAdapter(
        rank=0, policy=pol, bench_root=tmp_path, pipeline=pipe, naive_cache_cls=cache_cls, device=torch.device("cpu")
    )
    try:
        cpu_calls = {"n": 0}

        class _SpyImgTensor:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def detach(self) -> "_SpyImgTensor":
                return self

            def cpu(self) -> Any:
                cpu_calls["n"] += 1
                return self._inner

        img_t = _SpyImgTensor(torch.zeros((3, 16, 16), dtype=torch.uint8))
        sess = BagelSessionContext(
            main_ctx={"past_key_values": cache_cls(2), "kv_lens": [0], "ropes": [0]},
            last_img_u8=img_t,
        )
        ad._ctx_store["s_perf1"] = sess
        # Stub out image/text updates so we isolate the loopback replay-gating logic
        ad._update_image_ctx = lambda *a, **kw: None  # type: ignore[method-assign]
        ad._update_text_ctx = lambda *a, **kw: None  # type: ignore[method-assign]

        ad._kv_recompute_enabled = lambda: False  # type: ignore[method-assign]
        ad._apply_dit_turn_images_and_prompt(
            sess,
            {"prompt": "edit image", "use_prev_image": True, "prepare_for_dit": True},
            can_run_vae=True,
            prep_dit=True,
        )
        assert cpu_calls["n"] == 0

        # When rec_replay=True, replay snapshot DOES capture `.detach().cpu()`
        ad._kv_recompute_enabled = lambda: True  # type: ignore[method-assign]
        ad._apply_dit_turn_images_and_prompt(
            sess,
            {"prompt": "edit image", "use_prev_image": True, "prepare_for_dit": True},
            can_run_vae=True,
            prep_dit=True,
        )
        assert cpu_calls["n"] == 1
    finally:
        ad.close()


def test_internvlu_allocator_controller_ar_only_pack_and_bridge_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify InternVL-U Workstream 4 fixes:
    (1) `bind_runtime_resources` wires `vmm.set_allocator_controller(budget.allocator)`;
    (2) AR-only `pack_state`/`unpack_state` and `InternVLUAdapter` transfer views work without `diff_inp`;
    (3) `unpack_internvlu_bridge_state` accepts raw `bytes` and unknown dtypes (e.g. `float64`) round-trip."""
    torch = pytest.importorskip("torch")
    import morphserve.models.internvl_u_adapter as ivlu_mod
    from morphserve.models.internvl_u_adapter import (
        InternVLUAdapter,
        InternVLUCPTGAdapter,
        pack_internvlu_bridge_state,
        unpack_internvlu_bridge_state,
    )

    # (3) Bridge pack/unpack with float64 + raw bytes input
    src_bridge = {
        "f64_tensor": torch.tensor([[1.5, -2.25]], dtype=torch.float64),
        "small_idx": torch.tensor([1, 2], dtype=torch.int64),
        "empty_t": torch.empty((0, 4), dtype=torch.float32),
        "opt_none": None,
    }
    b_meta, b_flat = pack_internvlu_bridge_state(src_bridge, device=torch.device("cpu"))
    raw_bytes = bytes(b_flat.tolist())
    rebuilt = unpack_internvlu_bridge_state(b_meta, raw_bytes)
    assert rebuilt["f64_tensor"].dtype == torch.float64
    assert torch.equal(rebuilt["f64_tensor"], src_bridge["f64_tensor"])
    assert torch.equal(rebuilt["small_idx"], src_bridge["small_idx"])
    assert rebuilt["empty_t"].shape == (0, 4)
    assert rebuilt["opt_none"] is None

    # (2) AR-only pack_state / unpack_state + InternVLUAdapter transfer views (no `diff_inp`)
    pipe = _build_internvlu_stub(torch)
    pol_no_vmm = EnginePolicyConfig.from_preset(
        "monolithic_dp",
        num_gpus=1,
        model_family="internvl_u",
        use_tripool_vmm=False,
        use_expert_pager=False,
        use_scoped_vae=False,
    )
    ad = InternVLUCPTGAdapter(
        rank=0, policy=pol_no_vmm, bench_root=tmp_path, pipeline=pipe, device=torch.device("cpu")
    )
    try:
        ad.prepare_turn("ar_only", {"prompt": "hello ar", "prepare_for_dit": False})
        ad._ctx_store["ar_only"]["history"] = [("q0", "a0")]
        packed = ad.pack_state("ar_only")
        assert packed.meta["has_diff_inp"] is False
        assert packed.logical_bytes > 0
        restored_b = ad.unpack_state("ar_only_dst", packed.meta, packed.payload)
        assert restored_b == packed.logical_bytes
        assert "diff_inp" not in ad._ctx_store["ar_only_dst"]
        assert ad._ctx_store["ar_only_dst"]["history"] == [("q0", "a0")]
    finally:
        ad.close()

    backend = InternVLUAdapter(rank=0, policy=pol_no_vmm, bench_root=tmp_path, pipeline=pipe, device=torch.device("cpu"))
    try:
        backend.prepare_turn("ar_seam", {"prompt": "seam ar", "prepare_for_dit": False})
        exp_lease = backend.export_transfer_views("ar_seam", include_cfg_dup=False, streaming=False)
        assert exp_lease.meta["has_diff_inp"] is False and exp_lease.views == []
        imp_lease = backend.import_transfer_views("ar_seam_dst", exp_lease.meta, raw_payload=b"", streaming=False)
        assert imp_lease.commit is not None
        assert imp_lease.commit() == exp_lease.meta["logical_bytes"]
        assert backend.has_context("ar_seam_dst") and "diff_inp" not in backend._inner._ctx_store["ar_seam_dst"]
    finally:
        backend.close()

    # (1) InternVLUCPTGAdapter.bind_runtime_resources wires `set_allocator_controller(budget.allocator)`
    wired_ctrls: list[Any] = []

    class _FakeVmmWithCtrl:
        def __init__(self, **_kw: Any) -> None:
            pass

        def set_allocator_controller(self, ctrl: Any) -> None:
            wired_ctrls.append(ctrl)

        def set_scoped_torch_hooks(self, *, pt_quota_fraction: float | None = None, pre_scope_hwm_cb: Any = None) -> None:
            del pt_quota_fraction, pre_scope_hwm_cb

        def stats_dict(self) -> dict[str, Any]:
            return {"physical_pool_bytes": 6688 * 1024 * 1024, "kv_free_bytes": 32 * 1024 * 1024}

        def shutdown(self) -> None:
            pass

    monkeypatch.setattr(ivlu_mod, "TriPoolVMM", _FakeVmmWithCtrl)
    monkeypatch.setattr(
        ivlu_mod,
        "compute_internvlu_memory_plan",
        lambda **_kw: {
            "quota_constrained": True,
            "quota_mib": 12288.0,
            "usable_quota_mib": 10752.0,
            "super_pool_mib": 6656,
            "fine_kv_pool_mib": 32,
            "vmm_physical_pool_mib": 6688,
            "pytorch_cap_mib": 4064.0,
            "pytorch_memory_fraction": 0.10049,
            "allow_overflow": False,
        },
    )
    ad_vmm = InternVLUCPTGAdapter.__new__(InternVLUCPTGAdapter)
    ad_vmm.rank = 0
    ad_vmm.cuda_device_index = 0
    ad_vmm.policy = EnginePolicyConfig.from_preset(
        "morphserve", num_gpus=1, model_family="internvl_u", gpu_memory_quota_mib=12288.0
    )
    ad_vmm._init_gpu_lifecycle_state()
    ad_vmm.device = "cpu"
    ad_vmm.pager = None
    ad_vmm.vlm_pager = None
    ad_vmm.vlm_naive_offloader = None
    ad_vmm._is_cuda_device = lambda: False  # type: ignore[method-assign]
    ad_vmm.bind_runtime_resources()
    assert len(wired_ctrls) == 1
    assert wired_ctrls[0] is ad_vmm.budget.allocator



