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


def test_bagel_real_interface_ar_dit_and_kv_recompute(tmp_path: Path) -> None:
    """Exercise the real `BagelPipeline` protocol path (`prepare_prompts`, `forward_cache_update_text`,
    `prepare_start_tokens`, `_forward_single(prepare_only=True)`, `bagel.generate_image`, `vae.decode`,
    `BagelExecutionInterceptor`, and `kv_eviction_mode='recompute'`)."""
    from crossfade.models.vllm_quarantine import FallbackNavitOutput

    class _MiniLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_FakeBagelLayer() for _ in range(2)])
            self.lm_head = nn.Linear(16, 32, bias=False)

        def forward(
            self,
            *,
            packed_text_ids: torch.Tensor,
            query_lens: torch.Tensor,
            packed_query_position_ids: torch.Tensor,
            past_key_values: VmmKvCache,
            update_past_key_values: bool = True,
            is_causal: bool = True,
            mode: str = "und",
        ) -> FallbackNavitOutput:
            del query_lens, packed_query_position_ids, is_causal, mode
            bsz = int(packed_text_ids.shape[0])
            h = torch.ones(bsz, 16)
            if update_past_key_values:
                for lidx in range(2):
                    k = torch.ones(bsz, 2, 8)
                    v = torch.ones(bsz, 2, 8)
                    past_key_values.append_layer(lidx, k, v)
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
                old_k = pkv.key_cache[lidx]
                old_v = pkv.value_cache[lidx]
                nk = torch.ones(n_tok, 2, 8)
                nv = torch.ones(n_tok, 2, 8)
                pkv.key_cache[lidx] = nk if old_k is None else torch.cat([old_k, nk], dim=0)
                pkv.value_cache[lidx] = nv if old_v is None else torch.cat([old_v, nv], dim=0)
            return pkv

        def prepare_start_tokens(self, curr_kvlens, curr_rope, new_token_ids):
            return {
                "packed_start_tokens": torch.tensor([new_token_ids["bos_token_id"]], dtype=torch.long),
                "packed_query_position_ids": torch.tensor([curr_rope[0]], dtype=torch.long),
            }

        def generate_image(self, **kwargs):
            self.generate_calls += 1
            # h=w=2 (32px / 16), p=2, c=4 -> shape (1, 2*2*2*2, 4)
            lat = torch.zeros(1, 2 * 2, 2 * 2 * 4)
            return ([lat],)

        def forward(self, *a, **kw):
            return None

    class _MiniVae(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))

        def decode(self, lat: torch.Tensor) -> torch.Tensor:
            return torch.zeros(1, 3, 32, 32, dtype=lat.dtype, device=lat.device)

    class _MiniTok:
        def decode(self, ids: list[int]) -> str:
            return " ".join(f"tok{i}" for i in ids)

    class _RealLikeBagelPipe:
        def __init__(self) -> None:
            self.bagel = _MiniBagel()
            self.vae = _MiniVae()
            self.tokenizer = _MiniTok()
            self.new_token_ids = {"bos_token_id": 1, "eos_token_id": 2}
            self.scheduler = None
            self.scheduler_kwargs: dict[str, object] = {}
            self.device = torch.device("cpu")

        def _forward_single(self, req, sampling, prepare_only: bool = True):
            del req, prepare_only
            gp = type(
                "GP",
                (),
                {
                    "num_timesteps": sampling.num_inference_steps,
                    "timestep_shift": 3.0,
                    "cfg_text_scale": 4.0,
                    "cfg_img_scale": 1.5,
                    "cfg_interval": [0.4, 1.0],
                    "cfg_renorm_min": 0.0,
                    "cfg_renorm_type": "global",
                },
            )()
            return {
                "gen_params": gp,
                "image_shape": (32, 32),
                "gen_context": {"past_key_values": sampling.past_key_values},
                "cfg_text_context": {"past_key_values": getattr(sampling, "cfg_text_past_key_values", None)},
                "cfg_img_context": {"past_key_values": getattr(sampling, "cfg_img_past_key_values", None)},
                "generation_input": {},
                "cfg_text_packed_position_ids": None,
                "cfg_img_packed_position_ids": None,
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
    preempt = PreemptionController(cfg.preempt, num_layers=backend.num_dit_layers())
    backend.bind_runtime(vmm=None, budget=budget, preempt=preempt, pacer=None)
    try:
        ar = backend.run_ar(ctx_id="rb0", prompt="hello real bagel world", max_tokens=3)
        assert ar["status"] == "ok" and ar["text"] and ar["kv_bytes"] > 0

        # Trigger KV drop for recompute, then verify DiT replays prior text events before running.
        updates_before = len(pipe.bagel.text_updates)
        backend.mark_thinking("rb0")
        assert backend._get_session("rb0").dropped_for_recompute

        out_png = tmp_path / "out.png"
        dit = backend.run_dit(ctx_id="rb0", prompt="a serene pond", height=32, width=32, dit_steps=2, save_image_path=str(out_png))
        assert dit["status"] == "ok"
        assert pipe.bagel.generate_calls == 1
        assert len(pipe.bagel.text_updates) > updates_before + 1  # replay + current prompt
        assert out_png.is_file()
    finally:
        backend.close()
        preempt.close()


def test_bagel_demand_driven_cost_aware_eviction_no_eager_swap() -> None:
    """Verify Q10: `mark_thinking` never eagerly swaps; under pressure pure-text drops and image-bearing swaps."""
    from crossfade.runtime.vmm import TriPoolVmm

    pipe = _FakeBagelPipeline()
    cfg = ClusterConfig(
        model_family="bagel",
        vmm=VmmConfig(super_pool_mib=16, fine_kv_pool_mib=16, super_handle_mib=8, allow_overflow=False, kv_eviction_mode="cost_aware"),
        preempt=PreemptConfig(mode="layer_chunk"),
    )
    vmm = TriPoolVmm(cfg.vmm, device=0, simulated=True)
    backend = BagelBackend(rank=0, config=cfg, model_dir=Path("."), bench_root=Path("."), pipeline=pipe)
    budget = HbmBudgetManager(cfg.vmm, backend.memory_profile(), vmm=vmm)
    preempt = PreemptionController(cfg.preempt, num_layers=backend.num_dit_layers())
    backend.bind_runtime(vmm=vmm, budget=budget, preempt=preempt, pacer=None)
    try:
        t = torch.ones(4, 2, 16, dtype=torch.float32)
        s_txt = backend._get_session("s_text")
        s_txt.cache.append_layer(0, t, t)
        s_img = backend._get_session("s_img")
        s_img.has_encoded_image = True
        s_img.cache.append_layer(0, t, t)

        # mark_thinking must NOT eagerly swap out over PCIe.
        backend.mark_thinking("s_text")
        backend.mark_thinking("s_img")
        assert not s_txt.cache.is_swapped and not s_txt.dropped_for_recompute
        assert not s_img.cache.is_swapped and not s_img.dropped_for_recompute

        # Under HBM pressure: pure-text drops (zero PCIe) and image-bearing swaps.
        reclaimed = budget.reclaim_headroom(64 * 1024 * 1024)
        assert reclaimed > 0
        assert s_txt.dropped_for_recompute and not s_txt.cache.is_swapped
        assert s_img.cache.is_swapped and not s_img.dropped_for_recompute
    finally:
        backend.close()
        preempt.close()
        vmm.close()


def test_bagel_sublayer_post_attn_hook_no_recursion_and_bit_exact() -> None:
    """Verify `post_attention_layernorm` forward_pre_hook yields mid-layer, never recurses during AR, and stays bit-exact."""
    import time
    from crossfade.models.bagel_interceptor import BagelExecutionInterceptor
    from crossfade.models.internvl_u import InternVLUBackend
    from crossfade.runtime.preempt import ArDecodeTask

    class _SplitMoTLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = nn.LayerNorm(16)
            self.self_attn = nn.Linear(16, 16)
            self.post_attention_layernorm = nn.LayerNorm(16)
            self.mlp = nn.Linear(16, 16)

        def forward(self, hidden_states: torch.Tensor, **kwargs: object) -> tuple[torch.Tensor, object]:
            pkv = kwargs.get("past_key_values")
            h = hidden_states + self.self_attn(self.input_layernorm(hidden_states))
            h = h + self.mlp(self.post_attention_layernorm(h))
            return h, pkv

    class _SplitLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_SplitMoTLayer() for _ in range(3)])
            self.norm = nn.LayerNorm(16)
            self.use_moe = False

        def forward(self, *, packed_query_sequence: torch.Tensor, past_key_values: object = None, mode: str = "gen", **kwargs: object):
            from crossfade.models.vllm_quarantine import make_navit_output

            del kwargs, mode
            h = packed_query_sequence
            for layer in self.layers:
                h, past_key_values = layer(hidden_states=h, past_key_values=past_key_values)
            return make_navit_output(self.norm(h), past_key_values)

    torch.manual_seed(2026)
    lm = _SplitLM()
    pipe = type("Pipe", (), {"bagel": type("B", (), {"language_model": lm})(), "device": torch.device("cpu")})()
    ic = BagelExecutionInterceptor(pipe)
    assert ic.batch_invariant_decode is True
    assert len(ic.sublayer_boundary_modules()) == 3
    ic.install()

    x = torch.randn(8, 16)
    # Solo reference output (no preemption).
    solo_out = lm.forward(packed_query_sequence=x.clone(), past_key_values=None, mode="gen").packed_query_sequence

    # Preempted run: AR step explicitly invokes `layer.post_attention_layernorm` to test zero recursion.
    from crossfade.runtime.preempt import SEG_ATTN, SEG_MLP

    preempt = PreemptionController(PreemptConfig(mode="layer_chunk", tpot_slo_ms=50.0), num_layers=3)
    # Seed segment & AR latency so Rule 1 triggers mid-layer yields on fast CPU mock layers too.
    preempt.record_segment_ms(SEG_ATTN, 25.0, 8)
    preempt.record_segment_ms(SEG_MLP, 30.0, 8)
    preempt.record_ar_batch_ms(25.0, 1)
    ar_post_norm_calls = [0]
    saw_mid_layer_yield = [False]
    try:
        def _ar_step() -> tuple[int, bool]:
            # Reusing the exact same `post_attention_layernorm` module during AR must NOT trigger sublayer hook recursion!
            _ = lm.layers[0].post_attention_layernorm(torch.ones(1, 16))
            if ic._active_saw_post_attn:
                saw_mid_layer_yield[0] = True
            ar_post_norm_calls[0] += 1
            return 77 + ar_post_norm_calls[0], ar_post_norm_calls[0] >= 2

        task = ArDecodeTask(
            req_id="sub_ar", ctx_id="sub_c", max_tokens=2, tpot_slo_ms=50.0,
            step_fn=_ar_step, prepared=True, arrival_s=time.perf_counter() - 1.0,
        )
        preempt.submit_ar(task)
        with ic.generation_session(preempt=preempt, use_cfg_patch=False, hw_key=(512, 512)):
            preempt_out = lm.forward(packed_query_sequence=x.clone(), past_key_values=None, mode="gen").packed_query_sequence

        assert task.finished
        assert saw_mid_layer_yield[0]
        assert ar_post_norm_calls[0] == 2
        assert preempt.yields_total >= 2
        assert torch.equal(solo_out, preempt_out)
    finally:
        preempt.close()
        ic.uninstall()

    # InternVL-U explicitly declares no sublayer boundaries (blocks are already Tier-0 feasible).
    assert InternVLUBackend.sublayer_boundary_modules(object()) == []  # type: ignore[arg-type]
