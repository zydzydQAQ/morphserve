"""Unit tests for Innovation 3: Think-Time Causal Speculative GPU Loopback (Zero-KV-Mutation `HOLD-6`)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from morphserve.engine.cluster_engine import MorphServeClusterEngine
from morphserve.engine.config import EnginePolicyConfig
from morphserve.engine.worker_runtime import WorkerRuntime
from morphserve.models.bagel_adapter import (
    BagelCPTGAdapter,
    BagelSessionContext,
    SpeculativeLoopbackCache,
    _CachedVaeEncodeProxy,
    _FallbackNaiveCache,
    _one_shot_vit_cache,
)
from morphserve.models.base import CPTGModelAdapter


class _FakeTensor:
    """Minimal torch-free tensor stub for WSL offline unit tests."""

    def __init__(self, arr: np.ndarray, *, device: str = "cpu") -> None:
        self._arr = np.asarray(arr)
        self.device = SimpleNamespace(type=device)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(d) for d in self._arr.shape)

    def numel(self) -> int:
        return int(self._arr.size)

    def element_size(self) -> int:
        return int(self._arr.dtype.itemsize)

    def item(self) -> int:
        return int(self._arr.reshape(-1)[0])

    def to(self, device=None, dtype=None):
        return self


def test_speculative_cache_matching_and_rope_seed_invalidation():
    img_a = _FakeTensor(np.zeros((3, 64, 64), dtype=np.uint8))
    img_b = _FakeTensor(np.zeros((3, 64, 64), dtype=np.uint8))
    lat = _FakeTensor(np.ones((1, 16, 4, 4), dtype=np.float32))
    vit = _FakeTensor(np.ones((16, 1152), dtype=np.float32))

    cache = SpeculativeLoopbackCache(
        img_obj_id=id(img_a),
        img_shape=(3, 64, 64),
        expected_rope0=7,
        vae_base_input={"packed_seqlens": _FakeTensor(np.array([18]))},
        vae_latent=lat,
        vae_num_tokens=18,
        vit_base_input={"packed_seqlens": _FakeTensor(np.array([18]))},
        vit_features=vit,
        vit_num_tokens=18,
    )

    assert cache.matches_image(img_a) is True
    assert cache.matches_image(img_b) is False
    assert cache.matches_vae(img_a, rope0=7) is True
    # Changing `rope0` invalidates `vae_latent` (posterior sampling seed depends on `rope0`),
    # while `vit_features` (deterministic, rope-independent) remains valid!
    assert cache.matches_vae(img_a, rope0=8) is False
    assert cache.matches_vit(img_a) is True
    assert cache.approx_bytes() > 0


def test_cached_vae_proxy_and_one_shot_vit_cache_restore_on_exception():
    vae_calls: list[str] = []

    class _FakeVae:
        tag = "real_vae"

        def encode(self, x):
            vae_calls.append(f"encode:{x}")
            return "fresh_latent"

    proxy = _CachedVaeEncodeProxy(_FakeVae(), "cached_latent")
    assert proxy.tag == "real_vae"
    assert proxy.encode("img") == "cached_latent"
    assert vae_calls == []
    # Second call falls back cleanly to real VAE
    assert proxy.encode("img2") == "fresh_latent"
    assert vae_calls == ["encode:img2"]

    vit_calls: list[str] = []

    class _FakeVit:
        def forward(self, *args, **kwargs):
            vit_calls.append("real")
            return "fresh_vit"

        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

    vit = _FakeVit()
    with _one_shot_vit_cache(vit, "cached_vit"):
        assert vit() == "cached_vit"
        assert vit() == "fresh_vit"
    assert vit_calls == ["real"]

    # Must restore `vit.forward` unconditionally even if an exception occurs inside the block
    orig_fwd = vit.forward
    with pytest.raises(RuntimeError, match="boom"):
        with _one_shot_vit_cache(vit, "cached_vit"):
            raise RuntimeError("boom")
    assert vit.forward == orig_fwd


def test_session_clear_and_zero_kv_mutation_lifecycle():
    pkv = _FallbackNaiveCache(2)
    main_ctx = {"kv_lens": [12], "ropes": [3], "past_key_values": pkv}
    img = _FakeTensor(np.zeros((3, 32, 32), dtype=np.uint8))
    sess = BagelSessionContext(main_ctx, last_img_u8=img)
    sess.speculative_loopback = SpeculativeLoopbackCache(
        img_obj_id=id(img),
        img_shape=(3, 32, 32),
        expected_rope0=3,
        vae_base_input={"packed_seqlens": _FakeTensor(np.array([10]))},
        vae_latent=_FakeTensor(np.zeros((1, 4, 4), dtype=np.float32)),
        vae_num_tokens=10,
        vit_base_input={"packed_seqlens": _FakeTensor(np.array([10]))},
        vit_features=_FakeTensor(np.zeros((8, 16), dtype=np.float32)),
        vit_num_tokens=10,
    )

    # Clearing speculative cache must NEVER touch `main_ctx` KV
    freed = sess.clear_speculative_loopback()
    assert freed > 0
    assert sess.speculative_loopback is None
    assert sess.main_ctx is main_ctx
    assert sess.main_ctx["kv_lens"] == [12]
    assert sess.main_ctx["ropes"] == [3]

    # `close()` also clears speculative cache cleanly
    sess.speculative_loopback = SpeculativeLoopbackCache(
        img_obj_id=id(img), img_shape=(3, 32, 32), expected_rope0=3
    )
    sess.close()
    assert sess.speculative_loopback is None

    # `evict_idle_kv_to_host()` must credit cleared speculative cache bytes toward `reclaim_delta_bytes`
    import threading

    adapter = object.__new__(BagelCPTGAdapter)
    adapter._ctx_lock = threading.RLock()
    adapter._active_ctx_pins = {}
    adapter._ctx_last_used_s = {"s_spec": 1.0}
    adapter.vmm = SimpleNamespace()
    adapter.policy = EnginePolicyConfig(policy_name="morphserve", routing_mode="dual_path")
    adapter.available_kv_bytes = lambda *, for_dit=False: 0  # type: ignore[method-assign]
    sess2 = BagelSessionContext({"kv_lens": [12], "ropes": [3], "past_key_values": _FallbackNaiveCache(2)}, last_img_u8=img)
    sess2.speculative_loopback = SpeculativeLoopbackCache(
        img_obj_id=id(img),
        img_shape=(3, 32, 32),
        expected_rope0=3,
        vae_latent=_FakeTensor(np.zeros((1, 4, 4), dtype=np.float32)),
        vit_features=_FakeTensor(np.zeros((8, 16), dtype=np.float32)),
    )
    expected_spec_b = sess2.speculative_loopback.approx_bytes()
    adapter._ctx_store = {"s_spec": sess2}
    reclaimed = adapter.evict_idle_kv_to_host(1 << 40, reclaim_delta_bytes=expected_spec_b)
    assert reclaimed == expected_spec_b
    assert sess2.speculative_loopback is None
    assert sess2.is_swapped is False  # Satisfied by clearing speculative cache; real KV untouched!


def test_worker_runtime_priority5_isolation_and_live_abort():
    execution_order: list[str] = []
    abort_seen: list[bool] = []

    class _StubAdapter(CPTGModelAdapter):
        @property
        def architecture(self) -> str:
            return "tight_mot"

        @property
        def num_expert_layers(self) -> int:
            return 2

        @property
        def total_mirror_bytes(self) -> int:
            return 0

        def attach_expert_mirror(self, shared_mirror=None, *, populate=True):
            pass

        def bind_runtime_resources(self, *, pacer=None, peer_mesh=None):
            pass

        def warmup(self, *, run_dit_warmup=True):
            pass

        def decode_ar(self, ctx_id, cmd):
            execution_order.append(f"EXEC_AR:{ctx_id}")
            return {"status": "ok"}

        def prepare_turn(self, ctx_id, cmd):
            execution_order.append(f"PREP_DIT:{ctx_id}")
            return 0

        def decode_ar_batch(self, cmds):
            execution_order.append("EXEC_AR")
            return [{"cmd_id": c["cmd_id"], "status": "ok"} for c in cmds]

        def generate_dit(self, ctx_id, cmd, *, poll_preempt_cmds=None, emit_preempt_ack=None):
            execution_order.append(f"EXEC_DIT:{ctx_id}")
            return {"status": "ok"}

        def pack_state(self, ctx_id, *, include_cfg_dup=False):
            execution_order.append(f"PACK_CTX:{ctx_id}")
            return SimpleNamespace(payload=b"x", meta={"logical_bytes": 1})

        def unpack_state(self, new_ctx_id, meta, raw_payload):
            return 1

        def set_residency_alpha(self, alpha):
            return float(alpha)

        def resident_alpha(self):
            return 1.0

        def available_kv_bytes(self, *, for_dit=False):
            return 1024**3

        def release_context(self, ctx_id):
            execution_order.append(f"RELEASE_CTX:{ctx_id}")

        def memory_and_vmm_stats(self):
            return {}

        def close(self):
            pass

        def speculative_prewarm_loopback(self, ctx_id, *, abort_check=None):
            execution_order.append(f"SPEC:{ctx_id}")
            abort_seen.append(bool(abort_check()) if abort_check is not None else False)
            return {"status": "ok"}

    acks: list[dict] = []
    policy = EnginePolicyConfig(policy_name="morphserve", routing_mode="dual_path")
    rt = WorkerRuntime(rank=0, policy=policy, adapter=_StubAdapter(), peer_mesh=None, ack_sink=acks.append)

    # Enqueue Priority 5 SPEC first, THEN live Priority 4 PREP_DIT and Priority 1 RELEASE_CTX:
    # SPEC MUST run LAST (only once all live queues are completely empty)!
    rt.enqueue_command({"op": "SPEC_LOOPBACK", "ctx_id": "s1", "expect_ack": False})
    rt.enqueue_command({"op": "PREP_DIT", "cmd_id": "c_prep", "ctx_id": "s1"})
    rt.enqueue_command({"op": "RELEASE_CTX", "cmd_id": "c_rel", "ctx_id": "s_old"})

    assert rt.step_once(timeout_s=0.0) is True
    assert rt.step_once(timeout_s=0.0) is True
    assert rt.step_once(timeout_s=0.0) is True
    assert rt.step_once(timeout_s=0.0) is False

    assert execution_order == ["RELEASE_CTX:s_old", "PREP_DIT:s1", "SPEC:s1"]
    # Fire-and-forget SPEC (`expect_ack=False`) must NOT pollute the coordinator ACK stream
    assert [a["cmd_id"] for a in acks] == ["c_rel", "c_prep"]
    assert abort_seen == [False]

    # When live work is queued, `abort_check` passed to SPEC must immediately return True
    rt.enqueue_command({"op": "PREP_DIT", "cmd_id": "c_live", "ctx_id": "s2"})
    res = rt.handle_command({"op": "SPEC_LOOPBACK", "ctx_id": "s1", "expect_ack": False})
    assert res["status"] == "ok"
    assert abort_seen[-1] is True


def test_c3_fairness_gate_blocks_frozen_baselines(monkeypatch):
    monkeypatch.delenv("MORPHSERVE_SPECULATIVE_LOOPBACK", raising=False)

    # Default `enable_speculative_loopback=False` keeps speculative loopback disabled until explicitly opted in
    p_ms_default = EnginePolicyConfig(policy_name="morphserve", routing_mode="dual_path", use_module3_cow_loopback=True)
    assert MorphServeClusterEngine._speculative_loopback_enabled(p_ms_default) is False

    # Opt-in policy flag `enable_speculative_loopback=True` enables Innovation 3 on unconstrained dual-path tight_mot
    p_ms = EnginePolicyConfig(
        policy_name="morphserve",
        routing_mode="dual_path",
        use_module3_cow_loopback=True,
        enable_speculative_loopback=True,
    )
    assert MorphServeClusterEngine._speculative_loopback_enabled(p_ms) is True

    # Policy flag `enable_speculative_loopback=False` cleanly disables Innovation 3
    p_ms_off = EnginePolicyConfig(
        policy_name="morphserve",
        routing_mode="dual_path",
        use_module3_cow_loopback=True,
        enable_speculative_loopback=False,
    )
    assert MorphServeClusterEngine._speculative_loopback_enabled(p_ms_off) is False

    # Quota-constrained (e.g. 35 GiB BAGEL) disables speculative loopback cleanly on BOTH engine & adapter!
    p_ms_quota = EnginePolicyConfig(
        policy_name="morphserve",
        routing_mode="dual_path",
        use_module3_cow_loopback=True,
        enable_speculative_loopback=True,
        gpu_memory_quota_mib=35840.0,
    )
    assert MorphServeClusterEngine._speculative_loopback_enabled(p_ms_quota) is False
    ad_q = object.__new__(BagelCPTGAdapter)
    ad_q.policy = p_ms_quota
    ad_q._quota_constrained = True
    assert ad_q._speculative_loopback_enabled() is False

    # Frozen baselines MUST stay disabled (C3 parity)
    for mode in ("sticky_least_loaded", "twostage_shm", "static_nccl_fission"):
        p_base = EnginePolicyConfig(
            policy_name=mode,
            routing_mode=mode,
            use_module3_cow_loopback=True,
            enable_speculative_loopback=True,
        )
        assert MorphServeClusterEngine._speculative_loopback_enabled(p_base) is False

    p_no_cow = EnginePolicyConfig(
        policy_name="ablation",
        routing_mode="dual_path",
        use_module3_cow_loopback=False,
        enable_speculative_loopback=True,
    )
    assert MorphServeClusterEngine._speculative_loopback_enabled(p_no_cow) is False

    p_bridge = EnginePolicyConfig(
        policy_name="internvl_ms",
        model_family="internvl_u",
        routing_mode="dual_path",
        use_module3_cow_loopback=True,
        enable_speculative_loopback=True,
    )
    assert MorphServeClusterEngine._speculative_loopback_enabled(p_bridge) is False

    # Env override cleanly toggles Innovation 3 for A/B testing (while quota stays disabled)
    monkeypatch.setenv("MORPHSERVE_SPECULATIVE_LOOPBACK", "0")
    assert MorphServeClusterEngine._speculative_loopback_enabled(p_ms) is False
    monkeypatch.setenv("MORPHSERVE_SPECULATIVE_LOOPBACK", "1")
    assert MorphServeClusterEngine._speculative_loopback_enabled(p_ms_off) is True
    assert MorphServeClusterEngine._speculative_loopback_enabled(p_ms_quota) is False
    assert ad_q._speculative_loopback_enabled() is False


def test_torch_optional_end_to_end_vae_vit_exact_order(monkeypatch):
    """When `torch` is installed (e.g. Kairos container), verify full prewarm + `dit_edit` vs `ar_only` VQA exactness."""
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("MORPHSERVE_SPECULATIVE_LOOPBACK", "1")
    monkeypatch.setenv("MORPHSERVE_SPEC_LOOPBACK_MIN_HEADROOM_MIB", "0")

    ops_log: list[str] = []
    vae_encode_calls = 0
    vit_forward_calls = 0

    class _FakeVae:
        def encode(self, padded_images):
            nonlocal vae_encode_calls
            vae_encode_calls += 1
            return padded_images.mean(dim=(2, 3))

    class _FakeVit:
        def forward(self, *, packed_pixel_values, packed_flattened_position_ids, cu_seqlens, max_seqlen):
            nonlocal vit_forward_calls
            vit_forward_calls += 1
            return packed_pixel_values.sum(dim=-1, keepdim=True)

        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

    class _FakeBagel:
        latent_downsample = 16
        max_latent_size = 64
        vit_patch_size = 16
        vit_max_num_patch_per_side = 64

        def __init__(self):
            self.vit_model = _FakeVit()
            self.language_model = None

        def get_flattened_position_ids(self, h, w, stride, max_num_patches_per_side=64):
            n = (h // stride) * (w // stride)
            return torch.arange(n, dtype=torch.long)

        def forward_cache_update_vae(self, vae, pkv, **vi):
            lat = vae.encode(vi["padded_images"])
            ops_log.append(f"vae:{tuple(lat.shape)}:{int(vi['packed_position_ids'][0].item())}")
            pkv.key_cache[0] = lat
            return pkv

        def forward_cache_update_vit(self, pkv, **vti):
            vit_lens = vti["vit_token_seqlens"]
            cu = torch.nn.functional.pad(torch.cumsum(vit_lens, dim=0), (1, 0)).to(torch.int32)
            out = self.vit_model(
                packed_pixel_values=vti["packed_vit_tokens"],
                packed_flattened_position_ids=vti["packed_vit_position_ids"],
                cu_seqlens=cu,
                max_seqlen=int(vit_lens.max().item()),
            )
            ops_log.append(f"vit:{tuple(out.shape)}:{int(vti['packed_position_ids'][0].item())}")
            pkv.value_cache[0] = out
            return pkv

    class _FakeImgProc:
        do_resize = False
        do_rescale = True
        rescale_factor = 1.0 / 255.0
        do_normalize = False

        def to_dict(self):
            return {"do_resize": False, "do_rescale": True, "rescale_factor": 1.0 / 255.0, "do_normalize": False}

    fake_pipe = SimpleNamespace(
        bagel=_FakeBagel(),
        vae=_FakeVae(),
        image_processor=_FakeImgProc(),
        new_token_ids={"start_of_image": 1, "end_of_image": 2},
        device=torch.device("cpu"),
    )
    policy = EnginePolicyConfig(
        policy_name="morphserve",
        routing_mode="dual_path",
        use_tripool_vmm=False,
        use_expert_pager=False,
        use_module3_cow_loopback=True,
    )
    adapter = BagelCPTGAdapter(rank=0, policy=policy, pipeline=fake_pipe, device="cpu")
    img = torch.randint(0, 256, (3, 32, 32), dtype=torch.uint8)
    main_ctx = {"kv_lens": [5], "ropes": [2], "past_key_values": _FallbackNaiveCache(1)}
    sess = BagelSessionContext(main_ctx, last_img_u8=img)
    adapter._ctx_store["s1"] = sess

    # 1) Think-time speculative prewarm must NOT touch main_ctx KV!
    res = adapter.speculative_prewarm_loopback("s1")
    assert res["status"] == "ok"
    assert res["has_vae_latent"] is True
    assert res["has_vit_features"] is True
    assert vae_encode_calls == 1 and vit_forward_calls == 1
    assert main_ctx["kv_lens"] == [5] and main_ctx["ropes"] == [2]
    assert ops_log == []

    # 2) Turn t+1 = `dit_edit` (`update_vae=True, update_vit=True`): VAE FIRST then ViT SECOND, ZERO extra encode!
    adapter._update_image_ctx(
        main_ctx, img, update_vae=True, update_vit=True, speculative_cache=sess.speculative_loopback
    )
    assert vae_encode_calls == 1 and vit_forward_calls == 1
    assert ops_log == ["vae:(1, 3):2", "vit:(256, 1):3"]
    assert adapter._spec_loopback_vae_hits == 1
    assert adapter._spec_loopback_vit_hits == 1

    # 3) Turn t+1 = `ar_only` VQA (`update_vae=False, update_vit=True`): ViT ONLY, ZERO VAE mutation!
    ops_log.clear()
    vqa_ctx = {"kv_lens": [5], "ropes": [9], "past_key_values": _FallbackNaiveCache(1)}
    adapter._update_image_ctx(
        vqa_ctx, img, update_vae=False, update_vit=True, speculative_cache=sess.speculative_loopback
    )
    assert vit_forward_calls == 1
    assert ops_log == ["vit:(256, 1):9"]
    assert vqa_ctx["past_key_values"].key_cache[0] is None
    assert vqa_ctx["past_key_values"].value_cache[0] is not None

    # 4) RNG isolation (`fork_rng`): speculative prewarm MUST NOT mutate global CPU RNG state!
    sess.clear_speculative_loopback()
    torch.manual_seed(424242)
    expected_next = torch.randn(4)
    torch.manual_seed(424242)
    res_rng = adapter.speculative_prewarm_loopback("s1")
    assert res_rng["status"] == "ok" and res_rng["has_vae_latent"] is True
    actual_next = torch.randn(4)
    assert torch.equal(actual_next, expected_next)

    # 5) 40 GB scoped-VAE guard: skip `vae.encode` when `pager` is present and `_should_scope_vae_fn(False)` is True!
    sess.clear_speculative_loopback()
    vae_before_skip = vae_encode_calls
    vit_before_skip = vit_forward_calls
    adapter.pager = SimpleNamespace()  # type: ignore[assignment]
    adapter._should_scope_vae_fn = lambda is_decode: not bool(is_decode)
    res_scoped = adapter.speculative_prewarm_loopback("s1")
    assert res_scoped["status"] == "ok"
    assert res_scoped["has_vae_latent"] is False
    assert res_scoped["has_vit_features"] is True
    assert vae_encode_calls == vae_before_skip
    assert vit_forward_calls == vit_before_skip + 1
