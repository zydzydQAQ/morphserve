"""Seam 1 contract tests: `vllm_omni` quarantine, Layer DAG firewall, and offline fallback seams."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "python" / "morphserve"
QUARANTINE_REL = "python/morphserve/models/vllm_omni_quarantine.py"


def _iter_non_bench_py_files() -> list[Path]:
    out: list[Path] = []
    for path in sorted(PKG_ROOT.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel.startswith("python/morphserve/bench/"):
            continue
        out.append(path)
    return out


def test_ast_firewall_quarantines_all_vllm_imports_to_single_module() -> None:
    """Only `models/vllm_omni_quarantine.py` (outside `bench/`) may import or probe `vllm`/`vllm_omni`."""
    violations: list[str] = []
    for path in _iter_non_bench_py_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel == QUARANTINE_REL:
            continue
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in ("vllm", "vllm_omni") or alias.name.startswith(("vllm.", "vllm_omni.")):
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mod = node.module or ""
                if mod in ("vllm", "vllm_omni") or mod.startswith(("vllm.", "vllm_omni.")):
                    violations.append(f"{rel}:{node.lineno}: from {mod} import ...")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "__import__":
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    val = node.args[0].value
                    if val in ("vllm", "vllm_omni") or val.startswith(("vllm.", "vllm_omni.")):
                        violations.append(f"{rel}:{node.lineno}: __import__({val!r})")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value.startswith(("vllm_omni.", "vllm.vllm_flash_attn")):
                    violations.append(f"{rel}:{node.lineno}: dynamic probe string {node.value!r}")

    assert not violations, "vllm/vllm_omni import leaked outside quarantine module:\n" + "\n".join(violations)


def test_ast_firewall_forbids_models_to_engine_reverse_imports() -> None:
    """Layer 3 (`models/`) must never import Layer 1/2 (`engine/`)."""
    violations: list[str] = []
    for path in sorted((PKG_ROOT / "models").rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "morphserve.engine" or alias.name.startswith("morphserve.engine."):
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "morphserve.engine" or mod.startswith("morphserve.engine."):
                    violations.append(f"{rel}:{node.lineno}: from {mod} import ...")

    assert not violations, "Layer 3 -> Layer 1/2 reverse import detected:\n" + "\n".join(violations)


def test_ast_firewall_forbids_vmm_to_upper_layer_imports() -> None:
    """Layer 4 (`vmm/`) must never import upper layers (`models/`, `engine/`, or `worker/`)."""
    forbidden = ("morphserve.models", "morphserve.engine", "morphserve.worker")
    violations: list[str] = []
    for path in sorted((PKG_ROOT / "vmm").rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(alias.name == p or alias.name.startswith(f"{p}.") for p in forbidden):
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mod = node.module or ""
                if any(mod == p or mod.startswith(f"{p}.") for p in forbidden):
                    violations.append(f"{rel}:{node.lineno}: from {mod} import ...")

    assert not violations, "Layer 4 (`vmm/`) -> upper layer reverse import detected:\n" + "\n".join(violations)


def test_vllm_omni_quarantine_offline_types_and_idempotent_vit_patch() -> None:
    from morphserve.models.vllm_omni_quarantine import (
        build_bagel_compat_hooks,
        patch_bagel_vit,
        resolve_bagel_types,
    )

    types = resolve_bagel_types(fallback_only=True)
    cache = types.naive_cache_cls(num_layers=2)
    assert cache.num_layers == 2
    assert set(cache.key_cache.keys()) == {0, 1}

    out = types.navit_output_cls(packed_query_sequence="seq", past_key_values=cache)
    assert out.packed_query_sequence == "seq"
    assert out.past_key_values is cache

    sp = types.sampling_params_cls(height=512, width=512, num_inference_steps=20)
    assert sp.height == 512 and sp.num_inference_steps == 20

    # Idempotent post_layernorm patch on ViT model
    calls: list[str] = []

    class _FakePostLn:
        def __call__(self, x: Any) -> Any:
            calls.append("post_ln")
            return f"ln({x})"

    class _FakeVisionModel:
        post_layernorm = _FakePostLn()

    class _FakeVit:
        vision_model = _FakeVisionModel()

        def forward(self, x: Any) -> Any:
            calls.append("vit")
            return f"vit({x})"

    class _FakePipe:
        bagel = type("_Bagel", (), {"vit_model": _FakeVit()})()

    pipe = _FakePipe()
    patch_bagel_vit(pipe)
    patch_bagel_vit(pipe)  # idempotent: must NOT wrap twice
    assert pipe.bagel.vit_model.forward("img") == "ln(vit(img))"
    assert calls == ["vit", "post_ln"]

    hooks = build_bagel_compat_hooks()
    assert hooks.kv_compat.base_cls is not None
    assert callable(hooks.make_navit_output)
    assert callable(hooks.make_sampling_params)


def test_vmm_naive_cache_uses_injected_kv_compat_without_vllm_omni() -> None:
    from morphserve.models.vllm_omni_quarantine import KvCacheCompat
    from morphserve.vmm.kv_cache import VmmNaiveCache

    merge_calls: list[int] = []
    from_obj_calls: list[Any] = []

    class _CustomBaseCache:
        def __init__(self, num_layers: int) -> None:
            self.num_layers = num_layers

        @staticmethod
        def merge(caches: list[Any]) -> str:
            merge_calls.append(len(caches))
            return f"merged:{len(caches)}"

        @classmethod
        def from_object(cls, obj: Any) -> str:
            from_obj_calls.append(obj)
            return f"from_obj:{obj}"

    compat = KvCacheCompat(
        base_cls=_CustomBaseCache,
        merge_fn=_CustomBaseCache.merge,
        from_object_fn=_CustomBaseCache.from_object,
    )
    vmm_cache = VmmNaiveCache.create_with_compat(compat, num_layers=2, vmm=None)
    assert isinstance(vmm_cache, _CustomBaseCache)
    assert type(vmm_cache).merge([vmm_cache, vmm_cache]) == "merged:2"
    assert merge_calls == [2]
    assert type(vmm_cache).from_object(vmm_cache) is vmm_cache
    assert type(vmm_cache).from_object("raw") == "from_obj:raw"
    assert from_obj_calls == ["raw"]


def test_cfg_prefix_attn_accepts_injected_metadata_factory() -> None:
    torch = pytest.importorskip("torch")
    from morphserve.kernels.cfg_prefix_attn import (
        _get_cached_left_pad_meta,
        register_attn_kernel_hooks,
    )

    built_masks: list[tuple[int, int]] = []

    def _fake_meta_factory(*, attn_mask: Any = None, extra: Any = None) -> dict[str, Any]:
        if attn_mask is not None:
            built_masks.append(tuple(int(d) for d in attn_mask.shape))
        return {"attn_mask": attn_mask, "extra": extra}

    prev = register_attn_kernel_hooks(attn_meta_factory=_fake_meta_factory)
    try:
        cache: dict[tuple[str, tuple[int, ...]], Any] = {}
        meta = _get_cached_left_pad_meta((4, 6), torch.device("cpu"), cache=cache)
        assert meta is not None
        assert built_masks == [(2, 6)]
        assert meta["attn_mask"].shape == (2, 6)
        # Cached on second call
        meta2 = _get_cached_left_pad_meta((4, 6), torch.device("cpu"), cache=cache)
        assert meta2 is meta
        assert built_masks == [(2, 6)]
    finally:
        register_attn_kernel_hooks(
            attn_meta_factory=prev.attn_meta_factory,
            fa2_module_names=prev.fa2_module_names,
        )


def test_dead_policy_serialization_pass_throughs_deleted() -> None:
    import morphserve.engine as eng_pkg
    import morphserve.engine.multinode_fleet as mn_mod

    assert not hasattr(mn_mod, "serialize_policy_config")
    assert not hasattr(mn_mod, "deserialize_policy_config")
    assert not hasattr(eng_pkg, "serialize_policy_config")
    assert not hasattr(eng_pkg, "deserialize_policy_config")


def test_dead_bagel_adapter_reexports_deleted() -> None:
    import morphserve.models.bagel_adapter as ba_mod

    removed = (
        "PendingDitDeferral",
        "_cache_is_swapped",
        "_collect_kv_context_views",
        "_dedup_pkv_bytes",
        "_peek_layer_kv",
        "_tensor_logical_bytes",
        "_truncate_bagel_cache",
        "bagel_ctx_nbytes",
        "pack_bagel_kv_context",
        "unpack_bagel_kv_context",
        "_patch_vllm_omni_bagel_vit",
        "copy_chunk_to_views",
        "copy_views_to_chunk",
        "_NeedsMainThreadRecomputeError",
    )
    for name in removed:
        assert not hasattr(ba_mod, name), f"dead re-export {name!r} still present on bagel_adapter"


def test_register_attn_kernel_hooks_invalidates_fa2_cache_only_when_modules_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec (c)#5: register_attn_kernel_hooks clears _FA2_BACKEND_CACHE & _FA2_BACKEND_ERRORS iff fa2_module_names changes."""
    import sys
    import types

    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from morphserve.kernels import cfg_prefix_attn as cpa

    def _fake_varlen_fa2(
        q: Any,
        k: Any,
        v: Any,
        *,
        cu_seqlens_q: Any,
        cu_seqlens_k: Any,
        max_seqlen_q: int,
        max_seqlen_k: int,
        softmax_scale: float,
        causal: bool = False,
        return_softmax_lse: bool = False,
    ) -> Any:
        _ = (cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal)
        scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * float(softmax_scale)
        lse = torch.logsumexp(scores, dim=-1).transpose(0, 1).contiguous()
        out = torch.einsum("hqk,khd->qhd", F.softmax(scores, dim=-1), v.float()).to(q.dtype).contiguous()
        return (out, lse) if return_softmax_lse else out

    fake_mod = types.ModuleType("_fake_fa2_probe_mod")
    fake_mod.flash_attn_varlen_func = _fake_varlen_fa2  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "_fake_fa2_probe_mod", fake_mod)

    prev = cpa.register_attn_kernel_hooks(
        attn_meta_factory=cpa._ATTN_KERNEL_HOOKS.attn_meta_factory,
        fa2_module_names=("_missing_fa2_probe_mod",),
    )
    try:
        # 1. Probe before registering the working FA2 hook -> caches ("none", ...) & records probe error
        cpa._FA2_BACKEND_CACHE.clear()
        cpa._FA2_BACKEND_ERRORS.clear()
        res_before = cpa._probe_fa2_backend(torch.device("cpu"), torch.float32, 2, 2, 16)
        assert res_before[0] == "none"
        key = ("cpu", 2, 2, 16)
        assert key in cpa._FA2_BACKEND_CACHE
        assert len(cpa._FA2_BACKEND_ERRORS) > 0
        err_count_before = len(cpa._FA2_BACKEND_ERRORS)

        # 2. Re-registering with UNCHANGED fa2_module_names (explicit or None) must NOT invalidate cache
        cpa.register_attn_kernel_hooks(attn_meta_factory=prev.attn_meta_factory, fa2_module_names=None)
        assert key in cpa._FA2_BACKEND_CACHE
        assert len(cpa._FA2_BACKEND_ERRORS) == err_count_before

        cpa.register_attn_kernel_hooks(
            attn_meta_factory=prev.attn_meta_factory,
            fa2_module_names=("_missing_fa2_probe_mod",),
        )
        assert key in cpa._FA2_BACKEND_CACHE
        assert len(cpa._FA2_BACKEND_ERRORS) == err_count_before

        # 3. Changing fa2_module_names invalidates both _FA2_BACKEND_CACHE and _FA2_BACKEND_ERRORS
        cpa.register_attn_kernel_hooks(
            attn_meta_factory=prev.attn_meta_factory,
            fa2_module_names=("_fake_fa2_probe_mod",),
        )
        assert cpa._FA2_BACKEND_CACHE == {}
        assert cpa._FA2_BACKEND_ERRORS == []

        # 4. Subsequent probe discovers the newly registered FA2 backend instead of returning stale ("none", ...)
        res_after = cpa._probe_fa2_backend(torch.device("cpu"), torch.float32, 2, 2, 16)
        assert res_after[0] == "vllm_varlen"
        assert res_after[2] is _fake_varlen_fa2
    finally:
        cpa.register_attn_kernel_hooks(
            attn_meta_factory=prev.attn_meta_factory,
            fa2_module_names=prev.fa2_module_names,
        )


def test_build_kv_compat_dynamically_resolves_late_merge_and_from_object_patches() -> None:
    """`build_kv_compat` must look up `base_cls.merge`/`from_object` dynamically so late monkeypatches
    (e.g. `install_naive_cache_merge_hook`) take effect on already-constructed `VmmNaiveCache` subclasses."""
    from morphserve.models.vllm_omni_quarantine import build_kv_compat
    from morphserve.vmm.kv_cache import VmmNaiveCache

    events: list[str] = []

    class _PatchableBaseCache:
        def __init__(self, num_layers: int) -> None:
            self.num_layers = num_layers

        @staticmethod
        def merge(caches: list[Any]) -> str:
            events.append(f"orig_merge:{len(caches)}")
            return "orig"

        @classmethod
        def from_object(cls, obj: Any) -> str:
            events.append(f"orig_from:{obj}")
            return f"orig:{obj}"

    compat = build_kv_compat(_PatchableBaseCache)
    cache = VmmNaiveCache.create_with_compat(compat, num_layers=2, vmm=None)
    assert isinstance(cache, _PatchableBaseCache)
    assert type(cache).merge([cache]) == "orig"

    # Patch `merge` and `from_object` AFTER `create_with_compat` was built & cached
    _PatchableBaseCache.merge = staticmethod(lambda caches: (events.append(f"patched_merge:{len(caches)}") or "patched"))  # type: ignore[assignment]
    _PatchableBaseCache.from_object = classmethod(lambda cls, obj: (events.append(f"patched_from:{obj}") or f"patched:{obj}"))  # type: ignore[assignment]

    assert type(cache).merge([cache, cache]) == "patched"
    assert type(cache).from_object("raw") == "patched:raw"
    assert type(cache).from_object(cache) is cache
    assert events == ["orig_merge:1", "patched_merge:2", "patched_from:raw"]


