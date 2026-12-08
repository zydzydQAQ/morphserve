"""Protocol-typed vLLM-Omni unified backend adapter sitting above `CrossfadeServingEngine` (zero vllm imports)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from .config import EnginePolicyConfig
from .serving_engine import ClusterSnapshot, CrossfadeServingEngine, TurnRequest, TurnResult
from .worker_runtime import WorkerFleet

_MODALITY_TEXT_TOKENS = frozenset({"text", "ar", "cot", "understand", "vqa"})
_MODALITY_IMAGE_TOKENS = frozenset({"image", "img", "dit", "diffusion", "generate", "edit"})


@runtime_checkable
class OmniConfigLike(Protocol):
    """Structural protocol for vLLM-Omni diffusion/unified configs (optional `model_class_name`)."""

    model: str
    num_gpus: int


class OmniSamplingParamsLike(Protocol):
    """Structural protocol for vLLM-Omni AR/diffusion sampling parameter objects."""

    height: int | None
    width: int | None
    num_inference_steps: int | None
    max_tokens: int | None
    seed: int | None
    extra_args: Mapping[str, Any] | None


@dataclass(frozen=True, slots=True)
class UnifiedGenerationOutput:
    """Unified multimodal generation response returned by `VllmOmniUnifiedBackend.generate`."""

    request_id: str
    session_id: str
    status: str
    text: str
    images: tuple[Any, ...]
    image_paths: tuple[str, ...]
    turn: TurnResult


def _infer_model_family(model_str: str, model_class_name: str | None) -> str:
    cls_low = str(model_class_name or "").lower()
    mod_low = str(model_str or "").lower()
    if "internvl" in cls_low or "internvl" in mod_low:
        return "internvl_u"
    if "synthetic" in cls_low or "synthetic" in mod_low:
        return "synthetic"
    return "bagel"


def _normalize_modalities(raw: Any) -> set[str]:
    if raw is None:
        return set()
    if isinstance(raw, str):
        return {tok.strip().lower() for tok in raw.split(",") if tok.strip()}
    if isinstance(raw, Iterable):
        return {str(tok).strip().lower() for tok in raw if str(tok).strip()}
    return set()


def _infer_modality_plan(
    *,
    explicit_plan: str | None,
    modalities: Any,
    has_images: bool,
    use_prev_image: bool,
    sampling_params: OmniSamplingParamsLike | None,
    extra_args: Mapping[str, Any],
) -> Literal["ar_only", "cot_then_dit", "dit_t2i", "dit_edit"]:
    if explicit_plan is not None and str(explicit_plan).strip():
        plan = str(explicit_plan).strip()
        if plan not in ("ar_only", "cot_then_dit", "dit_t2i", "dit_edit"):
            raise ValueError(f"Unsupported modality_plan={plan!r}")
        return plan  # type: ignore[return-value]

    mod_set = _normalize_modalities(modalities)
    if not mod_set and "output_modalities" in extra_args:
        mod_set = _normalize_modalities(extra_args.get("output_modalities"))

    if mod_set:
        wants_text = bool(mod_set & _MODALITY_TEXT_TOKENS)
        wants_image = bool(mod_set & _MODALITY_IMAGE_TOKENS)
        if wants_text and wants_image:
            return "cot_then_dit"
        if wants_image:
            return "dit_edit" if (use_prev_image or has_images) else "dit_t2i"
        return "ar_only"

    has_dit_sp = False
    has_ar_sp = False
    if sampling_params is not None:
        has_dit_sp = any(
            getattr(sampling_params, attr, None) is not None
            for attr in ("num_inference_steps", "height", "width")
        )
        has_ar_sp = getattr(sampling_params, "max_tokens", None) is not None

    if has_dit_sp:
        if has_ar_sp or bool(extra_args.get("think") or extra_args.get("cot") or extra_args.get("enable_think")):
            return "cot_then_dit"
        return "dit_edit" if (use_prev_image or has_images) else "dit_t2i"
    return "ar_only"


class VllmOmniUnifiedBackend:
    """Protocol-typed vLLM-Omni unified serving backend backed by `CrossfadeServingEngine`."""

    def __init__(
        self,
        engine: CrossfadeServingEngine,
        *,
        staging_dir: Path | None = None,
    ) -> None:
        self.engine = engine
        self.staging_dir: Path | None = Path(staging_dir) if staging_dir is not None else None
        self._req_seq = 0
        self._ephemeral_seq = 0

    @classmethod
    def from_omni_config(
        cls,
        od_config: OmniConfigLike,
        *,
        policy: EnginePolicyConfig | str = "morphserve",
        fleet: WorkerFleet | None = None,
        bench_root: Path = Path("."),
        tmp_root: Path | None = None,
        staging_dir: Path | None = None,
        **policy_overrides: Any,
    ) -> "VllmOmniUnifiedBackend":
        model_str = str(od_config.model)
        num_gpus = max(1, int(od_config.num_gpus))
        model_class_name = getattr(od_config, "model_class_name", None)
        if isinstance(policy, EnginePolicyConfig):
            eff_policy = policy.with_overrides(**policy_overrides) if policy_overrides else policy
        else:
            inferred_family = _infer_model_family(model_str, model_class_name)
            overrides = {"model_family": inferred_family, **policy_overrides}
            eff_policy = EnginePolicyConfig.from_preset(str(policy), num_gpus=num_gpus, **overrides)

        eff_tmp_root = Path(tmp_root) if tmp_root is not None else Path("/tmp/morphserve_engine_tmp")
        engine = CrossfadeServingEngine(
            eff_policy,
            model_dir=Path(model_str),
            bench_root=Path(bench_root),
            tmp_root=eff_tmp_root,
            fleet=fleet,
        )
        return cls(engine, staging_dir=staging_dir)

    def start(self) -> dict[str, Any]:
        return self.engine.start()

    def shutdown(self) -> None:
        self.engine.shutdown()

    def __enter__(self) -> "VllmOmniUnifiedBackend":
        if not self.engine.started:
            self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown()

    async def __aenter__(self) -> "VllmOmniUnifiedBackend":
        await self.engine.__aenter__()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.engine.__aexit__(exc_type, exc, tb)

    def _stage_multimodal_inputs(
        self,
        mm_data: Any,
        req_id: str,
    ) -> tuple[list[str], list[Path]]:
        staged_paths: list[str] = []
        ephemeral_files: list[Path] = []
        if not isinstance(mm_data, Mapping):
            return staged_paths, ephemeral_files

        raw_imgs: list[Any] = []
        for key in ("image", "images"):
            val = mm_data.get(key)
            if val is None:
                continue
            if isinstance(val, (list, tuple)):
                raw_imgs.extend(val)
            else:
                raw_imgs.append(val)

        if not raw_imgs:
            return staged_paths, ephemeral_files

        in_dir = (self.staging_dir or (self.engine.tmp_root / "omni_input_staging"))
        for idx, item in enumerate(raw_imgs):
            if isinstance(item, (str, Path)):
                staged_paths.append(str(item))
            elif hasattr(item, "save") and callable(item.save):
                in_dir.mkdir(parents=True, exist_ok=True)
                out_p = in_dir / f"{req_id}_in_{idx}.png"
                item.save(out_p, format="PNG")
                staged_paths.append(str(out_p))
                ephemeral_files.append(out_p)
        return staged_paths, ephemeral_files

    async def generate(
        self,
        prompt: str | Mapping[str, Any],
        sampling_params: OmniSamplingParamsLike | None = None,
        *,
        request_id: str | None = None,
        session_id: str | None = None,
        close_session: bool | None = None,
    ) -> UnifiedGenerationOutput:
        if request_id is None:
            self._req_seq += 1
            eff_req_id = f"omni_req_{self._req_seq}"
        else:
            eff_req_id = str(request_id)

        if session_id is None:
            self._ephemeral_seq += 1
            eff_session_id = f"omni_ephem_{self._ephemeral_seq}"
            eff_close = True if close_session is None else bool(close_session)
        else:
            eff_session_id = str(session_id)
            eff_close = False if close_session is None else bool(close_session)

        raw_sp_extra = getattr(sampling_params, "extra_args", None) if sampling_params is not None else None
        sp_extra: dict[str, Any] = dict(raw_sp_extra) if isinstance(raw_sp_extra, Mapping) else {}

        if isinstance(prompt, str):
            prompt_text = prompt
            explicit_plan = sp_extra.get("modality_plan")
            modalities = sp_extra.get("modalities")
            raw_image_paths = list(sp_extra.get("image_paths") or ())
            mm_data = sp_extra.get("multi_modal_data")
            use_prev_image = bool(sp_extra.get("use_prev_image", False))
            explicit_save_path = sp_extra.get("save_image_path")
        elif isinstance(prompt, Mapping):
            prompt_text = str(prompt.get("prompt", ""))
            explicit_plan = prompt.get("modality_plan") or sp_extra.get("modality_plan")
            modalities = prompt.get("modalities") if "modalities" in prompt else sp_extra.get("modalities")
            raw_image_paths = list(prompt.get("image_paths") or sp_extra.get("image_paths") or ())
            mm_data = prompt.get("multi_modal_data") if "multi_modal_data" in prompt else sp_extra.get("multi_modal_data")
            use_prev_image = bool(prompt.get("use_prev_image", sp_extra.get("use_prev_image", False)))
            explicit_save_path = prompt.get("save_image_path") or sp_extra.get("save_image_path")
        else:
            raise TypeError(f"prompt must be str or Mapping, got {type(prompt).__name__}")

        staged_mm_paths, ephemeral_inputs = self._stage_multimodal_inputs(mm_data, eff_req_id)
        all_image_paths = tuple(str(p) for p in (*raw_image_paths, *staged_mm_paths))
        modality_plan = _infer_modality_plan(
            explicit_plan=explicit_plan,
            modalities=modalities,
            has_images=bool(all_image_paths),
            use_prev_image=use_prev_image,
            sampling_params=sampling_params,
            extra_args=sp_extra,
        )

        raw_h = getattr(sampling_params, "height", None) if sampling_params is not None else None
        raw_w = getattr(sampling_params, "width", None) if sampling_params is not None else None
        raw_steps = getattr(sampling_params, "num_inference_steps", None) if sampling_params is not None else None
        raw_max_tok = getattr(sampling_params, "max_tokens", None) if sampling_params is not None else None
        raw_seed = getattr(sampling_params, "seed", None) if sampling_params is not None else None

        height = int(raw_h) if raw_h is not None else int(sp_extra.get("height", 512))
        width = int(raw_w) if raw_w is not None else int(sp_extra.get("width", 512))
        dit_steps = int(raw_steps) if raw_steps is not None else int(sp_extra.get("dit_steps", 20))
        max_ar_tokens = int(raw_max_tok) if raw_max_tok is not None else int(sp_extra.get("max_ar_tokens", 48))
        if raw_seed is not None:
            seed: int | None = int(raw_seed)
        elif sp_extra.get("seed") is not None:
            seed = int(sp_extra["seed"])
        else:
            seed = None

        save_image_path: Path | None = None
        if explicit_save_path is not None:
            save_image_path = Path(explicit_save_path)
        elif modality_plan != "ar_only" and self.staging_dir is not None:
            self.staging_dir.mkdir(parents=True, exist_ok=True)
            save_image_path = self.staging_dir / f"{eff_req_id}.png"

        return_pil = bool(sp_extra.get("return_pil", modality_plan != "ar_only"))
        turn_req = TurnRequest(
            prompt=prompt_text,
            modality_plan=modality_plan,
            image_paths=all_image_paths,
            use_prev_image=use_prev_image,
            height=height,
            width=width,
            dit_steps=dit_steps,
            max_ar_tokens=max_ar_tokens,
            seed=seed,
            save_image_path=save_image_path,
            return_pil=return_pil,
            end_session=eff_close,
            extra_args=sp_extra,
        )

        try:
            turn_res = await self.engine.submit_turn(eff_session_id, turn_req)
        finally:
            for ep in ephemeral_inputs:
                ep.unlink(missing_ok=True)

        images = (turn_res.image_pil,) if turn_res.image_pil is not None else ()
        image_paths = (turn_res.image_path,) if turn_res.image_path is not None else ()
        return UnifiedGenerationOutput(
            request_id=eff_req_id,
            session_id=eff_session_id,
            status=turn_res.status,
            text=turn_res.text,
            images=images,
            image_paths=image_paths,
            turn=turn_res,
        )

    def generate_sync(
        self,
        prompt: str | Mapping[str, Any],
        sampling_params: OmniSamplingParamsLike | None = None,
        *,
        request_id: str | None = None,
        session_id: str | None = None,
        close_session: bool | None = None,
    ) -> UnifiedGenerationOutput:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("generate_sync() cannot be called from an active event loop; await generate() instead")

        async def _run() -> UnifiedGenerationOutput:
            out = await self.generate(
                prompt,
                sampling_params,
                request_id=request_id,
                session_id=session_id,
                close_session=close_session,
            )
            await self.engine._drain_bg_releases()
            return out

        return asyncio.run(_run())

    async def close_session(self, session_id: str) -> None:
        await self.engine.close_session(session_id)

    async def abort(self, session_id: str) -> None:
        await self.engine.close_session(session_id)

    async def health(self, *, include_workers: bool = False) -> ClusterSnapshot:
        return await self.engine.health(include_workers=include_workers)


__all__ = [
    "OmniConfigLike",
    "OmniSamplingParamsLike",
    "UnifiedGenerationOutput",
    "VllmOmniUnifiedBackend",
]
