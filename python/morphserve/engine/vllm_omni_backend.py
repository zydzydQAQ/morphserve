"""Protocol-typed vLLM-Omni unified backend, `CrossfadeAsyncOmni`, `CrossfadeOmni`, and deploy YAML parser (zero vllm imports)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
from types import MappingProxyType, SimpleNamespace
from typing import Any, Literal, Protocol, runtime_checkable

from morphserve.models.registry import resolve_use_unified_runtime
from morphserve.router import resolve_runtime_topology

from .cluster_engine import sanitize_filename_token
from .config import EnginePolicyConfig
from .serving_engine import ClusterSnapshot, CrossfadeServingEngine, TurnRequest, TurnResult
from .worker_runtime import WorkerFleet

_MODALITY_TEXT_TOKENS = frozenset({"text", "ar", "cot", "understand", "vqa"})
_MODALITY_IMAGE_TOKENS = frozenset({"image", "img", "dit", "diffusion", "generate", "edit"})
_INT_RE = re.compile(r"^[+-]?(?:0|[1-9][0-9]*)$")
_FLOAT_RE = re.compile(r"^[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+(?:[eE][+-]?[0-9]+)|[0-9]+\.[0-9]*[eE][+-]?[0-9]+)$")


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
class _MergedSamplingParams:
    """Immutable structural `OmniSamplingParamsLike` folded from 1..N stage sampling param objects."""

    height: int | None = None
    width: int | None = None
    num_inference_steps: int | None = None
    max_tokens: int | None = None
    seed: int | None = None
    extra_args: Mapping[str, Any] | None = None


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

    @property
    def finished(self) -> bool:
        return True

    @property
    def final_output_type(self) -> Literal["image", "text"]:
        return "image" if (self.images or self.image_paths) else "text"

    @property
    def outputs(self) -> tuple[Any, ...]:
        return (SimpleNamespace(text=self.text),) if self.text else ()


def _extract_sp_field(item: Any, field_name: str) -> Any:
    if isinstance(item, Mapping):
        return item.get(field_name)
    return getattr(item, field_name, None)


def merge_sampling_params_list(sampling_params_list: Any) -> OmniSamplingParamsLike | None:
    """Fold 1 or `[ar_sp, dit_sp, ...]` sampling-param objects into one structural `OmniSamplingParamsLike`."""
    if sampling_params_list is None:
        return None
    if isinstance(sampling_params_list, (Mapping, str, bytes)) or not isinstance(sampling_params_list, Iterable):
        items = [sampling_params_list]
    else:
        items = list(sampling_params_list)

    filtered = [it for it in items if it is not None]
    if not filtered:
        return None

    height: int | None = None
    width: int | None = None
    num_inference_steps: int | None = None
    max_tokens: int | None = None
    seed: int | None = None
    merged_extra: dict[str, Any] = {}

    for item in filtered:
        v_h = _extract_sp_field(item, "height")
        if v_h is not None:
            height = int(v_h)
        v_w = _extract_sp_field(item, "width")
        if v_w is not None:
            width = int(v_w)
        v_steps = _extract_sp_field(item, "num_inference_steps")
        if v_steps is None:
            v_steps = _extract_sp_field(item, "dit_steps")
        if v_steps is not None:
            num_inference_steps = int(v_steps)
        v_max = _extract_sp_field(item, "max_tokens")
        if v_max is None:
            v_max = _extract_sp_field(item, "max_ar_tokens")
        if v_max is not None:
            max_tokens = int(v_max)
        v_seed = _extract_sp_field(item, "seed")
        if v_seed is not None:
            seed = int(v_seed)
        raw_extra = _extract_sp_field(item, "extra_args")
        if isinstance(raw_extra, Mapping):
            merged_extra.update(dict(raw_extra))

    return _MergedSamplingParams(
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
        max_tokens=max_tokens,
        seed=seed,
        extra_args=MappingProxyType(merged_extra) if merged_extra else None,
    )


# ---------------------------------------------------------------------------
# Pure-stdlib YAML subset parser + vLLM-Omni deploy YAML extractor
# ---------------------------------------------------------------------------


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _split_yaml_key_val(text: str) -> tuple[str, str] | None:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            if idx + 1 == len(text) or text[idx + 1].isspace():
                key = text[:idx].strip()
                val = text[idx + 1 :].strip()
                if len(key) >= 2 and ((key[0] == key[-1] == '"') or (key[0] == key[-1] == "'")):
                    key = key[1:-1]
                return (key, val) if key else None
    return None


def _split_flow_items(inner: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    in_single = False
    in_double = False
    escaped = False
    for ch in inner:
        if escaped:
            cur.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_double:
            cur.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            cur.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            cur.append(ch)
        elif not in_single and not in_double and ch in "[{":
            depth += 1
            cur.append(ch)
        elif not in_single and not in_double and ch in "]}":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0 and not in_single and not in_double:
            tok = "".join(cur).strip()
            if tok:
                parts.append(tok)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


_YAML_SIMPLE_ESCAPES: dict[str, str] = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "b": "\b",
    "f": "\f",
    "0": "\x00",
    "a": "\a",
    "v": "\v",
    "e": "\x1b",
    " ": " ",
}


def _decode_yaml_double_quoted(s: str) -> str:
    """Decode a YAML double-quoted scalar while preserving arbitrary non-ASCII UTF-8 text."""
    try:
        decoded = json.loads(s)
        if isinstance(decoded, str):
            return decoded
    except Exception:
        pass
    inner = s[1:-1]
    out: list[str] = []
    i, n = 0, len(inner)
    while i < n:
        ch = inner[i]
        if ch != "\\" or i + 1 >= n:
            out.append(ch)
            i += 1
            continue
        esc = inner[i + 1]
        if esc in _YAML_SIMPLE_ESCAPES:
            out.append(_YAML_SIMPLE_ESCAPES[esc])
            i += 2
        elif esc == "x" and i + 4 <= n:
            try:
                out.append(chr(int(inner[i + 2 : i + 4], 16)))
                i += 4
                continue
            except ValueError:
                out.append("\\x")
                i += 2
        elif esc == "u" and i + 6 <= n:
            try:
                out.append(chr(int(inner[i + 2 : i + 6], 16)))
                i += 6
                continue
            except ValueError:
                out.append("\\u")
                i += 2
        elif esc == "U" and i + 10 <= n:
            try:
                out.append(chr(int(inner[i + 2 : i + 10], 16)))
                i += 10
                continue
            except ValueError:
                out.append("\\U")
                i += 2
        else:
            out.append(esc)
            i += 2
    return "".join(out)


def _parse_yaml_scalar_or_flow(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return None
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return _decode_yaml_double_quoted(s)
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        return [_parse_yaml_scalar_or_flow(tok) for tok in _split_flow_items(inner)] if inner else []
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        out: dict[str, Any] = {}
        if inner:
            for tok in _split_flow_items(inner):
                kv = _split_yaml_key_val(tok)
                if kv is not None:
                    out[kv[0]] = _parse_yaml_scalar_or_flow(kv[1])
        return out
    low = s.lower()
    if low in ("null", "~", "none"):
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    if _INT_RE.match(s):
        return int(s)
    if _FLOAT_RE.match(s):
        return float(s)
    return s


def _parse_yaml_stdlib(text: str) -> Any:
    """Minimal pure-stdlib YAML subset parser supporting mappings, sequences, flow literals, and comments."""
    lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        stripped = cleaned.lstrip(" ")
        if not stripped or stripped in ("---", "..."):
            continue
        indent = len(cleaned) - len(stripped)
        lines.append((indent, stripped))
    if not lines:
        return {}

    def _is_seq_line(content: str) -> bool:
        return content == "-" or content.startswith("- ")

    def _parse_block(idx: int, base_indent: int) -> tuple[Any, int]:
        _, content = lines[idx]
        if _is_seq_line(content):
            return _parse_seq(idx, base_indent)
        if _split_yaml_key_val(content) is not None:
            return _parse_map(idx, base_indent)
        return _parse_yaml_scalar_or_flow(content), idx + 1

    def _parse_seq(idx: int, base_indent: int) -> tuple[list[Any], int]:
        out: list[Any] = []
        while idx < len(lines):
            indent, content = lines[idx]
            if indent != base_indent or not _is_seq_line(content):
                break
            rest = content[1:].strip()
            idx += 1
            if not rest:
                if idx < len(lines) and lines[idx][0] > base_indent:
                    item, idx = _parse_block(idx, lines[idx][0])
                else:
                    item = None
            else:
                kv = _split_yaml_key_val(rest)
                if kv is not None:
                    k, v_str = kv
                    if v_str:
                        first_val = _parse_yaml_scalar_or_flow(v_str)
                    elif idx < len(lines) and lines[idx][0] > base_indent:
                        first_val, idx = _parse_block(idx, lines[idx][0])
                    else:
                        first_val = None
                    item_dict: dict[str, Any] = {k: first_val}
                    while idx < len(lines) and lines[idx][0] > base_indent:
                        sub_map, idx = _parse_map(idx, lines[idx][0])
                        if not sub_map:
                            break
                        item_dict.update(sub_map)
                    item = item_dict
                else:
                    item = _parse_yaml_scalar_or_flow(rest)
            out.append(item)
        return out, idx

    def _parse_map(idx: int, base_indent: int) -> tuple[dict[str, Any], int]:
        out: dict[str, Any] = {}
        while idx < len(lines):
            indent, content = lines[idx]
            if indent != base_indent or _is_seq_line(content):
                break
            kv = _split_yaml_key_val(content)
            if kv is None:
                break
            k, v_str = kv
            idx += 1
            if v_str:
                val = _parse_yaml_scalar_or_flow(v_str)
            elif idx < len(lines) and (
                lines[idx][0] > base_indent
                or (lines[idx][0] == base_indent and _is_seq_line(lines[idx][1]))
            ):
                val, idx = _parse_block(idx, lines[idx][0])
            else:
                val = None
            out[k] = val
        return out, idx

    parsed, _ = _parse_block(0, lines[0][0])
    return parsed


def _parse_device_ids(raw_devices: Any) -> set[str]:
    ids: set[str] = set()
    if raw_devices is None or isinstance(raw_devices, bool):
        return ids
    if isinstance(raw_devices, int):
        ids.add(str(raw_devices))
        return ids
    if isinstance(raw_devices, str):
        for tok in raw_devices.split(","):
            t = tok.strip()
            if not t:
                continue
            if t.lower().startswith("cuda:"):
                t = t.split(":", 1)[1].strip()
            if "-" in t:
                lo_s, hi_s = t.split("-", 1)
                if lo_s.strip().isdigit() and hi_s.strip().isdigit():
                    lo, hi = int(lo_s.strip()), int(hi_s.strip())
                    if lo <= hi:
                        ids.update(str(i) for i in range(lo, hi + 1))
                        continue
            ids.add(t)
        return ids
    if isinstance(raw_devices, Iterable):
        for entry in raw_devices:
            ids.update(_parse_device_ids(entry))
    return ids


def parse_omni_deploy_config(path: Path | str) -> dict[str, Any]:
    """Parse a vLLM-Omni deploy YAML (`bagel.yaml`, `bagel_single_stage.yaml`, `bagel_think.yaml`)."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Omni deploy config not found: {cfg_path}")
    raw_text = cfg_path.read_text(encoding="utf-8")

    try:
        import yaml  # type: ignore

        doc = yaml.safe_load(raw_text)
    except ImportError:
        doc = _parse_yaml_stdlib(raw_text)

    if doc is None:
        doc = {}
    if not isinstance(doc, Mapping):
        raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(doc).__name__}")

    pipeline = str(doc.get("pipeline") or cfg_path.stem).strip()
    raw_stages = doc.get("stages")
    if raw_stages is None:
        raw_stages = doc.get("stage_args")
    stages: list[dict[str, Any]] = [dict(s) for s in raw_stages if isinstance(s, Mapping)] if isinstance(raw_stages, Sequence) else []

    device_ids: set[str] = set()
    merged_default_sp: dict[str, Any] = {}
    if isinstance(doc.get("default_sampling_params"), Mapping):
        merged_default_sp.update(dict(doc["default_sampling_params"]))

    for stage in stages:
        device_ids.update(_parse_device_ids(stage.get("devices")))
        runtime_cfg = stage.get("runtime")
        if isinstance(runtime_cfg, Mapping):
            device_ids.update(_parse_device_ids(runtime_cfg.get("devices")))
        stage_sp = stage.get("default_sampling_params")
        if isinstance(stage_sp, Mapping):
            merged_default_sp.update(dict(stage_sp))

    if not device_ids and doc.get("devices") is not None:
        device_ids.update(_parse_device_ids(doc.get("devices")))

    if device_ids:
        num_gpus = len(device_ids)
    elif doc.get("num_gpus") is not None:
        num_gpus = max(1, int(doc["num_gpus"]))
    else:
        num_gpus = 1

    extra_args: dict[str, Any] = {}
    if isinstance(doc.get("extra_args"), Mapping):
        extra_args.update(dict(doc["extra_args"]))
    if isinstance(merged_default_sp.get("extra_args"), Mapping):
        extra_args.update(dict(merged_default_sp["extra_args"]))
    if "think" in pipeline.lower() or bool(doc.get("think") or doc.get("enable_think")):
        extra_args["think"] = True

    if extra_args:
        merged_default_sp["extra_args"] = dict(extra_args)

    result: dict[str, Any] = {
        "pipeline": pipeline,
        "num_gpus": int(num_gpus),
        "default_sampling_params": merged_default_sp,
        "extra_args": extra_args,
        "stages": stages,
        "config_path": str(cfg_path),
    }
    for passthrough_key in ("model", "model_class_name", "policy"):
        if doc.get(passthrough_key) is not None:
            result[passthrough_key] = doc[passthrough_key]
    return result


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
        default_sampling_params: Mapping[str, Any] | None = None,
        default_extra_args: Mapping[str, Any] | None = None,
    ) -> None:
        self.engine = engine
        self.staging_dir: Path | None = Path(staging_dir) if staging_dir is not None else None
        self.default_sampling_params: dict[str, Any] = (
            dict(default_sampling_params) if isinstance(default_sampling_params, Mapping) else {}
        )
        merged_default_extra: dict[str, Any] = {}
        if isinstance(self.default_sampling_params.get("extra_args"), Mapping):
            merged_default_extra.update(dict(self.default_sampling_params["extra_args"]))
        if isinstance(default_extra_args, Mapping):
            merged_default_extra.update(dict(default_extra_args))
        self.default_extra_args: dict[str, Any] = merged_default_extra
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
        use_unified_runtime: bool | None = None,
        default_sampling_params: Mapping[str, Any] | None = None,
        default_extra_args: Mapping[str, Any] | None = None,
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

        eff_topo = (
            getattr(fleet, "topology", None)
            if fleet is not None and getattr(fleet, "topology", None) is not None
            else resolve_runtime_topology(
                int(eff_policy.num_gpus),
                gpus_per_node=min(8, max(1, int(eff_policy.num_gpus))),
            )
        )
        eff_fleet = fleet
        if eff_fleet is None and use_unified_runtime is not None:
            from .worker_proc import MpSpawnGpuWorkerFleet

            eff_fleet = MpSpawnGpuWorkerFleet(
                eff_policy,
                Path(model_str),
                Path(bench_root),
                topology=eff_topo,
                use_unified_runtime=bool(use_unified_runtime),
            )

        eff_tmp_root = Path(tmp_root) if tmp_root is not None else Path("/tmp/morphserve_engine_tmp")
        engine = CrossfadeServingEngine(
            eff_policy,
            model_dir=Path(model_str),
            bench_root=Path(bench_root),
            tmp_root=eff_tmp_root,
            fleet=eff_fleet,
            topology=eff_topo,
        )
        return cls(
            engine,
            staging_dir=staging_dir,
            default_sampling_params=default_sampling_params,
            default_extra_args=default_extra_args,
        )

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
        safe_req_id = sanitize_filename_token(req_id)
        for idx, item in enumerate(raw_imgs):
            if isinstance(item, (str, Path)):
                staged_paths.append(str(item))
            elif hasattr(item, "save") and callable(item.save):
                in_dir.mkdir(parents=True, exist_ok=True)
                out_p = in_dir / f"{safe_req_id}_in_{idx}.png"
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
        req_sp_extra: dict[str, Any] = dict(raw_sp_extra) if isinstance(raw_sp_extra, Mapping) else {}
        sp_extra: dict[str, Any] = {**self.default_extra_args, **req_sp_extra}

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

        def_sp = self.default_sampling_params

        def _resolve_int(
            req_val: Any,
            extra_key: str,
            default_keys: tuple[str, ...],
            fallback: int,
        ) -> int:
            if req_val is not None:
                return int(req_val)
            if req_sp_extra.get(extra_key) is not None:
                return int(req_sp_extra[extra_key])
            for dk in default_keys:
                if def_sp.get(dk) is not None:
                    return int(def_sp[dk])
            if self.default_extra_args.get(extra_key) is not None:
                return int(self.default_extra_args[extra_key])
            return fallback

        height = _resolve_int(raw_h, "height", ("height",), 512)
        width = _resolve_int(raw_w, "width", ("width",), 512)
        dit_steps = _resolve_int(raw_steps, "dit_steps", ("num_inference_steps", "dit_steps"), 20)
        max_ar_tokens = _resolve_int(raw_max_tok, "max_ar_tokens", ("max_tokens", "max_ar_tokens"), 48)
        if raw_seed is not None:
            seed: int | None = int(raw_seed)
        elif req_sp_extra.get("seed") is not None:
            seed = int(req_sp_extra["seed"])
        elif def_sp.get("seed") is not None:
            seed = int(def_sp["seed"])
        elif self.default_extra_args.get("seed") is not None:
            seed = int(self.default_extra_args["seed"])
        else:
            seed = None

        save_image_path: Path | None = None
        if explicit_save_path is not None:
            save_image_path = Path(explicit_save_path)
        elif modality_plan != "ar_only" and self.staging_dir is not None:
            self.staging_dir.mkdir(parents=True, exist_ok=True)
            save_image_path = self.staging_dir / f"{sanitize_filename_token(eff_req_id)}.png"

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


class CrossfadeAsyncOmni:
    """Async drop-in facade over `VllmOmniUnifiedBackend` matching multi-stage `AsyncOmni` call shapes."""

    def __init__(
        self,
        model: str | Path,
        *,
        deploy_config: Path | str | None = None,
        policy: EnginePolicyConfig | str | None = None,
        num_gpus: int | None = None,
        fleet: WorkerFleet | None = None,
        use_unified_runtime: bool | None = None,
        model_class_name: str | None = None,
        bench_root: Path = Path("."),
        tmp_root: Path | None = None,
        staging_dir: Path | None = None,
        backend: VllmOmniUnifiedBackend | None = None,
        **policy_overrides: Any,
    ) -> None:
        self.model = str(model)
        self.deploy_config: dict[str, Any] = (
            parse_omni_deploy_config(Path(deploy_config)) if deploy_config is not None else {}
        )
        self._default_sampling_params: dict[str, Any] = dict(self.deploy_config.get("default_sampling_params") or {})
        self._default_extra_args: dict[str, Any] = dict(self.deploy_config.get("extra_args") or {})
        self.use_unified_runtime: bool = resolve_use_unified_runtime(use_unified_runtime)

        if backend is not None:
            self.backend = backend
            if self._default_sampling_params:
                self.backend.default_sampling_params = {
                    **self._default_sampling_params,
                    **dict(self.backend.default_sampling_params),
                }
            if self._default_extra_args:
                self.backend.default_extra_args = {
                    **self._default_extra_args,
                    **dict(self.backend.default_extra_args),
                }
        else:
            eff_policy_arg: EnginePolicyConfig | str = (
                policy if policy is not None else (self.deploy_config.get("policy") or "morphserve")
            )
            eff_num_gpus = max(
                1,
                int(
                    num_gpus
                    if num_gpus is not None
                    else (
                        eff_policy_arg.num_gpus
                        if isinstance(eff_policy_arg, EnginePolicyConfig)
                        else self.deploy_config.get("num_gpus", 1)
                    )
                ),
            )
            eff_cls = model_class_name or self.deploy_config.get("model_class_name")
            od_cfg = SimpleNamespace(model=self.model, num_gpus=eff_num_gpus, model_class_name=eff_cls)
            self.backend = VllmOmniUnifiedBackend.from_omni_config(
                od_cfg,
                policy=eff_policy_arg,
                fleet=fleet,
                bench_root=bench_root,
                tmp_root=tmp_root,
                staging_dir=staging_dir,
                use_unified_runtime=use_unified_runtime,
                default_sampling_params=self._default_sampling_params,
                default_extra_args=self._default_extra_args,
                **policy_overrides,
            )

    @property
    def engine(self) -> CrossfadeServingEngine:
        return self.backend.engine

    def start(self) -> dict[str, Any]:
        return self.backend.start()

    def shutdown(self) -> None:
        self.backend.shutdown()

    close = shutdown

    def __enter__(self) -> "CrossfadeAsyncOmni":
        self.backend.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.backend.__exit__(exc_type, exc, tb)

    async def __aenter__(self) -> "CrossfadeAsyncOmni":
        await self.backend.__aenter__()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.backend.__aexit__(exc_type, exc, tb)

    def _resolve_sampling_params(self, sampling_params_list: Any) -> OmniSamplingParamsLike | None:
        caller_sp = merge_sampling_params_list(sampling_params_list)
        if caller_sp is None:
            # Return `None` so `VllmOmniUnifiedBackend.generate` runs `_infer_modality_plan` FIRST
            # (routing plain-text prompts to `ar_only`), and then resolves `default_sampling_params`
            # (`max_tokens`, `seed`, etc.) and `default_extra_args` without leaking DiT fields.
            return None

        if not self._default_sampling_params and not self._default_extra_args:
            return caller_sp

        has_dit = any(
            getattr(caller_sp, attr, None) is not None
            for attr in ("height", "width", "num_inference_steps")
        )
        def_sp = self._default_sampling_params
        ambient = _MergedSamplingParams(
            height=(def_sp.get("height") if has_dit else None),
            width=(def_sp.get("width") if has_dit else None),
            num_inference_steps=(
                def_sp.get("num_inference_steps", def_sp.get("dit_steps")) if has_dit else None
            ),
            max_tokens=(
                None if has_dit else def_sp.get("max_tokens", def_sp.get("max_ar_tokens"))
            ),
            seed=def_sp.get("seed"),
            extra_args=self._default_extra_args or None,
        )
        return merge_sampling_params_list([ambient, caller_sp])

    async def generate(
        self,
        prompt: str | Mapping[str, Any],
        request_id: str | None = None,
        sampling_params_list: Any = None,
        *,
        session_id: str | None = None,
        close_session: bool | None = None,
    ) -> AsyncIterator[UnifiedGenerationOutput]:
        merged_sp = self._resolve_sampling_params(sampling_params_list)
        out = await self.backend.generate(
            prompt,
            merged_sp,
            request_id=request_id,
            session_id=session_id,
            close_session=close_session,
        )
        yield out

    async def abort(self, session_id: str) -> None:
        await self.backend.abort(session_id)

    async def close_session(self, session_id: str) -> None:
        await self.backend.close_session(session_id)

    async def health(self, *, include_workers: bool = False) -> ClusterSnapshot:
        return await self.backend.health(include_workers=include_workers)


class CrossfadeOmni:
    """Synchronous drop-in facade over `CrossfadeAsyncOmni` returning `list[UnifiedGenerationOutput]`."""

    def __init__(
        self,
        model: str | Path,
        *,
        deploy_config: Path | str | None = None,
        policy: EnginePolicyConfig | str | None = None,
        num_gpus: int | None = None,
        fleet: WorkerFleet | None = None,
        use_unified_runtime: bool | None = None,
        model_class_name: str | None = None,
        bench_root: Path = Path("."),
        tmp_root: Path | None = None,
        staging_dir: Path | None = None,
        backend: VllmOmniUnifiedBackend | None = None,
        **policy_overrides: Any,
    ) -> None:
        self._async_omni = CrossfadeAsyncOmni(
            model,
            deploy_config=deploy_config,
            policy=policy,
            num_gpus=num_gpus,
            fleet=fleet,
            use_unified_runtime=use_unified_runtime,
            model_class_name=model_class_name,
            bench_root=bench_root,
            tmp_root=tmp_root,
            staging_dir=staging_dir,
            backend=backend,
            **policy_overrides,
        )

    @property
    def backend(self) -> VllmOmniUnifiedBackend:
        return self._async_omni.backend

    @property
    def engine(self) -> CrossfadeServingEngine:
        return self._async_omni.engine

    @property
    def deploy_config(self) -> dict[str, Any]:
        return self._async_omni.deploy_config

    def start(self) -> dict[str, Any]:
        return self._async_omni.start()

    def shutdown(self) -> None:
        self._async_omni.shutdown()

    close = shutdown

    def __enter__(self) -> "CrossfadeOmni":
        self._async_omni.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._async_omni.__exit__(exc_type, exc, tb)

    async def health(self, *, include_workers: bool = False) -> ClusterSnapshot:
        return await self._async_omni.health(include_workers=include_workers)

    def generate(
        self,
        prompts: str | Mapping[str, Any] | Sequence[str | Mapping[str, Any]],
        sampling_params_list: Any = None,
        *,
        session_id: str | None = None,
        close_session: bool | None = None,
    ) -> list[UnifiedGenerationOutput]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("CrossfadeOmni.generate() cannot be called inside an active event loop; use CrossfadeAsyncOmni")

        prompt_list: list[str | Mapping[str, Any]] = (
            [prompts] if isinstance(prompts, (str, Mapping)) else list(prompts)
        )
        if not prompt_list:
            return []

        async def _one(
            p: str | Mapping[str, Any],
            *,
            sid: str | None,
            close_flag: bool | None,
        ) -> UnifiedGenerationOutput:
            last: UnifiedGenerationOutput | None = None
            async for out in self._async_omni.generate(
                p,
                sampling_params_list=sampling_params_list,
                session_id=sid,
                close_session=close_flag,
            ):
                last = out
            assert last is not None
            return last

        async def _run() -> list[UnifiedGenerationOutput]:
            results: list[UnifiedGenerationOutput] = []
            if session_id is not None:
                n = len(prompt_list)
                for idx, p in enumerate(prompt_list):
                    eff_close = close_session if idx == (n - 1) else False
                    results.append(await _one(p, sid=session_id, close_flag=eff_close))
            else:
                results = list(
                    await asyncio.gather(
                        *(_one(p, sid=None, close_flag=close_session) for p in prompt_list)
                    )
                )
            await self._async_omni.engine._drain_bg_releases()
            return results

        return asyncio.run(_run())


__all__ = [
    "CrossfadeAsyncOmni",
    "CrossfadeOmni",
    "OmniConfigLike",
    "OmniSamplingParamsLike",
    "UnifiedGenerationOutput",
    "VllmOmniUnifiedBackend",
    "merge_sampling_params_list",
    "parse_omni_deploy_config",
]
