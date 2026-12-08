"""Zero-dependency ASGI 3.0 & HTTP/1.1 serving facade for Crossfade (`crossfade-serve`)."""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections.abc import Mapping, Sequence
from http import HTTPStatus
import io
import json
from pathlib import Path
import re
import time
from types import SimpleNamespace
from typing import Any
from urllib.parse import unquote, urlsplit
import uuid

from morphserve.engine.vllm_omni_backend import (
    UnifiedGenerationOutput,
    VllmOmniUnifiedBackend,
    merge_sampling_params_list,
    parse_omni_deploy_config,
)
from morphserve.engine.worker_runtime import WorkerFleet

_SIZE_RE = re.compile(r"^\s*(\d+)\s*[xX]\s*(\d+)\s*$")
_SESSION_PATH_RE = re.compile(r"^/v1/sessions/([^/]+)$")
_STRIPPED_HTTP_EXTRA_KEYS = frozenset({
    "save_image_path",
    "save_tmp_image_path",
    "image_paths",
    "multi_modal_data",
})
_DEFAULT_MAX_BODY_BYTES = 32 * 1024 * 1024
_DEFAULT_READ_TIMEOUT_S = 30.0


class _HttpBadRequestError(ValueError):
    """Internal HTTP framing/syntax error mapped to 400 Bad Request."""


class _HttpBodyTooLargeError(ValueError):
    """Internal HTTP payload-size error mapped to 413 Payload Too Large."""


def _parse_optional_int(val: Any, field_name: str, *, min_val: int | None = None) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"'{field_name}' must be an integer, not bool")
    try:
        parsed = int(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer for '{field_name}': {val!r}") from exc
    if min_val is not None and parsed < min_val:
        raise ValueError(f"'{field_name}' must be >= {min_val}, got {parsed}")
    return parsed


def _sanitize_http_extra_args(raw_extra: Any) -> dict[str, Any]:
    if not isinstance(raw_extra, Mapping):
        return {}
    return {
        str(k): v
        for k, v in raw_extra.items()
        if str(k) not in _STRIPPED_HTTP_EXTRA_KEYS
    }


def _json_response(
    status: int,
    payload: Any,
    extra_headers: Mapping[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    headers = {"content-type": "application/json; charset=utf-8"}
    if extra_headers:
        headers.update({k.lower(): str(v) for k, v in extra_headers.items()})
    return int(status), headers, body


def _error_response(status: int, message: str, *, err_type: str = "invalid_request_error") -> tuple[int, dict[str, str], bytes]:
    return _json_response(status, {"error": {"message": str(message), "type": err_type}})


def _encode_output_images_b64(out: UnifiedGenerationOutput) -> list[str]:
    encoded: list[str] = []
    for p_str in out.image_paths:
        p = Path(p_str)
        if p.is_file():
            encoded.append(base64.b64encode(p.read_bytes()).decode("ascii"))
    if encoded:
        return encoded
    for img in out.images:
        if hasattr(img, "save") and callable(img.save):
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            encoded.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    return encoded


def _decode_data_uri(uri: str) -> tuple[str, bytes]:
    header, sep, data_part = uri.partition(",")
    if not sep:
        raise ValueError("malformed data URI (missing comma separator)")
    media_type = header[len("data:") :].split(";", 1)[0].strip().lower()
    if ";base64" in header.lower():
        try:
            raw = base64.b64decode(data_part, validate=True)
        except Exception as exc:
            raise ValueError(f"malformed base64 data URI: {exc}") from exc
        return media_type, raw
    return media_type, unquote(data_part).encode("utf-8")


def _image_ext_for_data(media_type: str, raw_bytes: bytes) -> str:
    if media_type == "image/png" or raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if media_type in ("image/jpeg", "image/jpg") or raw_bytes.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if media_type == "image/webp" or (len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP"):
        return ".webp"
    return ".bin"


def _resolve_allowed_local_path(
    raw_path: str,
    *,
    allow_local_file_urls: bool,
    allowed_local_dirs: tuple[Path, ...],
) -> str:
    if not allow_local_file_urls:
        raise ValueError(
            "Local file image URLs/paths are disabled; provide a base64 data: URI or enable allow_local_file_urls"
        )
    if not allowed_local_dirs:
        raise ValueError("allow_local_file_urls=True requires non-empty allowed_local_dirs")
    candidate = Path(raw_path).resolve()
    for root in allowed_local_dirs:
        try:
            candidate.relative_to(root)
            return str(candidate)
        except ValueError:
            continue
    raise ValueError(f"Local image path is outside allowed_local_dirs: {raw_path!r}")


def _extract_image_ref(
    raw_url: str,
    *,
    pil_images: list[Any],
    image_paths: list[str],
    ephemeral_files: list[Path],
    upload_dir: Path,
    allow_local_file_urls: bool = False,
    allowed_local_dirs: tuple[Path, ...] = (),
) -> None:
    _ = pil_images
    url = str(raw_url).strip()
    if not url:
        return
    if url.startswith("data:"):
        media_type, raw_bytes = _decode_data_uri(url)
        ext = _image_ext_for_data(media_type, raw_bytes)
        upload_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = upload_dir / f"upload_{uuid.uuid4().hex[:12]}{ext}"
        tmp_file.write_bytes(raw_bytes)
        image_paths.append(str(tmp_file))
        ephemeral_files.append(tmp_file)
        return
    if url.startswith("file://"):
        parsed = urlsplit(url)
        if parsed.netloc not in ("", "localhost"):
            raise ValueError(f"Unsupported remote host in file:// URL: {url!r}")
        local_path = unquote(parsed.path)
        if len(local_path) >= 3 and local_path[0] == "/" and local_path[2] == ":":
            local_path = local_path[1:]
        resolved = _resolve_allowed_local_path(
            local_path,
            allow_local_file_urls=allow_local_file_urls,
            allowed_local_dirs=allowed_local_dirs,
        )
        image_paths.append(resolved)
        return
    resolved = _resolve_allowed_local_path(
        url,
        allow_local_file_urls=allow_local_file_urls,
        allowed_local_dirs=allowed_local_dirs,
    )
    image_paths.append(resolved)


def _parse_chat_messages(
    messages: Any,
    *,
    upload_dir: Path,
    allow_local_file_urls: bool = False,
    allowed_local_dirs: tuple[Path, ...] = (),
) -> tuple[str, list[str], list[Any], list[Path]]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("'messages' must be a non-empty list")

    text_segments: list[str] = []
    image_paths: list[str] = []
    pil_images: list[Any] = []
    ephemeral_files: list[Path] = []

    try:
        for msg in messages:
            if not isinstance(msg, Mapping):
                raise ValueError("each message in 'messages' must be a JSON object")
            content = msg.get("content")
            if isinstance(content, str):
                if content:
                    text_segments.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, str):
                        if part:
                            text_segments.append(part)
                        continue
                    if not isinstance(part, Mapping):
                        continue
                    ptype = str(part.get("type", "")).strip().lower()
                    if ptype in ("text", "input_text"):
                        txt = str(part.get("text", ""))
                        if txt:
                            text_segments.append(txt)
                    elif ptype in ("image_url", "input_image", "image"):
                        img_obj = part.get("image_url") if "image_url" in part else part.get("image")
                        raw_url = img_obj.get("url", "") if isinstance(img_obj, Mapping) else str(img_obj or "")
                        _extract_image_ref(
                            raw_url,
                            pil_images=pil_images,
                            image_paths=image_paths,
                            ephemeral_files=ephemeral_files,
                            upload_dir=upload_dir,
                            allow_local_file_urls=allow_local_file_urls,
                            allowed_local_dirs=allowed_local_dirs,
                        )
            elif content is not None:
                text_segments.append(str(content))
    except BaseException:
        for ep in ephemeral_files:
            try:
                ep.unlink(missing_ok=True)
            except Exception:
                pass
        raise

    return "\n".join(text_segments), image_paths, pil_images, ephemeral_files


def _status_code_for_generation(status: str) -> int:
    if status == "ok":
        return 200
    if status == "rejected":
        return 429
    if status == "oom":
        return 503
    return 500


def _format_prometheus_metrics(snap: Any) -> str:
    lines = [
        "# HELP crossfade_active_sessions Number of currently active persistent CPTG sessions.",
        "# TYPE crossfade_active_sessions gauge",
        f"crossfade_active_sessions {int(snap.active_sessions)}",
        "# HELP crossfade_mean_expert_alpha Mean resident expert alpha across cluster GPUs.",
        "# TYPE crossfade_mean_expert_alpha gauge",
        f"crossfade_mean_expert_alpha {float(snap.mean_expert_alpha):.6f}",
        "# HELP crossfade_num_gpus Number of managed cluster GPUs.",
        "# TYPE crossfade_num_gpus gauge",
        f"crossfade_num_gpus {int(snap.num_gpus)}",
        "# HELP crossfade_faulted_ranks Number of currently faulted worker ranks.",
        "# TYPE crossfade_faulted_ranks gauge",
        f"crossfade_faulted_ranks {int(len(snap.faulted_ranks))}",
        "# HELP crossfade_work_steals_total Total cluster work-stealing handoffs performed.",
        "# TYPE crossfade_work_steals_total counter",
        f"crossfade_work_steals_total {int(snap.work_steals_total)}",
        "# HELP crossfade_queue_reorders_total Total memory-slack queue reorders performed.",
        "# TYPE crossfade_queue_reorders_total counter",
        f"crossfade_queue_reorders_total {int(snap.queue_reorders_total)}",
        "",
    ]
    return "\n".join(lines)


class CrossfadeServingApp:
    """Deep zero-dependency OpenAI-compatible & ASGI 3.0 serving application over `VllmOmniUnifiedBackend`."""

    def __init__(
        self,
        backend: VllmOmniUnifiedBackend,
        *,
        model_name: str | None = None,
        allow_local_file_urls: bool = False,
        allowed_local_dirs: Sequence[Path | str] = (),
        dedup_response_images: bool = False,
    ) -> None:
        self.backend = backend
        inferred_name = backend.engine.model_dir.name or str(backend.engine.model_dir) or "crossfade-model"
        self.model_name = str(model_name) if model_name else inferred_name
        self.allow_local_file_urls: bool = bool(allow_local_file_urls)
        self.allowed_local_dirs: tuple[Path, ...] = tuple(Path(d).resolve() for d in allowed_local_dirs)
        self.dedup_response_images: bool = bool(dedup_response_images)
        self._created_ts = int(time.time())

    async def handle_http(
        self,
        method: str,
        path: str,
        body: bytes = b"",
        headers: Mapping[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        _ = headers
        meth = str(method).upper().strip()
        raw_path = urlsplit(str(path)).path or "/"
        norm_path = raw_path.rstrip("/") if raw_path != "/" else "/"

        if norm_path == "/health":
            if meth != "GET":
                return _error_response(405, f"Method not allowed: {meth} {norm_path}", err_type="method_not_allowed")
            return await self._handle_health()

        if norm_path == "/metrics":
            if meth != "GET":
                return _error_response(405, f"Method not allowed: {meth} {norm_path}", err_type="method_not_allowed")
            return await self._handle_metrics()

        if norm_path == "/v1/models":
            if meth != "GET":
                return _error_response(405, f"Method not allowed: {meth} {norm_path}", err_type="method_not_allowed")
            return self._handle_models()

        if norm_path == "/v1/chat/completions":
            if meth != "POST":
                return _error_response(405, f"Method not allowed: {meth} {norm_path}", err_type="method_not_allowed")
            return await self._handle_chat_completions(body)

        if norm_path == "/v1/images/generations":
            if meth != "POST":
                return _error_response(405, f"Method not allowed: {meth} {norm_path}", err_type="method_not_allowed")
            return await self._handle_image_generations(body)

        m_sess = _SESSION_PATH_RE.match(norm_path)
        if m_sess is not None:
            if meth != "DELETE":
                return _error_response(405, f"Method not allowed: {meth} {norm_path}", err_type="method_not_allowed")
            session_id = unquote(m_sess.group(1))
            return await self._handle_delete_session(session_id)

        return _error_response(404, f"Not found: {meth} {norm_path}", err_type="not_found_error")

    async def _handle_health(self) -> tuple[int, dict[str, str], bytes]:
        snap = await self.backend.health(include_workers=False)
        healthy = bool(snap.started and len(snap.faulted_ranks) == 0)
        payload = {
            "status": "ok" if healthy else "unhealthy",
            "started": bool(snap.started),
            "epoch_id": int(snap.epoch_id),
            "num_gpus": int(snap.num_gpus),
            "active_sessions": int(snap.active_sessions),
            "faulted_ranks": {str(k): str(v) for k, v in snap.faulted_ranks.items()},
            "mean_expert_alpha": float(snap.mean_expert_alpha),
            "worker_alphas": {str(k): float(v) for k, v in snap.worker_alphas.items()},
            "worker_kv_free_bytes": {str(k): int(v) for k, v in snap.worker_kv_free_bytes.items()},
            "host_shmem_delta_gib": float(snap.host_shmem_delta_gib),
            "work_steals_total": int(snap.work_steals_total),
            "queue_reorders_total": int(snap.queue_reorders_total),
        }
        return _json_response(200 if healthy else 503, payload)

    async def _handle_metrics(self) -> tuple[int, dict[str, str], bytes]:
        snap = await self.backend.health(include_workers=False)
        txt = _format_prometheus_metrics(snap)
        return (
            200,
            {"content-type": "text/plain; version=0.0.4; charset=utf-8"},
            txt.encode("utf-8"),
        )

    def _handle_models(self) -> tuple[int, dict[str, str], bytes]:
        pol = self.backend.engine.policy
        return _json_response(
            200,
            {
                "object": "list",
                "data": [
                    {
                        "id": self.model_name,
                        "object": "model",
                        "created": self._created_ts,
                        "owned_by": "crossfade",
                        "model_family": str(pol.model_family),
                        "num_gpus": int(pol.num_gpus),
                    }
                ],
            },
        )

    async def _handle_chat_completions(self, body: bytes) -> tuple[int, dict[str, str], bytes]:
        try:
            req = json.loads(body.decode("utf-8")) if body else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return _error_response(400, f"Invalid JSON request body: {exc}")
        if not isinstance(req, Mapping):
            return _error_response(400, "JSON request body must be an object")

        upload_dir = self.backend.engine.tmp_root / "http_uploads"
        ephemeral_files: list[Path] = []
        try:
            prompt_text, image_paths, pil_images, ephemeral_files = await asyncio.to_thread(
                _parse_chat_messages,
                req.get("messages"),
                upload_dir=upload_dir,
                allow_local_file_urls=self.allow_local_file_urls,
                allowed_local_dirs=self.allowed_local_dirs,
            )
        except ValueError as exc:
            return _error_response(400, str(exc))

        try:
            height = _parse_optional_int(req.get("height"), "height", min_val=1)
            width = _parse_optional_int(req.get("width"), "width", min_val=1)
            steps = _parse_optional_int(req.get("num_inference_steps", req.get("dit_steps")), "num_inference_steps", min_val=1)
            max_tokens = _parse_optional_int(req.get("max_tokens"), "max_tokens", min_val=1)
            seed = _parse_optional_int(req.get("seed"), "seed")

            prompt_payload: dict[str, Any] = {
                "prompt": prompt_text,
                "use_prev_image": bool(req.get("use_prev_image", False)),
            }
            if req.get("modalities") is not None:
                prompt_payload["modalities"] = req["modalities"]
            if req.get("modality_plan") is not None:
                prompt_payload["modality_plan"] = req["modality_plan"]
            if image_paths:
                prompt_payload["image_paths"] = image_paths
            if pil_images:
                prompt_payload["multi_modal_data"] = {"images": pil_images}

            extra_args = _sanitize_http_extra_args(req.get("extra_args"))
            sp = merge_sampling_params_list(
                SimpleNamespace(
                    height=height,
                    width=width,
                    num_inference_steps=steps,
                    max_tokens=max_tokens,
                    seed=seed,
                    extra_args=extra_args or None,
                )
            )
            session_id = str(req["session_id"]) if req.get("session_id") is not None else None
            close_session = bool(req["close_session"]) if req.get("close_session") is not None else None

            out = await self.backend.generate(
                prompt_payload,
                sp,
                session_id=session_id,
                close_session=close_session,
            )
        except RuntimeError as exc:
            return _error_response(503, str(exc), err_type="service_unavailable")
        except (TypeError, ValueError) as exc:
            return _error_response(400, str(exc))
        finally:
            for ep in ephemeral_files:
                ep.unlink(missing_ok=True)

        status_code = _status_code_for_generation(out.status)
        if status_code != 200:
            return _error_response(
                status_code,
                out.turn.error or f"generation failed with status={out.status}",
                err_type=f"generation_{out.status}",
            )

        encoded_images = await asyncio.to_thread(_encode_output_images_b64, out)
        req_model = str(req.get("model") or self.model_name)
        prompt_tokens = len(prompt_text.split()) if prompt_text.strip() else 0
        completion_tokens = int(out.turn.tokens)
        resp_payload: dict[str, Any] = {
            "id": f"chatcmpl-{out.request_id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req_model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": out.text,
                        "images": encoded_images,
                        "image_paths": list(out.image_paths),
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "image_paths": list(out.image_paths),
            "crossfade": {
                "request_id": out.request_id,
                "session_id": out.session_id,
                "turn_idx": int(out.turn.turn_idx),
                "modality_plan": out.turn.modality_plan,
                "status": out.status,
                "final_output_type": out.final_output_type,
                "ar_ttft_ms": out.turn.ar_ttft_ms,
                "dit_ms": out.turn.dit_ms,
                "kv_bytes": int(out.turn.kv_bytes),
                "resident_alpha_mean": float(out.turn.resident_alpha_mean),
                "has_image": bool(out.turn.has_image),
                "image_res": int(out.turn.image_res),
            },
        }
        if not self.dedup_response_images:
            resp_payload["images"] = encoded_images
        return _json_response(200, resp_payload)

    async def _handle_image_generations(self, body: bytes) -> tuple[int, dict[str, str], bytes]:
        try:
            req = json.loads(body.decode("utf-8")) if body else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return _error_response(400, f"Invalid JSON request body: {exc}")
        if not isinstance(req, Mapping):
            return _error_response(400, "JSON request body must be an object")

        prompt = str(req.get("prompt", "")).strip()
        if not prompt:
            return _error_response(400, "'prompt' must be a non-empty string")

        raw_size = req.get("size")
        width: int | None = None
        height: int | None = None
        if raw_size is not None:
            size_str = str(raw_size)
            m_size = _SIZE_RE.match(size_str)
            if m_size is None:
                return _error_response(400, f"Invalid 'size'={size_str!r}; expected '<width>x<height>' (e.g. '512x512')")
            width, height = int(m_size.group(1)), int(m_size.group(2))
            if width <= 0 or height <= 0:
                return _error_response(400, f"Invalid non-positive image size {size_str!r}")

        response_format = str(req.get("response_format", "b64_json")).strip().lower()
        if response_format not in ("b64_json", "url"):
            return _error_response(400, f"Unsupported response_format={response_format!r}; expected 'b64_json' or 'url'")

        try:
            steps = _parse_optional_int(req.get("num_inference_steps", req.get("dit_steps")), "num_inference_steps", min_val=1)
            max_tokens = _parse_optional_int(req.get("max_tokens"), "max_tokens", min_val=1)
            seed = _parse_optional_int(req.get("seed"), "seed")
        except (TypeError, ValueError) as exc:
            return _error_response(400, str(exc))

        session_id = str(req["session_id"]) if req.get("session_id") is not None else None
        close_session = bool(req["close_session"]) if req.get("close_session") is not None else None
        use_prev_image = bool(req.get("use_prev_image", False))

        extra_args = _sanitize_http_extra_args(req.get("extra_args"))
        if response_format == "url" and self.backend.staging_dir is None:
            gen_dir = self.backend.engine.tmp_root / "http_generated"
            gen_dir.mkdir(parents=True, exist_ok=True)
            extra_args["save_image_path"] = str(gen_dir / f"img_{uuid.uuid4().hex[:12]}.png")

        eff_extra = {**self.backend.default_extra_args, **extra_args}
        want_think = bool(eff_extra.get("think") or eff_extra.get("cot") or eff_extra.get("enable_think"))
        img_prompt_payload: dict[str, Any] = {
            "prompt": prompt,
            "modalities": ["text", "image"] if want_think else ["image"],
            "use_prev_image": use_prev_image,
        }
        if req.get("modality_plan") is not None:
            img_prompt_payload["modality_plan"] = req["modality_plan"]

        try:
            sp = merge_sampling_params_list(
                SimpleNamespace(
                    height=height,
                    width=width,
                    num_inference_steps=steps,
                    max_tokens=max_tokens,
                    seed=seed,
                    extra_args=extra_args or None,
                )
            )
            out = await self.backend.generate(
                img_prompt_payload,
                sp,
                session_id=session_id,
                close_session=close_session,
            )
        except RuntimeError as exc:
            return _error_response(503, str(exc), err_type="service_unavailable")
        except (TypeError, ValueError) as exc:
            return _error_response(400, str(exc))

        status_code = _status_code_for_generation(out.status)
        if status_code != 200:
            return _error_response(
                status_code,
                out.turn.error or f"image generation failed with status={out.status}",
                err_type=f"generation_{out.status}",
            )

        data_items: list[dict[str, Any]] = []
        if response_format == "url":
            if out.image_paths:
                data_items = [{"url": p} for p in out.image_paths]
            else:
                b64s = await asyncio.to_thread(_encode_output_images_b64, out)
                data_items = [{"url": f"data:image/png;base64,{b}" if b else ""} for b in (b64s or [""])]
        else:
            b64s = await asyncio.to_thread(_encode_output_images_b64, out)
            data_items = [{"b64_json": b} for b in (b64s or [""])]

        return _json_response(
            200,
            {
                "created": int(time.time()),
                "data": data_items,
                "crossfade": {
                    "request_id": out.request_id,
                    "session_id": out.session_id,
                    "turn_idx": int(out.turn.turn_idx),
                    "modality_plan": out.turn.modality_plan,
                    "status": out.status,
                    "dit_ms": out.turn.dit_ms,
                },
            },
        )

    async def _handle_delete_session(self, session_id: str) -> tuple[int, dict[str, str], bytes]:
        await self.backend.close_session(session_id)
        return _json_response(200, {"session_id": session_id, "closed": True})

    async def __call__(
        self,
        scope: Mapping[str, Any],
        receive: Any,
        send: Any,
    ) -> None:
        """Full ASGI 3.0 callable supporting `lifespan` and `http` scopes."""
        scope_type = str(scope.get("type", ""))
        if scope_type == "lifespan":
            while True:
                msg = await receive()
                mtype = str(msg.get("type", ""))
                if mtype == "lifespan.startup":
                    try:
                        if not self.backend.engine.started:
                            await asyncio.to_thread(self.backend.start)
                        await send({"type": "lifespan.startup.complete"})
                    except BaseException as exc:
                        await send({"type": "lifespan.startup.failed", "message": str(exc)})
                        return
                elif mtype == "lifespan.shutdown":
                    try:
                        if self.backend.engine.started:
                            await self.backend.__aexit__(None, None, None)
                        await send({"type": "lifespan.shutdown.complete"})
                    except BaseException as exc:
                        await send({"type": "lifespan.shutdown.failed", "message": str(exc)})
                    return
            return

        if scope_type != "http":
            raise NotImplementedError(f"Unsupported ASGI scope type: {scope_type!r}")

        chunks: list[bytes] = []
        while True:
            event = await receive()
            etype = str(event.get("type", ""))
            if etype == "http.disconnect":
                return
            chunk = event.get("body", b"")
            if chunk:
                chunks.append(bytes(chunk))
            if not bool(event.get("more_body", False)):
                break

        raw_headers = scope.get("headers") or ()
        req_headers = {
            bytes(k).decode("latin-1").lower(): bytes(v).decode("latin-1")
            for k, v in raw_headers
        }
        method = str(scope.get("method", "GET"))
        path = str(scope.get("path", "/"))
        qs = scope.get("query_string") or b""
        if qs:
            qs_str = bytes(qs).decode("latin-1") if isinstance(qs, (bytes, bytearray)) else str(qs)
            path = f"{path}?{qs_str}"

        status, resp_headers, resp_body = await self.handle_http(
            method,
            path,
            body=b"".join(chunks),
            headers=req_headers,
        )
        out_headers = [
            (k.lower().encode("latin-1"), str(v).encode("latin-1"))
            for k, v in resp_headers.items()
        ]
        if "content-length" not in {k.lower() for k in resp_headers}:
            out_headers.append((b"content-length", str(len(resp_body)).encode("ascii")))

        await send({"type": "http.response.start", "status": int(status), "headers": out_headers})
        await send({"type": "http.response.body", "body": resp_body, "more_body": False})


def _reason_phrase(status: int) -> str:
    try:
        return HTTPStatus(int(status)).phrase
    except ValueError:
        return "OK"


class StdlibAsyncHttpServer:
    """Zero-dependency HTTP/1.1 asyncio TCP server (`asyncio.start_server`) driving `CrossfadeServingApp`."""

    def __init__(
        self,
        app: CrossfadeServingApp,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        max_body_bytes: int = _DEFAULT_MAX_BODY_BYTES,
        read_timeout_s: float = _DEFAULT_READ_TIMEOUT_S,
    ) -> None:
        self.app = app
        self.host = str(host)
        self.port = int(port)
        self.max_body_bytes = max(1, int(max_body_bytes))
        self.read_timeout_s = max(0.05, float(read_timeout_s))
        self.bound_host: str = self.host
        self.bound_port: int = self.port
        self._server: asyncio.AbstractServer | None = None

    async def start(self) -> tuple[str, int]:
        if self._server is not None:
            return self.bound_host, self.bound_port
        self._server = await asyncio.start_server(self._handle_client, self.host, self.port)
        sockets = self._server.sockets or ()
        if sockets:
            sock_addr = sockets[0].getsockname()
            self.bound_host = str(sock_addr[0])
            self.bound_port = int(sock_addr[1])
        return self.bound_host, self.bound_port

    async def close(self) -> None:
        srv, self._server = self._server, None
        if srv is not None:
            srv.close()
            await srv.wait_closed()

    stop = close

    async def serve_forever(self) -> None:
        await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def __aenter__(self) -> "StdlibAsyncHttpServer":
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    @staticmethod
    async def _read_chunked_body(
        reader: asyncio.StreamReader,
        *,
        max_body_bytes: int = _DEFAULT_MAX_BODY_BYTES,
        read_timeout_s: float = _DEFAULT_READ_TIMEOUT_S,
    ) -> bytes:
        buf = bytearray()
        deadline = time.monotonic() + max(0.05, float(read_timeout_s))

        def _rem() -> float:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise asyncio.TimeoutError("Timed out reading chunked HTTP request body")
            return rem

        while True:
            size_line = await asyncio.wait_for(reader.readline(), timeout=_rem())
            if not size_line:
                raise _HttpBadRequestError("Unexpected EOF while reading chunk size")
            size_hex = size_line.split(b";", 1)[0].strip()
            if not size_hex:
                continue
            try:
                chunk_len = int(size_hex, 16)
            except ValueError as exc:
                raise _HttpBadRequestError(f"Malformed chunk size: {size_hex!r}") from exc
            if chunk_len < 0:
                raise _HttpBadRequestError(f"Negative chunk size: {chunk_len}")
            if chunk_len == 0:
                while True:
                    trailer = await asyncio.wait_for(reader.readline(), timeout=_rem())
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            if len(buf) + chunk_len > int(max_body_bytes):
                raise _HttpBodyTooLargeError(
                    f"Request body exceeds max_body_bytes={int(max_body_bytes)}"
                )
            try:
                chunk_data = await asyncio.wait_for(reader.readexactly(chunk_len), timeout=_rem())
            except asyncio.IncompleteReadError as exc:
                raise _HttpBadRequestError("Truncated HTTP chunked body") from exc
            buf.extend(chunk_data)
            term = await asyncio.wait_for(reader.readline(), timeout=_rem())
            if term not in (b"\r\n", b"\n"):
                raise _HttpBadRequestError("Malformed chunk terminator (expected CRLF or LF)")
        return bytes(buf)

    @staticmethod
    async def _write_http_response(
        writer: asyncio.StreamWriter,
        status: int,
        resp_headers: Mapping[str, str],
        resp_body: bytes,
    ) -> None:
        hdr_lines = [f"HTTP/1.1 {int(status)} {_reason_phrase(status)}"]
        out_hdrs = {k.lower(): str(v) for k, v in resp_headers.items()}
        out_hdrs["content-length"] = str(len(resp_body))
        out_hdrs["connection"] = "close"
        for k, v in out_hdrs.items():
            hdr_lines.append(f"{k}: {v}")
        head_bytes = ("\r\n".join(hdr_lines) + "\r\n\r\n").encode("latin-1")
        writer.write(head_bytes)
        if resp_body:
            writer.write(resp_body)
        await writer.drain()

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            deadline = time.monotonic() + self.read_timeout_s

            def _rem() -> float:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise asyncio.TimeoutError("HTTP request read timeout")
                return rem

            try:
                raw_req_line = await asyncio.wait_for(reader.readline(), timeout=_rem())
                if not raw_req_line:
                    return
                parts = raw_req_line.decode("latin-1").strip().split(" ")
                if len(parts) < 2:
                    raise _HttpBadRequestError("Malformed HTTP request line")
                method, target = parts[0], parts[1]
                req_headers: dict[str, str] = {}
                header_count = 0
                while True:
                    hdr_line = await asyncio.wait_for(reader.readline(), timeout=_rem())
                    if not hdr_line or hdr_line in (b"\r\n", b"\n"):
                        break
                    header_count += 1
                    if header_count > 256:
                        raise _HttpBadRequestError("Too many HTTP headers")
                    decoded = hdr_line.decode("latin-1").rstrip("\r\n")
                    if ":" not in decoded:
                        raise _HttpBadRequestError("Malformed HTTP header line")
                    k, v = decoded.split(":", 1)
                    req_headers[k.strip().lower()] = v.strip()

                if req_headers.get("expect", "").lower() == "100-continue":
                    raw_cl = req_headers.get("content-length")
                    if raw_cl is not None:
                        try:
                            cl_check = int(raw_cl)
                        except ValueError as exc:
                            raise _HttpBadRequestError(f"Invalid Content-Length: {raw_cl!r}") from exc
                        if cl_check > self.max_body_bytes:
                            raise _HttpBodyTooLargeError(
                                f"Request body exceeds max_body_bytes={self.max_body_bytes}"
                            )
                    writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
                    await writer.drain()

                if "chunked" in req_headers.get("transfer-encoding", "").lower():
                    body = await self._read_chunked_body(
                        reader,
                        max_body_bytes=self.max_body_bytes,
                        read_timeout_s=_rem(),
                    )
                else:
                    raw_cl = req_headers.get("content-length", "0") or "0"
                    try:
                        content_length = int(raw_cl)
                    except ValueError as exc:
                        raise _HttpBadRequestError(f"Invalid Content-Length: {raw_cl!r}") from exc
                    if content_length < 0:
                        raise _HttpBadRequestError(f"Negative Content-Length: {content_length}")
                    if content_length > self.max_body_bytes:
                        raise _HttpBodyTooLargeError(
                            f"Request body ({content_length} bytes) exceeds max_body_bytes={self.max_body_bytes}"
                        )
                    if content_length > 0:
                        try:
                            body = await asyncio.wait_for(reader.readexactly(content_length), timeout=_rem())
                        except asyncio.IncompleteReadError as exc:
                            raise _HttpBadRequestError("Truncated HTTP request body") from exc
                    else:
                        body = b""

                status, resp_headers, resp_body = await self.app.handle_http(
                    method,
                    target,
                    body=body,
                    headers=req_headers,
                )
            except _HttpBodyTooLargeError as exc:
                status, resp_headers, resp_body = _error_response(413, str(exc), err_type="payload_too_large")
            except _HttpBadRequestError as exc:
                status, resp_headers, resp_body = _error_response(400, str(exc), err_type="bad_request")
            except asyncio.TimeoutError:
                status, resp_headers, resp_body = _error_response(408, "HTTP request read timeout", err_type="request_timeout")
            except Exception as exc:
                status, resp_headers, resp_body = _error_response(
                    500,
                    f"Internal server error: {type(exc).__name__}: {exc}",
                    err_type="internal_server_error",
                )

            try:
                await self._write_http_response(writer, status, resp_headers, resp_body)
            except (ConnectionError, OSError):
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the `crossfade-serve` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="crossfade-serve",
        description="Serve unified multimodal CPTG models via Crossfade (OpenAI-compatible HTTP/ASGI 3.0).",
    )
    parser.add_argument("--model", type=str, default=None, help="Path or identifier of the model checkpoint.")
    parser.add_argument(
        "--model-family",
        choices=("auto", "bagel", "internvl_u", "synthetic"),
        default="auto",
        help="Explicit model family override (default: infer from --model).",
    )
    parser.add_argument(
        "--policy",
        type=str,
        default=None,
        help="Crossfade EnginePolicyConfig preset name (defaults to deploy config or 'morphserve').",
    )
    parser.add_argument("--num-gpus", type=int, default=None, help="Number of GPUs (defaults to deploy config or 1).")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="HTTP bind host.")
    parser.add_argument("--port", type=int, default=8000, help="HTTP bind port.")
    parser.add_argument("--deploy-config", type=Path, default=None, help="Optional vLLM-Omni deploy YAML path.")
    parser.add_argument(
        "--runtime-mode",
        choices=("legacy", "unified"),
        default=None,
        help="Worker adapter runtime mode: legacy or unified (defaults to MORPHSERVE_USE_UNIFIED_RUNTIME or legacy).",
    )
    parser.add_argument(
        "--server",
        choices=("auto", "uvicorn", "stdlib"),
        default="auto",
        help="ASGI/HTTP server engine (auto prefers uvicorn when installed, else stdlib asyncio).",
    )
    parser.add_argument("--staging-dir", type=Path, default=None, help="Optional directory for generated/staged images.")
    parser.add_argument("--tmp-root", type=Path, default=None, help="Optional scratch directory for serving engine.")
    return parser


def build_serving_app_from_args(
    args: argparse.Namespace,
    *,
    fleet: WorkerFleet | None = None,
) -> CrossfadeServingApp:
    """Construct a `CrossfadeServingApp` from parsed CLI arguments."""
    deploy_cfg = parse_omni_deploy_config(args.deploy_config) if args.deploy_config is not None else {}
    model_str = str(args.model or deploy_cfg.get("model") or ".")
    eff_num_gpus = max(1, int(args.num_gpus if args.num_gpus is not None else deploy_cfg.get("num_gpus", 1)))
    eff_policy = str(getattr(args, "policy", None) or deploy_cfg.get("policy") or "morphserve")

    raw_rt_mode = getattr(args, "runtime_mode", None)
    use_unified: bool | None = None if raw_rt_mode is None else (str(raw_rt_mode).strip().lower() == "unified")

    policy_overrides: dict[str, Any] = {}
    if getattr(args, "model_family", "auto") != "auto":
        policy_overrides["model_family"] = str(args.model_family)

    od_cfg = SimpleNamespace(
        model=model_str,
        num_gpus=eff_num_gpus,
        model_class_name=deploy_cfg.get("model_class_name"),
    )
    backend = VllmOmniUnifiedBackend.from_omni_config(
        od_cfg,
        policy=eff_policy,
        fleet=fleet,
        tmp_root=getattr(args, "tmp_root", None),
        staging_dir=getattr(args, "staging_dir", None),
        use_unified_runtime=use_unified,
        default_sampling_params=deploy_cfg.get("default_sampling_params"),
        default_extra_args=deploy_cfg.get("extra_args"),
        **policy_overrides,
    )
    model_label = Path(model_str).name or model_str
    return CrossfadeServingApp(backend, model_name=model_label)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for `crossfade-serve` CLI."""
    args = build_arg_parser().parse_args(argv)
    app = build_serving_app_from_args(args)

    server_mode = str(args.server).strip().lower()
    if server_mode in ("auto", "uvicorn"):
        try:
            import uvicorn  # type: ignore
        except ImportError:
            if server_mode == "uvicorn":
                raise RuntimeError("uvicorn is not installed; install uvicorn or pass --server stdlib")
        else:
            uvicorn.run(app, host=str(args.host), port=int(args.port))
            return 0

    async def _run_stdlib() -> None:
        async with app.backend:
            server = StdlibAsyncHttpServer(app, host=str(args.host), port=int(args.port))
            await server.serve_forever()

    try:
        asyncio.run(_run_stdlib())
    except KeyboardInterrupt:
        pass
    return 0


__all__ = [
    "CrossfadeServingApp",
    "StdlibAsyncHttpServer",
    "build_arg_parser",
    "build_serving_app_from_args",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
