"""Seam 6A TDD suite: `CrossfadeAsyncOmni`, `CrossfadeOmni`, deploy YAML parser, `CrossfadeServingApp`, and `StdlibAsyncHttpServer`."""

from __future__ import annotations

import asyncio
import base64
import builtins
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
import urllib.error
import urllib.request

import pytest

from morphserve.engine import (
    CrossfadeAsyncOmni,
    CrossfadeOmni,
    EnginePolicyConfig,
    InProcessWorkerFleet,
    VllmOmniUnifiedBackend,
    merge_sampling_params_list,
    parse_omni_deploy_config,
)
from morphserve.models import SyntheticCPTGAdapter
from morphserve.serve import (
    CrossfadeServingApp,
    StdlibAsyncHttpServer,
    build_arg_parser,
    build_serving_app_from_args,
)


def _fast_policy(
    policy_name: str = "morphserve",
    *,
    num_gpus: int = 2,
    model_family: str = "bagel",
    **overrides: Any,
) -> EnginePolicyConfig:
    defaults: dict[str, Any] = {
        "model_family": model_family,
        "inter_turn_think_s_range": (0.0, 0.0),
        "use_shared_numa_mirror": False,
        "super_pool_mib": 256,
        "fine_kv_pool_mib": 64,
        "super_handle_mib": 16,
    }
    defaults.update(overrides)
    return EnginePolicyConfig.from_preset(policy_name, num_gpus=num_gpus, **defaults)


class _PngSyntheticAdapter(SyntheticCPTGAdapter):
    """Synthetic adapter writing real 16x16 RGB PNG images when `save_tmp_image_path` is set."""

    def generate_dit(
        self,
        ctx_id: str,
        cmd: dict[str, Any],
        poll_preempt_cmds: Any = None,
        emit_preempt_ack: Any = None,
    ) -> dict[str, Any]:
        out = super().generate_dit(
            ctx_id,
            cmd,
            poll_preempt_cmds=poll_preempt_cmds,
            emit_preempt_ack=emit_preempt_ack,
        )
        save_path = cmd.get("save_tmp_image_path")
        if save_path:
            from PIL import Image

            p = Path(str(save_path))
            p.parent.mkdir(parents=True, exist_ok=True)
            img = Image.new("RGB", (16, 16), (33, 66, 99))
            img.save(p, format="PNG")
        return out


class _RecordingFleetWrapper:
    """Proxy over `InProcessWorkerFleet` recording every RPC sent to workers."""

    def __init__(self, inner: InProcessWorkerFleet) -> None:
        self.inner = inner
        self.sent: list[tuple[int, dict[str, Any]]] = []

    def start(self, on_ack: Any, on_worker_fault: Any = None) -> dict[str, Any]:
        return self.inner.start(on_ack=on_ack, on_worker_fault=on_worker_fault)

    def send(self, rank: int, payload: dict[str, Any]) -> None:
        self.sent.append((int(rank), dict(payload)))
        self.inner.send(rank, payload)

    def shutdown(self) -> None:
        self.inner.shutdown()


def _make_fleet(
    policy: EnginePolicyConfig,
    *,
    png: bool = True,
    record: bool = False,
) -> Any:
    cls = _PngSyntheticAdapter if png else SyntheticCPTGAdapter
    inner = InProcessWorkerFleet(policy, adapter_factory=lambda rank, pol: cls(rank, pol))
    return _RecordingFleetWrapper(inner) if record else inner


def _make_png_data_uri(width: int = 24, height: int = 24, rgb: tuple[int, int, int] = (200, 120, 40)) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), rgb).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


# ---------------------------------------------------------------------------
# 1. `merge_sampling_params_list` & `parse_omni_deploy_config`
# ---------------------------------------------------------------------------


def test_merge_sampling_params_list_handles_none_single_and_multistage() -> None:
    assert merge_sampling_params_list(None) is None
    assert merge_sampling_params_list([]) is None
    assert merge_sampling_params_list([None, None]) is None

    single = merge_sampling_params_list(SimpleNamespace(max_tokens=32, seed=7))
    assert single is not None
    assert single.max_tokens == 32
    assert single.seed == 7
    assert single.height is None
    assert single.width is None
    assert single.num_inference_steps is None

    ar_sp = SimpleNamespace(max_tokens=48, seed=11, extra_args={"think": True, "tag": "ar"})
    dit_sp = SimpleNamespace(height=1024, width=768, num_inference_steps=20, extra_args={"cfg_scale": 4.0})
    merged = merge_sampling_params_list([ar_sp, dit_sp])
    assert merged is not None
    assert merged.max_tokens == 48
    assert merged.height == 1024
    assert merged.width == 768
    assert merged.num_inference_steps == 20
    assert merged.seed == 11
    assert merged.extra_args is not None
    assert merged.extra_args["think"] is True
    assert merged.extra_args["tag"] == "ar"
    assert merged.extra_args["cfg_scale"] == pytest.approx(4.0)

    # Later non-None scalar overrides earlier scalar
    override_sp = SimpleNamespace(seed=99, extra_args={"tag": "dit"})
    merged2 = merge_sampling_params_list([ar_sp, override_sp])
    assert merged2 is not None
    assert merged2.seed == 99
    assert merged2.extra_args is not None
    assert merged2.extra_args["tag"] == "dit"


def test_parse_omni_deploy_config_supports_bagel_single_stage_and_think_with_stdlib_parser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from morphserve.engine import vllm_omni_backend as backend_mod

    # 1. Standard two-stage bagel.yaml
    bagel_yaml = tmp_path / "bagel.yaml"
    bagel_yaml.write_text(
        """
# Two-stage BAGEL deploy config
stages:
  - stage_id: 0
    stage_type: llm
    devices: "0,1"
    default_sampling_params:
      max_tokens: 64
  - stage_id: 1
    stage_type: diffusion
    devices: "2,3"
    default_sampling_params:
      height: 1024
      width: 1024
      num_inference_steps: 20
""".strip()
        + "\n",
        encoding="utf-8",
    )

    # 2. Single-stage bagel_single_stage.yaml
    single_yaml = tmp_path / "bagel_single_stage.yaml"
    single_yaml.write_text(
        """
pipeline: bagel_single_stage
stages:
  - stage_id: 0
    devices: "0,1"
    default_sampling_params:
      height: 512
      width: 512
      num_inference_steps: 16
""".strip()
        + "\n",
        encoding="utf-8",
    )

    # 3. Upstream-style bagel_think.yaml with `stage_args[*].runtime.devices`
    think_yaml = tmp_path / "bagel_think.yaml"
    think_yaml.write_text(
        """
stage_args:
  - stage_id: 0
    runtime:
      devices: "0"
    default_sampling_params:
      max_tokens: 128
  - stage_id: 1
    runtime:
      devices: "1"
    default_sampling_params:
      height: 512
      width: 512
      num_inference_steps: 20
""".strip()
        + "\n",
        encoding="utf-8",
    )

    # Force pure-stdlib YAML fallback even if PyYAML is installed in the test image.
    real_import = builtins.__import__

    def _block_yaml(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "yaml" or name.startswith("yaml."):
            raise ImportError("yaml intentionally blocked in stdlib parser test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_yaml)
    monkeypatch.delitem(sys.modules, "yaml", raising=False)

    cfg_bagel = parse_omni_deploy_config(bagel_yaml)
    assert cfg_bagel["pipeline"] == "bagel"
    assert cfg_bagel["num_gpus"] == 4
    assert cfg_bagel["default_sampling_params"]["max_tokens"] == 64
    assert cfg_bagel["default_sampling_params"]["height"] == 1024
    assert cfg_bagel["default_sampling_params"]["num_inference_steps"] == 20
    assert not cfg_bagel["extra_args"].get("think", False)

    cfg_single = parse_omni_deploy_config(single_yaml)
    assert cfg_single["pipeline"] == "bagel_single_stage"
    assert cfg_single["num_gpus"] == 2
    assert cfg_single["default_sampling_params"]["height"] == 512

    cfg_think = parse_omni_deploy_config(think_yaml)
    assert cfg_think["pipeline"] == "bagel_think"
    assert cfg_think["num_gpus"] == 2
    assert cfg_think["extra_args"]["think"] is True
    assert cfg_think["default_sampling_params"]["max_tokens"] == 128

    with pytest.raises(FileNotFoundError):
        parse_omni_deploy_config(tmp_path / "does_not_exist.yaml")

    assert hasattr(backend_mod, "parse_omni_deploy_config")


# ---------------------------------------------------------------------------
# 2. `UnifiedGenerationOutput` compat properties, `CrossfadeAsyncOmni`, `CrossfadeOmni`
# ---------------------------------------------------------------------------


def test_crossfade_async_omni_stream_generate_deploy_config_and_output_compat(tmp_path: Path) -> None:
    think_yaml = tmp_path / "bagel_think.yaml"
    think_yaml.write_text(
        """
pipeline: bagel_think
stages:
  - stage_id: 0
    devices: "0,1"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    pol = _fast_policy(num_gpus=2)
    fleet = _make_fleet(pol, png=True)
    omni = CrossfadeAsyncOmni(
        model=str(tmp_path / "BAGEL-7B-MoT"),
        deploy_config=think_yaml,
        policy=pol,
        fleet=fleet,
        tmp_root=tmp_path / "async_tmp",
        staging_dir=tmp_path / "async_stage",
    )

    async def _run() -> None:
        async with omni:
            # 1. Text-only AR turn -> compat properties (.finished, .final_output_type, .outputs)
            ar_outs = [
                out
                async for out in omni.generate(
                    "Describe a lighthouse",
                    request_id="req_ar_0",
                    sampling_params_list=[SimpleNamespace(max_tokens=4)],
                    session_id="async_s1",
                )
            ]
            assert len(ar_outs) == 1
            out0 = ar_outs[0]
            assert out0.status == "ok"
            assert out0.request_id == "req_ar_0"
            assert out0.session_id == "async_s1"
            assert out0.finished is True
            assert out0.final_output_type == "text"
            assert len(out0.outputs) == 1
            assert out0.outputs[0].text == out0.text
            assert not hasattr(out0, "__dict__")

            # 2. Diffusion params + bagel_think deploy_config -> automatically infers `cot_then_dit`!
            dit_only_sp = SimpleNamespace(height=512, width=512, num_inference_steps=2, seed=42)
            think_outs = [
                out
                async for out in omni.generate(
                    "Paint a stormy lighthouse",
                    request_id="req_think_1",
                    sampling_params_list=[dit_only_sp],
                    session_id="async_s1",
                )
            ]
            assert len(think_outs) == 1
            out1 = think_outs[0]
            assert out1.status == "ok"
            assert out1.turn.modality_plan == "cot_then_dit"
            assert out1.finished is True
            assert out1.final_output_type == "image"
            assert len(out1.images) == 1
            assert len(out1.image_paths) == 1 and Path(out1.image_paths[0]).is_file()
            assert len(out1.outputs) == 1 and out1.outputs[0].text.startswith("syn_ar(")

            # 3. Two-element `[ar_sp, dit_sp]` sampling_params_list
            out2_list = [
                out
                async for out in omni.generate(
                    "Refine sunset glow",
                    sampling_params_list=[
                        SimpleNamespace(max_tokens=4),
                        SimpleNamespace(height=512, width=512, num_inference_steps=2, seed=88),
                    ],
                    session_id="async_s1",
                    close_session=False,
                )
            ]
            assert len(out2_list) == 1
            assert out2_list[0].turn.modality_plan == "cot_then_dit"
            assert (await omni.health(include_workers=False)).active_sessions == 1

            # 4. Close session via abort/close_session
            await omni.close_session("async_s1")
            assert (await omni.health(include_workers=False)).active_sessions == 0

    asyncio.run(_run())


def test_crossfade_omni_sync_batch_and_multiturn_session(tmp_path: Path) -> None:
    pol = _fast_policy(num_gpus=2)
    fleet = _make_fleet(pol, png=True)
    omni = CrossfadeOmni(
        model=str(tmp_path / "BAGEL-7B-MoT"),
        policy=pol,
        fleet=fleet,
        tmp_root=tmp_path / "sync_tmp",
        staging_dir=tmp_path / "sync_stage",
    )

    with omni:
        # 1. Batch list of prompts (ephemeral)
        outs = omni.generate(
            ["prompt alpha", "prompt beta"],
            sampling_params_list=[SimpleNamespace(max_tokens=4)],
        )
        assert len(outs) == 2
        assert all(o.status == "ok" and o.finished is True and o.final_output_type == "text" for o in outs)
        assert "prompt alpha" in outs[0].text
        assert "prompt beta" in outs[1].text

        # 2. Single prompt string
        single_out = omni.generate(
            {"prompt": "draw canyon", "modalities": ["image"]},
            sampling_params_list=[SimpleNamespace(height=512, width=512, num_inference_steps=2, seed=5)],
        )
        assert len(single_out) == 1
        assert single_out[0].turn.modality_plan == "dit_t2i"
        assert single_out[0].final_output_type == "image"
        assert single_out[0].outputs == ()

        # 3. Persistent multi-turn session with final close_session=True
        mt_outs = omni.generate(
            [
                "plan poster",
                {"prompt": "render poster", "modalities": ["image"]},
            ],
            sampling_params_list=[
                SimpleNamespace(max_tokens=4),
                SimpleNamespace(height=512, width=512, num_inference_steps=2),
            ],
            session_id="sync_mt",
            close_session=True,
        )
        assert len(mt_outs) == 2
        assert [o.turn.turn_idx for o in mt_outs] == [0, 1]
        assert asyncio.run(omni.health(include_workers=False)).active_sessions == 0


# ---------------------------------------------------------------------------
# 3. `CrossfadeServingApp` (HTTP routes + zero-RPC health/metrics + ASGI 3.0)
# ---------------------------------------------------------------------------


def test_serving_app_routes_zero_rpc_health_metrics_openai_chat_images_and_sessions(tmp_path: Path) -> None:
    pol = _fast_policy(num_gpus=2)
    fleet = _make_fleet(pol, png=True, record=True)
    od_cfg = SimpleNamespace(model=str(tmp_path / "BAGEL-7B-MoT"), num_gpus=2, model_class_name="BagelPipeline")
    backend = VllmOmniUnifiedBackend.from_omni_config(
        od_cfg,
        policy=pol,
        fleet=fleet,
        tmp_root=tmp_path / "srv_tmp",
        staging_dir=tmp_path / "srv_stage",
    )
    app = CrossfadeServingApp(backend, model_name="bagel-7b-mot")

    async def _run() -> None:
        # 1. Unstarted -> GET /health returns 503 with 0 worker RPCs
        status0, _, body0 = await app.handle_http("GET", "/health")
        assert status0 == 503
        payload0 = json.loads(body0)
        assert payload0["started"] is False
        assert fleet.sent == []

        async with backend:
            # 2. Started -> GET /health returns 200 with 0 worker RPCs
            fleet.sent.clear()
            st_h, hdr_h, body_h = await app.handle_http("GET", "/health")
            assert st_h == 200
            assert "application/json" in hdr_h["content-type"]
            data_h = json.loads(body_h)
            assert data_h["status"] == "ok"
            assert data_h["started"] is True
            assert data_h["num_gpus"] == 2
            assert data_h["active_sessions"] == 0
            assert fleet.sent == [], f"GET /health must issue 0 worker RPCs, saw {fleet.sent}"

            # 3. GET /metrics -> Prometheus gauges with 0 worker RPCs
            st_m, hdr_m, body_m = await app.handle_http("GET", "/metrics")
            assert st_m == 200
            assert "text/plain" in hdr_m["content-type"]
            assert "0.0.4" in hdr_m["content-type"]
            metrics_txt = body_m.decode("utf-8")
            for metric_name in (
                "crossfade_active_sessions",
                "crossfade_mean_expert_alpha",
                "crossfade_num_gpus",
                "crossfade_faulted_ranks",
                "crossfade_work_steals_total",
                "crossfade_queue_reorders_total",
            ):
                assert metric_name in metrics_txt, f"Missing Prometheus metric {metric_name}"
            assert fleet.sent == [], f"GET /metrics must issue 0 worker RPCs, saw {fleet.sent}"

            # 4. GET /v1/models
            st_mod, _, body_mod = await app.handle_http("GET", "/v1/models")
            assert st_mod == 200
            models_data = json.loads(body_mod)
            assert models_data["object"] == "list"
            assert models_data["data"][0]["id"] == "bagel-7b-mot"

            # 5. POST /v1/chat/completions (text-only persistent session)
            chat_req = {
                "model": "bagel-7b-mot",
                "messages": [{"role": "user", "content": "Explain crossfade serving"}],
                "max_tokens": 4,
                "session_id": "http_sess_1",
                "close_session": False,
            }
            st_c1, _, body_c1 = await app.handle_http(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(chat_req).encode("utf-8"),
            )
            assert st_c1 == 200
            c1 = json.loads(body_c1)
            assert c1["object"] == "chat.completion"
            assert c1["model"] == "bagel-7b-mot"
            assert c1["choices"][0]["message"]["role"] == "assistant"
            assert c1["choices"][0]["message"]["content"].startswith("syn_ar(")
            assert c1["crossfade"]["session_id"] == "http_sess_1"
            assert c1["crossfade"]["turn_idx"] == 0

            # 6. POST /v1/chat/completions (multimodal data-URI image + modalities=["text", "image"])
            mm_req = {
                "model": "bagel-7b-mot",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Critique and redraw"},
                            {"type": "image_url", "image_url": {"url": _make_png_data_uri(24, 24)}},
                        ],
                    }
                ],
                "modalities": ["text", "image"],
                "max_tokens": 4,
                "height": 512,
                "width": 512,
                "num_inference_steps": 2,
                "seed": 19,
                "session_id": "http_sess_1",
                "close_session": False,
            }
            st_c2, _, body_c2 = await app.handle_http(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(mm_req).encode("utf-8"),
            )
            assert st_c2 == 200
            c2 = json.loads(body_c2)
            assert c2["crossfade"]["turn_idx"] == 1
            assert c2["crossfade"]["modality_plan"] == "cot_then_dit"
            assert c2["crossfade"]["has_image"] is True
            assert c2["crossfade"]["image_res"] == 24
            assert len(c2["images"]) == 1
            raw_png = base64.b64decode(c2["images"][0])
            assert raw_png[:8] == b"\x89PNG\r\n\x1a\n"

            # Verify active_sessions == 1 in /metrics
            _, _, body_m2 = await app.handle_http("GET", "/metrics")
            assert "crossfade_active_sessions 1" in body_m2.decode("utf-8")

            # 7. DELETE /v1/sessions/{session_id}
            st_del, _, body_del = await app.handle_http("DELETE", "/v1/sessions/http_sess_1")
            assert st_del == 200
            del_data = json.loads(body_del)
            assert del_data == {"session_id": "http_sess_1", "closed": True}
            assert (await backend.health(include_workers=False)).active_sessions == 0

            # 8. POST /v1/images/generations (b64_json and url formats)
            img_req_b64 = {
                "prompt": "alpine snow cabin",
                "size": "512x512",
                "num_inference_steps": 2,
                "seed": 77,
                "response_format": "b64_json",
            }
            st_i1, _, body_i1 = await app.handle_http(
                "POST",
                "/v1/images/generations",
                body=json.dumps(img_req_b64).encode("utf-8"),
            )
            assert st_i1 == 200
            i1 = json.loads(body_i1)
            assert isinstance(i1["created"], int)
            assert len(i1["data"]) == 1
            decoded_img = base64.b64decode(i1["data"][0]["b64_json"])
            assert decoded_img[:8] == b"\x89PNG\r\n\x1a\n"

            img_req_url = {
                "prompt": "alpine snow cabin url",
                "size": "512x512",
                "num_inference_steps": 2,
                "response_format": "url",
            }
            st_i2, _, body_i2 = await app.handle_http(
                "POST",
                "/v1/images/generations",
                body=json.dumps(img_req_url).encode("utf-8"),
            )
            assert st_i2 == 200
            i2 = json.loads(body_i2)
            assert Path(i2["data"][0]["url"]).is_file()

            # 9. Validation errors & 404 / 405
            st_bad_json, _, _ = await app.handle_http("POST", "/v1/chat/completions", body=b"{not-json")
            assert st_bad_json == 400
            st_bad_size, _, _ = await app.handle_http(
                "POST",
                "/v1/images/generations",
                body=json.dumps({"prompt": "hi", "size": "invalid"}).encode("utf-8"),
            )
            assert st_bad_size == 400
            st_404, _, _ = await app.handle_http("GET", "/v1/does-not-exist")
            assert st_404 == 404
            st_405, _, _ = await app.handle_http("POST", "/health")
            assert st_405 == 405

            # 10. Faulted rank flips GET /health to 503
            with backend.engine._cluster._fut_lock:
                backend.engine._cluster._faulted_ranks[1] = "synthetic rank fault"
            st_fault, _, body_fault = await app.handle_http("GET", "/health")
            assert st_fault == 503
            assert json.loads(body_fault)["faulted_ranks"] == {"1": "synthetic rank fault"}

    asyncio.run(_run())


def test_serving_app_asgi_3_lifespan_and_http_interface(tmp_path: Path) -> None:
    pol = _fast_policy(num_gpus=1)
    fleet = _make_fleet(pol, png=True)
    od_cfg = SimpleNamespace(model=str(tmp_path / "BAGEL-7B-MoT"), num_gpus=1, model_class_name="BagelPipeline")
    backend = VllmOmniUnifiedBackend.from_omni_config(
        od_cfg,
        policy=pol,
        fleet=fleet,
        tmp_root=tmp_path / "asgi_tmp",
    )
    app = CrossfadeServingApp(backend, model_name="bagel-asgi")

    async def _run() -> None:
        # 1. Lifespan startup & shutdown
        life_in = iter(
            [
                {"type": "lifespan.startup"},
                {"type": "lifespan.shutdown"},
            ]
        )
        life_sent: list[dict[str, Any]] = []

        async def _life_recv() -> dict[str, Any]:
            return next(life_in)

        async def _life_send(msg: dict[str, Any]) -> None:
            life_sent.append(msg)
            if msg["type"] == "lifespan.startup.complete":
                # Execute an ASGI HTTP POST request while started
                body_bytes = json.dumps(
                    {
                        "messages": [{"role": "user", "content": "hello over asgi"}],
                        "max_tokens": 4,
                    }
                ).encode("utf-8")
                chunks = iter(
                    [
                        {"type": "http.request", "body": body_bytes[:15], "more_body": True},
                        {"type": "http.request", "body": body_bytes[15:], "more_body": False},
                    ]
                )
                http_sent: list[dict[str, Any]] = []

                async def _http_recv() -> dict[str, Any]:
                    return next(chunks)

                async def _http_send(m: dict[str, Any]) -> None:
                    http_sent.append(m)

                scope = {
                    "type": "http",
                    "asgi": {"version": "3.0"},
                    "method": "POST",
                    "path": "/v1/chat/completions",
                    "headers": [(b"content-type", b"application/json")],
                }
                await app(scope, _http_recv, _http_send)
                assert http_sent[0]["type"] == "http.response.start"
                assert http_sent[0]["status"] == 200
                resp = json.loads(http_sent[1]["body"])
                assert resp["choices"][0]["message"]["content"].startswith("syn_ar(")

        await app({"type": "lifespan", "asgi": {"version": "3.0"}}, _life_recv, _life_send)
        assert [m["type"] for m in life_sent] == [
            "lifespan.startup.complete",
            "lifespan.shutdown.complete",
        ]
        assert backend.engine.started is False

    asyncio.run(_run())


def test_stdlib_async_http_server_loopback_tcp_end_to_end(tmp_path: Path) -> None:
    pol = _fast_policy(num_gpus=1)
    fleet = _make_fleet(pol, png=True)
    od_cfg = SimpleNamespace(model=str(tmp_path / "BAGEL-7B-MoT"), num_gpus=1, model_class_name="BagelPipeline")
    backend = VllmOmniUnifiedBackend.from_omni_config(
        od_cfg,
        policy=pol,
        fleet=fleet,
        tmp_root=tmp_path / "tcp_tmp",
        staging_dir=tmp_path / "tcp_stage",
    )
    app = CrossfadeServingApp(backend, model_name="bagel-tcp")

    def _http_call(url: str, *, method: str = "GET", payload: dict[str, Any] | None = None) -> tuple[int, str, bytes]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                return int(resp.status), str(resp.headers.get("Content-Type", "")), resp.read()
        except urllib.error.HTTPError as err:
            return int(err.code), str(err.headers.get("Content-Type", "")), err.read()

    async def _run() -> None:
        async with backend:
            server = StdlibAsyncHttpServer(app, host="127.0.0.1", port=0)
            async with server:
                host, port = server.bound_host, server.bound_port
                assert port > 0
                base = f"http://{host}:{port}"

                st_h, _, b_h = await asyncio.to_thread(_http_call, f"{base}/health")
                assert st_h == 200 and json.loads(b_h)["status"] == "ok"

                st_m, ct_m, b_m = await asyncio.to_thread(_http_call, f"{base}/metrics")
                assert st_m == 200 and "0.0.4" in ct_m
                assert "crossfade_num_gpus 1" in b_m.decode("utf-8")

                st_c, _, b_c = await asyncio.to_thread(
                    _http_call,
                    f"{base}/v1/chat/completions",
                    method="POST",
                    payload={
                        "messages": [{"role": "user", "content": "tcp ping"}],
                        "max_tokens": 4,
                        "session_id": "tcp_s1",
                        "close_session": False,
                    },
                )
                assert st_c == 200
                assert json.loads(b_c)["crossfade"]["session_id"] == "tcp_s1"

                st_d, _, b_d = await asyncio.to_thread(
                    _http_call,
                    f"{base}/v1/sessions/tcp_s1",
                    method="DELETE",
                )
                assert st_d == 200
                assert json.loads(b_d) == {"session_id": "tcp_s1", "closed": True}

    asyncio.run(_run())


def test_serve_cli_arg_parser_runtime_mode_and_pyproject_entrypoint(tmp_path: Path) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--model",
            str(tmp_path / "BAGEL-7B-MoT"),
            "--model-family",
            "synthetic",
            "--policy",
            "morphserve",
            "--num-gpus",
            "2",
            "--host",
            "127.0.0.1",
            "--port",
            "8123",
            "--runtime-mode",
            "unified",
            "--server",
            "stdlib",
        ]
    )
    assert args.model_family == "synthetic"
    assert args.num_gpus == 2
    assert args.runtime_mode == "unified"
    assert args.server == "stdlib"

    app = build_serving_app_from_args(args)
    assert isinstance(app, CrossfadeServingApp)
    assert app.backend.engine.policy.model_family == "synthetic"
    assert app.backend.engine.policy.num_gpus == 2
    assert getattr(app.backend.engine.fleet, "use_unified_runtime", False) is True

    # Verify pyproject.toml declares `crossfade-serve = "morphserve.serve:main"`
    repo_root = Path(__file__).resolve().parents[2]
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert "[project.scripts]" in pyproject_text
    assert 'crossfade-serve = "morphserve.serve:main"' in pyproject_text


def test_serve_module_has_zero_third_party_http_deps_and_crossfade_omni_loop_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Verify morphserve.serve imports cleanly with fastapi/uvicorn/starlette/httpx/yaml unavailable
    blocked = ("fastapi", "uvicorn", "starlette", "httpx", "yaml")
    real_import = builtins.__import__

    def _guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        root = name.split(".", 1)[0]
        if root in blocked:
            raise ImportError(f"{name} intentionally blocked")
        return real_import(name, *args, **kwargs)

    for mod_name in list(sys.modules):
        if mod_name.split(".", 1)[0] in blocked or mod_name == "morphserve.serve":
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setattr(builtins, "__import__", _guarded_import)

    import importlib

    serve_mod = importlib.import_module("morphserve.serve")
    assert hasattr(serve_mod, "CrossfadeServingApp")
    assert hasattr(serve_mod, "StdlibAsyncHttpServer")
    assert hasattr(serve_mod, "main")

    # 2. CrossfadeOmni.generate() rejects calls inside a running event loop
    pol = _fast_policy(num_gpus=1)
    omni = CrossfadeOmni(
        model=str(tmp_path / "BAGEL-7B-MoT"),
        policy=pol,
        fleet=_make_fleet(pol, png=False),
        tmp_root=tmp_path / "guard_tmp",
    )

    async def _call_inside_loop() -> None:
        with pytest.raises(RuntimeError, match="active event loop"):
            omni.generate("nope")

    asyncio.run(_call_inside_loop())


def test_crossfade_async_omni_use_unified_runtime_flag_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MORPHSERVE_USE_UNIFIED_RUNTIME", raising=False)
    a_default = CrossfadeAsyncOmni(model=str(tmp_path / "BAGEL-7B-MoT"), num_gpus=2)
    assert a_default.use_unified_runtime is False
    assert getattr(a_default.engine.fleet, "use_unified_runtime", False) is False

    a_unified = CrossfadeAsyncOmni(
        model=str(tmp_path / "BAGEL-7B-MoT"),
        num_gpus=2,
        use_unified_runtime=True,
    )
    assert a_unified.use_unified_runtime is True
    assert getattr(a_unified.engine.fleet, "use_unified_runtime", False) is True

    monkeypatch.setenv("MORPHSERVE_USE_UNIFIED_RUNTIME", "1")
    a_env = CrossfadeAsyncOmni(model=str(tmp_path / "BAGEL-7B-MoT"), num_gpus=2)
    assert a_env.use_unified_runtime is True
    assert getattr(a_env.engine.fleet, "use_unified_runtime", False) is True


def test_serving_app_error_status_codes_on_unstarted_and_admission_rejection(tmp_path: Path) -> None:
    pol = _fast_policy(num_gpus=1, enable_graceful_admission_control=True)
    fleet = _make_fleet(pol, png=False)
    od_cfg = SimpleNamespace(model=str(tmp_path / "BAGEL-7B-MoT"), num_gpus=1, model_class_name="BagelPipeline")
    backend = VllmOmniUnifiedBackend.from_omni_config(
        od_cfg,
        policy=pol,
        fleet=fleet,
        tmp_root=tmp_path / "err_tmp",
    )
    app = CrossfadeServingApp(backend, model_name="bagel-err")

    async def _run() -> None:
        # Unstarted chat -> 503
        st_unstarted, _, _ = await app.handle_http(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode("utf-8"),
        )
        assert st_unstarted == 503

        async with backend:
            backend.engine.router.update_worker_telemetry(0, kv_free_bytes=1024)
            st_rej, _, body_rej = await app.handle_http(
                "POST",
                "/v1/images/generations",
                body=json.dumps({"prompt": "huge image", "size": "1024x1024", "num_inference_steps": 2}).encode("utf-8"),
            )
            assert st_rej == 429
            assert "admission_rejected" in json.loads(body_rej)["error"]["message"]

    asyncio.run(_run())


def test_deploy_config_wires_policy_sampling_defaults_and_think_in_async_omni_and_serve(tmp_path: Path) -> None:
    """Spec (a)#2: deploy_config policy, default_sampling_params, and extra_args (`think: true`) flow through both CrossfadeAsyncOmni and serve.py."""
    think_yaml = tmp_path / "bagel_think.yaml"
    think_yaml.write_text(
        """
pipeline: bagel_think
policy: monolithic_dp
stage_args:
  - stage_id: 0
    runtime:
      devices: "0"
    default_sampling_params:
      max_tokens: 7
      seed: 314
  - stage_id: 1
    runtime:
      devices: "1"
    default_sampling_params:
      height: 768
      width: 512
      num_inference_steps: 3
""".strip()
        + "\n",
        encoding="utf-8",
    )

    model_path = str(tmp_path / "BAGEL-7B-MoT")

    # 1. CrossfadeAsyncOmni & CrossfadeOmni honor deploy_config["policy"] when policy is omitted,
    #    while an explicit policy argument still takes precedence.
    omni_default_pol = CrossfadeAsyncOmni(model=model_path, deploy_config=think_yaml, tmp_root=tmp_path / "ao_p1")
    assert omni_default_pol.engine.policy.policy_name == "monolithic_dp"
    assert omni_default_pol.backend.default_extra_args.get("think") is True
    assert omni_default_pol.backend.default_sampling_params.get("max_tokens") == 7
    assert omni_default_pol.backend.default_sampling_params.get("seed") == 314

    omni_override_pol = CrossfadeAsyncOmni(
        model=model_path,
        deploy_config=think_yaml,
        policy="morphserve",
        tmp_root=tmp_path / "ao_p2",
    )
    assert omni_override_pol.engine.policy.policy_name == "morphserve"

    omni_sync_default_pol = CrossfadeOmni(model=model_path, deploy_config=think_yaml, tmp_root=tmp_path / "so_p1")
    assert omni_sync_default_pol.engine.policy.policy_name == "monolithic_dp"

    # 2. CrossfadeAsyncOmni runtime defaults + explicit request overrides
    pol_fast = _fast_policy("monolithic_dp", num_gpus=2)
    rec_fleet_ao = _make_fleet(pol_fast, png=True, record=True)
    omni_run = CrossfadeAsyncOmni(
        model=model_path,
        deploy_config=think_yaml,
        fleet=rec_fleet_ao,
        tmp_root=tmp_path / "ao_run_tmp",
        staging_dir=tmp_path / "ao_run_stage",
        inter_turn_think_s_range=(0.0, 0.0),
        use_shared_numa_mirror=False,
        super_pool_mib=256,
        fine_kv_pool_mib=64,
        super_handle_mib=16,
    )
    assert omni_run.engine.policy.policy_name == "monolithic_dp"

    async def _run_async_omni() -> None:
        async with omni_run:
            # 2a. AR turn omitting max_tokens/seed stays ar_only and inherits default max_tokens=7
            rec_fleet_ao.sent.clear()
            ar_outs = [
                out
                async for out in omni_run.generate(
                    "Explain alpine weather",
                    sampling_params_list=[SimpleNamespace(extra_args={"tag": "ar_default"})],
                    session_id="ao_s1",
                )
            ]
            assert ar_outs[0].turn.modality_plan == "ar_only"
            assert ar_outs[0].turn.tokens == 7

            # 2b. DiT turn with only height=512 inherits think:True -> cot_then_dit, max_tokens=7, dit_steps=3, width=512, seed=314
            rec_fleet_ao.sent.clear()
            cot_outs = [
                out
                async for out in omni_run.generate(
                    "Paint alpine peak",
                    sampling_params_list=[SimpleNamespace(height=512)],
                    session_id="ao_s1",
                )
            ]
            assert cot_outs[0].turn.modality_plan == "cot_then_dit"
            assert cot_outs[0].turn.tokens == 7
            dit_cmds = [p for _, p in rec_fleet_ao.sent if p.get("op") == "EXEC_DIT"]
            assert len(dit_cmds) == 1
            assert dit_cmds[0]["height"] == 512
            assert dit_cmds[0]["width"] == 512
            assert dit_cmds[0]["dit_steps"] == 3
            assert dit_cmds[0]["seed"] == 314

            # 2c. Explicit request params override deploy_config defaults (think=False -> dit_t2i, seed=999, steps=2)
            rec_fleet_ao.sent.clear()
            ovr_outs = [
                out
                async for out in omni_run.generate(
                    "Paint explicit override",
                    sampling_params_list=[
                        SimpleNamespace(
                            height=512,
                            width=512,
                            num_inference_steps=2,
                            seed=999,
                            extra_args={"think": False},
                        )
                    ],
                    session_id="ao_s1",
                    close_session=True,
                )
            ]
            assert ovr_outs[0].turn.modality_plan == "dit_t2i"
            dit_cmds_ovr = [p for _, p in rec_fleet_ao.sent if p.get("op") == "EXEC_DIT"]
            assert len(dit_cmds_ovr) == 1
            assert dit_cmds_ovr[0]["dit_steps"] == 2
            assert dit_cmds_ovr[0]["seed"] == 999

    asyncio.run(_run_async_omni())

    # 3. serve.py CLI parser & build_serving_app_from_args honor deploy_config policy, default_sampling_params & extra_args
    parser = build_arg_parser()
    args_deploy = parser.parse_args(
        [
            "--model",
            model_path,
            "--deploy-config",
            str(think_yaml),
            "--tmp-root",
            str(tmp_path / "srv_dc_tmp"),
            "--staging-dir",
            str(tmp_path / "srv_dc_stage"),
        ]
    )
    assert args_deploy.policy is None

    rec_fleet_srv = _make_fleet(pol_fast, png=True, record=True)
    app_deploy = build_serving_app_from_args(args_deploy, fleet=rec_fleet_srv)
    assert app_deploy.backend.engine.policy.policy_name == "monolithic_dp"
    assert app_deploy.backend.default_extra_args.get("think") is True
    assert app_deploy.backend.default_sampling_params.get("max_tokens") == 7
    assert app_deploy.backend.default_sampling_params.get("seed") == 314

    # Explicit --policy overrides deploy_config["policy"]
    args_cli_pol = parser.parse_args(
        [
            "--model",
            model_path,
            "--deploy-config",
            str(think_yaml),
            "--policy",
            "morphserve",
        ]
    )
    app_cli_pol = build_serving_app_from_args(args_cli_pol, fleet=_make_fleet(_fast_policy("morphserve", num_gpus=2)))
    assert app_cli_pol.backend.engine.policy.policy_name == "morphserve"

    # 4. HTTP /v1/chat/completions & /v1/images/generations inherit think:True and default_sampling_params,
    #    while explicit request fields still take precedence!
    async def _run_serve_http() -> None:
        async with app_deploy.backend:
            # 4a. /v1/chat/completions text-only inherits max_tokens=7 (and stays ar_only)
            rec_fleet_srv.sent.clear()
            st1, _, b1 = await app_deploy.handle_http(
                "POST",
                "/v1/chat/completions",
                body=json.dumps({"messages": [{"role": "user", "content": "hi deploy config"}]}).encode("utf-8"),
            )
            assert st1 == 200
            d1 = json.loads(b1)
            assert d1["crossfade"]["modality_plan"] == "ar_only"
            assert d1["usage"]["completion_tokens"] == 7

            # 4b. /v1/chat/completions with height=512 inherits think:True -> cot_then_dit, max_tokens=7, dit_steps=3, seed=314
            rec_fleet_srv.sent.clear()
            st2, _, b2 = await app_deploy.handle_http(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(
                    {
                        "messages": [{"role": "user", "content": "draw snow ridge"}],
                        "height": 512,
                    }
                ).encode("utf-8"),
            )
            assert st2 == 200
            d2 = json.loads(b2)
            assert d2["crossfade"]["modality_plan"] == "cot_then_dit"
            assert d2["usage"]["completion_tokens"] == 7
            dit_c2 = [p for _, p in rec_fleet_srv.sent if p.get("op") == "EXEC_DIT"]
            assert len(dit_c2) == 1
            assert dit_c2[0]["height"] == 512
            assert dit_c2[0]["width"] == 512
            assert dit_c2[0]["dit_steps"] == 3
            assert dit_c2[0]["seed"] == 314

            # 4c. /v1/images/generations omitting size/steps/seed inherits think:True -> cot_then_dit, 768x512, steps=3, seed=314
            rec_fleet_srv.sent.clear()
            st3, _, b3 = await app_deploy.handle_http(
                "POST",
                "/v1/images/generations",
                body=json.dumps({"prompt": "draw harbor"}).encode("utf-8"),
            )
            assert st3 == 200
            d3 = json.loads(b3)
            assert d3["crossfade"]["modality_plan"] == "cot_then_dit"
            dit_c3 = [p for _, p in rec_fleet_srv.sent if p.get("op") == "EXEC_DIT"]
            assert len(dit_c3) == 1
            assert dit_c3[0]["height"] == 768
            assert dit_c3[0]["width"] == 512
            assert dit_c3[0]["dit_steps"] == 3
            assert dit_c3[0]["seed"] == 314

            # 4d. /v1/images/generations explicit fields override deploy_config (think=False -> dit_t2i, 512x512, steps=2, seed=88)
            rec_fleet_srv.sent.clear()
            st4, _, b4 = await app_deploy.handle_http(
                "POST",
                "/v1/images/generations",
                body=json.dumps(
                    {
                        "prompt": "draw direct",
                        "size": "512x512",
                        "num_inference_steps": 2,
                        "seed": 88,
                        "extra_args": {"think": False},
                    }
                ).encode("utf-8"),
            )
            assert st4 == 200
            d4 = json.loads(b4)
            assert d4["crossfade"]["modality_plan"] == "dit_t2i"
            dit_c4 = [p for _, p in rec_fleet_srv.sent if p.get("op") == "EXEC_DIT"]
            assert len(dit_c4) == 1
            assert dit_c4[0]["height"] == 512
            assert dit_c4[0]["width"] == 512
            assert dit_c4[0]["dit_steps"] == 2
            assert dit_c4[0]["seed"] == 88

    asyncio.run(_run_serve_http())


def test_serve_runtime_mode_omitted_honors_env_var_and_explicit_legacy_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec (c)#4: omitted --runtime-mode honors MORPHSERVE_USE_UNIFIED_RUNTIME=1; explicit --runtime-mode legacy overrides it."""
    parser = build_arg_parser()
    model_path = str(tmp_path / "BAGEL-7B-MoT")

    # 1. Env unset + --runtime-mode omitted -> legacy (False)
    monkeypatch.delenv("MORPHSERVE_USE_UNIFIED_RUNTIME", raising=False)
    args_unset = parser.parse_args(["--model", model_path, "--num-gpus", "2"])
    assert args_unset.runtime_mode is None
    app_unset = build_serving_app_from_args(args_unset)
    assert getattr(app_unset.backend.engine.fleet, "use_unified_runtime", None) is False

    # 2. MORPHSERVE_USE_UNIFIED_RUNTIME=1 + --runtime-mode omitted -> unified (True)
    monkeypatch.setenv("MORPHSERVE_USE_UNIFIED_RUNTIME", "1")
    args_env = parser.parse_args(["--model", model_path, "--num-gpus", "2"])
    assert args_env.runtime_mode is None
    app_env = build_serving_app_from_args(args_env)
    assert getattr(app_env.backend.engine.fleet, "use_unified_runtime", None) is True

    # 3. MORPHSERVE_USE_UNIFIED_RUNTIME=1 + explicit --runtime-mode legacy -> legacy (False)
    args_legacy = parser.parse_args(["--model", model_path, "--num-gpus", "2", "--runtime-mode", "legacy"])
    assert args_legacy.runtime_mode == "legacy"
    app_legacy = build_serving_app_from_args(args_legacy)
    assert getattr(app_legacy.backend.engine.fleet, "use_unified_runtime", None) is False

    # 4. MORPHSERVE_USE_UNIFIED_RUNTIME=0 + explicit --runtime-mode unified -> unified (True)
    monkeypatch.setenv("MORPHSERVE_USE_UNIFIED_RUNTIME", "0")
    args_unified = parser.parse_args(["--model", model_path, "--num-gpus", "2", "--runtime-mode", "unified"])
    assert args_unified.runtime_mode == "unified"
    app_unified = build_serving_app_from_args(args_unified)
    assert getattr(app_unified.backend.engine.fleet, "use_unified_runtime", None) is True


def test_async_omni_plain_text_with_yaml_defaults_routes_ar_only_and_yaml_utf8_bool_devices(
    tmp_path: Path,
) -> None:
    """Workstream 5: `CrossfadeAsyncOmni.generate('What is 2+2?')` with YAML DiT defaults routes as `ar_only`,
    stdlib YAML preserves non-ASCII UTF-8 double-quoted scalars, and bool `devices` are rejected."""
    from morphserve.engine.vllm_omni_backend import _parse_device_ids, _parse_yaml_stdlib

    # 1. Pure-stdlib YAML double-quoted UTF-8 preservation + bool device rejection
    parsed = _parse_yaml_stdlib('title: "café 中文 \\"ok\\"\\nline2"\ndevices: true\n')
    assert parsed["title"] == 'café 中文 "ok"\nline2'
    assert _parse_device_ids(True) == set()
    assert _parse_device_ids([False, 0, "1"]) == {"0", "1"}

    # 2. Plain text with sampling_params_list=None + YAML DiT defaults MUST route as ar_only!
    deploy_yaml = tmp_path / "bagel_defaults.yaml"
    deploy_yaml.write_text(
        """
pipeline: bagel_think
policy: monolithic_dp
stage_args:
  - stage_id: 0
    runtime:
      devices: "0"
    default_sampling_params:
      max_tokens: 6
      seed: 123
  - stage_id: 1
    runtime:
      devices: "1"
    default_sampling_params:
      height: 768
      width: 512
      num_inference_steps: 4
""".strip()
        + "\n",
        encoding="utf-8",
    )

    pol_fast = _fast_policy("monolithic_dp", num_gpus=2)
    rec_fleet = _make_fleet(pol_fast, png=True, record=True)
    omni = CrossfadeAsyncOmni(
        model=str(tmp_path / "BAGEL-7B-MoT"),
        deploy_config=deploy_yaml,
        fleet=rec_fleet,
        tmp_root=tmp_path / "plain_ar_tmp",
        inter_turn_think_s_range=(0.0, 0.0),
        use_shared_numa_mirror=False,
        super_pool_mib=256,
        fine_kv_pool_mib=64,
        super_handle_mib=16,
    )

    async def _run() -> None:
        async with omni:
            rec_fleet.sent.clear()
            outs = [out async for out in omni.generate("What is 2+2?")]
            assert len(outs) == 1
            assert outs[0].turn.modality_plan == "ar_only"
            assert outs[0].turn.tokens == 6
            assert [p for _, p in rec_fleet.sent if p.get("op") == "EXEC_DIT"] == []

    asyncio.run(_run())

    # 3. Injected backend alongside deploy_config receives default_sampling_params & default_extra_args
    injected_fleet = _make_fleet(pol_fast, png=False, record=True)
    injected_backend = VllmOmniUnifiedBackend.from_omni_config(
        SimpleNamespace(model=str(tmp_path / "BAGEL-7B-MoT"), num_gpus=2),
        policy=pol_fast,
        fleet=injected_fleet,
        tmp_root=tmp_path / "inj_tmp",
    )
    omni_inj = CrossfadeAsyncOmni(
        model=str(tmp_path / "BAGEL-7B-MoT"),
        deploy_config=deploy_yaml,
        backend=injected_backend,
    )
    assert omni_inj.backend.default_sampling_params.get("max_tokens") == 6
    assert omni_inj.backend.default_extra_args.get("think") is True


def test_serve_security_validation_dedup_and_lifespan_async_shutdown(tmp_path: Path) -> None:
    """Workstream 5: HTTP 400 validation, file:// default-deny + whitelist, client save_image_path strip,
    path-traversal session_id sanitization, dedup_response_images, and async ASGI lifespan shutdown."""
    pol = _fast_policy(num_gpus=1)
    fleet = _make_fleet(pol, png=True)
    od_cfg = SimpleNamespace(model=str(tmp_path / "BAGEL-7B-MoT"), num_gpus=1, model_class_name="BagelPipeline")
    tmp_root = tmp_path / "sec_tmp"
    stage_dir = tmp_path / "sec_stage"
    allowed_dir = tmp_path / "allowed_imgs"
    allowed_dir.mkdir(parents=True, exist_ok=True)
    forbidden_dir = tmp_path / "forbidden_imgs"
    forbidden_dir.mkdir(parents=True, exist_ok=True)

    # Create tiny valid PNGs in allowed & forbidden dirs
    png_bytes = base64.b64decode(_make_png_data_uri(16, 16).split(",", 1)[1])
    ok_img = allowed_dir / "ok.png"
    ok_img.write_bytes(png_bytes)
    bad_img = forbidden_dir / "secret.png"
    bad_img.write_bytes(png_bytes)

    backend = VllmOmniUnifiedBackend.from_omni_config(
        od_cfg,
        policy=pol,
        fleet=fleet,
        tmp_root=tmp_root,
        staging_dir=stage_dir,
    )
    app_default = CrossfadeServingApp(backend, model_name="bagel-sec")
    app_allowed = CrossfadeServingApp(
        backend,
        model_name="bagel-sec",
        allow_local_file_urls=True,
        allowed_local_dirs=(allowed_dir,),
        dedup_response_images=True,
    )

    async def _run() -> None:
        async with backend:
            # 1. Invalid steps / seed / max_tokens -> HTTP 400 JSON (never unhandled 500)
            for bad_payload in (
                {"prompt": "p", "num_inference_steps": "abc"},
                {"prompt": "p", "num_inference_steps": True},
                {"prompt": "p", "seed": "not_an_int"},
                {"prompt": "p", "max_tokens": 0},
            ):
                st, _, body = await app_default.handle_http(
                    "POST",
                    "/v1/images/generations",
                    body=json.dumps(bad_payload).encode("utf-8"),
                )
                assert st == 400
                assert "error" in json.loads(body)

            # 2. file:// & bare local paths denied by default
            for local_ref in (ok_img.as_uri(), str(ok_img)):
                st_deny, _, body_deny = await app_default.handle_http(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps(
                        {
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": "inspect"},
                                        {"type": "image_url", "image_url": {"url": local_ref}},
                                    ],
                                }
                            ]
                        }
                    ).encode("utf-8"),
                )
                assert st_deny == 400
                assert "disabled" in json.loads(body_deny)["error"]["message"].lower()

            # 3. file:// inside allowed_local_dirs succeeds; outside allowed_local_dirs -> 400
            st_ok_local, _, _ = await app_allowed.handle_http(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": "inspect allowed"},
                                    {"type": "image_url", "image_url": {"url": ok_img.as_uri()}},
                                ],
                            }
                        ],
                        "max_tokens": 2,
                    }
                ).encode("utf-8"),
            )
            assert st_ok_local == 200

            st_esc_local, _, _ = await app_allowed.handle_http(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": "inspect forbidden"},
                                    {"type": "image_url", "image_url": {"url": bad_img.as_uri()}},
                                ],
                            }
                        ]
                    }
                ).encode("utf-8"),
            )
            assert st_esc_local == 400

            # 4. Client-supplied extra_args["save_image_path"] is stripped/ignored
            pwn_path = tmp_path / "pwn_output.png"
            st_img, _, body_img = await app_default.handle_http(
                "POST",
                "/v1/images/generations",
                body=json.dumps(
                    {
                        "prompt": "safe write",
                        "size": "512x512",
                        "num_inference_steps": 2,
                        "response_format": "url",
                        "extra_args": {"save_image_path": str(pwn_path)},
                    }
                ).encode("utf-8"),
            )
            assert st_img == 200
            assert not pwn_path.exists()
            gen_url = Path(json.loads(body_img)["data"][0]["url"])
            assert gen_url.resolve().is_relative_to(stage_dir.resolve())

            # 5. Path-traversal session_id is safely slugged on disk while logical session_id is returned
            from morphserve.engine.cluster_engine import sanitize_filename_token

            bad_sid = "../escape/../../evil_sess"
            safe_tok = sanitize_filename_token(bad_sid)
            assert "/" not in safe_tok and "\\" not in safe_tok and ".." not in safe_tok
            assert sanitize_filename_token("sess_interleaved_0") == "sess_interleaved_0"
            st_sid, _, body_sid = await app_allowed.handle_http(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(
                    {
                        "messages": [{"role": "user", "content": "draw safe slug"}],
                        "modalities": ["text", "image"],
                        "max_tokens": 2,
                        "height": 512,
                        "width": 512,
                        "num_inference_steps": 2,
                        "session_id": bad_sid,
                        "close_session": True,
                    }
                ).encode("utf-8"),
            )
            assert st_sid == 200
            d_sid = json.loads(body_sid)
            assert d_sid["crossfade"]["session_id"] == bad_sid
            # 6. dedup_response_images=True omits top-level "images" while keeping choices[0].message.images
            assert "images" not in d_sid
            assert len(d_sid["choices"][0]["message"]["images"]) == 1
            assert not (tmp_path / "evil_sess_t0.png").exists()

    asyncio.run(_run())

    # 7. ASGI lifespan shutdown invokes async backend.__aexit__ and drains active sessions
    async def _run_lifespan_drain() -> None:
        backend2 = VllmOmniUnifiedBackend.from_omni_config(
            od_cfg,
            policy=pol,
            fleet=_make_fleet(pol, png=False),
            tmp_root=tmp_path / "life_drain_tmp",
        )
        app2 = CrossfadeServingApp(backend2, model_name="bagel-life")
        aexit_called = False
        orig_aexit = backend2.__aexit__

        async def _spy_aexit(exc_type: Any, exc: Any, tb: Any) -> None:
            nonlocal aexit_called
            aexit_called = True
            await orig_aexit(exc_type, exc, tb)

        backend2.__aexit__ = _spy_aexit  # type: ignore[method-assign]
        msgs = iter([{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}])
        sent: list[dict[str, Any]] = []

        async def _recv() -> dict[str, Any]:
            return next(msgs)

        async def _send(m: dict[str, Any]) -> None:
            sent.append(m)
            if m["type"] == "lifespan.startup.complete":
                # Open a persistent session before shutdown
                st_open, _, _ = await app2.handle_http(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps(
                        {
                            "messages": [{"role": "user", "content": "keep open"}],
                            "session_id": "life_open_s1",
                            "close_session": False,
                        }
                    ).encode("utf-8"),
                )
                assert st_open == 200
                assert (await backend2.health()).active_sessions == 1

        await app2({"type": "lifespan", "asgi": {"version": "3.0"}}, _recv, _send)
        assert aexit_called is True
        assert [m["type"] for m in sent] == ["lifespan.startup.complete", "lifespan.shutdown.complete"]
        assert backend2.engine.started is False

    asyncio.run(_run_lifespan_drain())


def test_stdlib_http_server_body_limit_chunked_lf_and_error_responses(tmp_path: Path) -> None:
    """Workstream 5: StdlibAsyncHttpServer returns 413 on oversized bodies, handles LF chunk terminators,
    and returns structured 400/500 JSON responses instead of silent TCP drops."""
    pol = _fast_policy(num_gpus=1)
    od_cfg = SimpleNamespace(model=str(tmp_path / "BAGEL-7B-MoT"), num_gpus=1, model_class_name="BagelPipeline")
    backend = VllmOmniUnifiedBackend.from_omni_config(
        od_cfg,
        policy=pol,
        fleet=_make_fleet(pol, png=False),
        tmp_root=tmp_path / "http_lim_tmp",
    )
    app = CrossfadeServingApp(backend, model_name="bagel-lim")

    async def _raw_exchange(host: str, port: int, wire: bytes) -> tuple[int, dict[str, Any]]:
        reader, writer = await asyncio.open_connection(host, port)
        try:
            writer.write(wire)
            await writer.drain()
            raw = await asyncio.wait_for(reader.read(), timeout=5.0)
        finally:
            writer.close()
            await writer.wait_closed()
        head, _, body = raw.partition(b"\r\n\r\n")
        status_line = head.split(b"\r\n", 1)[0].decode("latin-1")
        code = int(status_line.split(" ")[1])
        return code, json.loads(body.decode("utf-8"))

    async def _run() -> None:
        async with backend:
            server = StdlibAsyncHttpServer(app, host="127.0.0.1", port=0, max_body_bytes=64, read_timeout_s=2.0)
            async with server:
                h, p = server.bound_host, server.bound_port

                # 1. Oversized Content-Length -> 413
                big_body = b"x" * 128
                code_413, payload_413 = await _raw_exchange(
                    h,
                    p,
                    (
                        f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                        f"Content-Length: {len(big_body)}\r\n\r\n"
                    ).encode("latin-1")
                    + big_body,
                )
                assert code_413 == 413
                assert payload_413["error"]["type"] == "payload_too_large"

                # 2. Oversized chunked body -> 413
                chunk_big = f"{len(big_body):x}\r\n".encode("ascii") + big_body + b"\r\n0\r\n\r\n"
                code_c413, _ = await _raw_exchange(
                    h,
                    p,
                    b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n"
                    + chunk_big,
                )
                assert code_c413 == 413

                # 3. Valid small chunked body with bare LF terminator -> 200
                small_json = b'{"messages":[{"role":"user","content":"ok"}]}'
                chunk_lf = f"{len(small_json):x}\n".encode("ascii") + small_json + b"\n0\n\n"
                code_lf, payload_lf = await _raw_exchange(
                    h,
                    p,
                    b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n"
                    + chunk_lf,
                )
                assert code_lf == 200
                assert payload_lf["object"] == "chat.completion"

                # 4. Invalid Content-Length -> 400 JSON (not silent drop!)
                code_400, payload_400 = await _raw_exchange(
                    h,
                    p,
                    b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: nope\r\n\r\n",
                )
                assert code_400 == 400
                assert payload_400["error"]["type"] == "bad_request"

                # 5. Unexpected app error -> 500 JSON (not silent drop!)
                orig_handle = app.handle_http

                async def _boom(*args: Any, **kwargs: Any) -> Any:
                    del args, kwargs
                    raise KeyError("unexpected_boom")

                app.handle_http = _boom  # type: ignore[method-assign]
                try:
                    code_500, payload_500 = await _raw_exchange(
                        h,
                        p,
                        b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
                    )
                    assert code_500 == 500
                    assert payload_500["error"]["type"] == "internal_server_error"
                finally:
                    app.handle_http = orig_handle  # type: ignore[method-assign]

    asyncio.run(_run())



