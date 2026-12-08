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

