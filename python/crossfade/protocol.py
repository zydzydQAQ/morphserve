"""Typed frozen protocol messages for the 3 explicit worker channels and session results.

Channels:
- `main_q`: `ArCmd` (non-preemptive/normal), `DitCmd`, `PrepCmd`, `ControlCmd`
- `preempt_q`: `ArCmd` (preemptive AR wave), `ReleaseCmd` (free context / reclaim)
- `xfer_q`: `TransferCmd` (pin/pack/send/recv/unpack/drop over NCCL or SHM)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# Explicit channel names routed by `ModelWorker` inbox demultiplexer.
CHANNEL_MAIN = "main"
CHANNEL_PREEMPT = "preempt"
CHANNEL_XFER = "xfer"


@dataclass(frozen=True)
class TurnSpec:
    """Single multimodal conversational turn."""

    turn_idx: int
    modality_plan: str  # "ar_only" | "cot_then_dit" | "dit_edit" | "dit_t2i"
    prompt: str
    image_paths: tuple[str, ...] = ()
    height: int = 512
    width: int = 512
    dit_steps: int = 20
    max_ar_tokens: int = 48
    expected_answer: str = ""
    geneval_meta: dict[str, Any] = field(default_factory=dict)
    use_prev_image: bool = False
    ar_ttft_slo_ms: float = 0.0
    dit_slo_ms: float = 0.0


@dataclass(frozen=True)
class SessionSpec:
    """One multi-turn or single-turn multimodal request session."""

    session_id: str
    quadrant: str
    source_dataset: str = "interleaved_bench"
    arrival_offset_s: float = 0.0
    turns: tuple[TurnSpec, ...] = ()
    phase_label: str = ""


@dataclass(frozen=True)
class ArCmd:
    """Autoregressive understanding / CoT command."""

    cmd_id: str
    ctx_id: str
    prompt: str
    image_paths: tuple[str, ...] = ()
    use_prev_image: bool = False
    max_ar_tokens: int = 48
    prepare_for_dit: bool = False
    tpot_slo_ms: float = 101.40
    ttft_slo_ms: float = 0.0
    n_in_tokens: int = 0
    preemptive: bool = False
    seed: int = 42

    def to_wire(self) -> dict[str, Any]:
        return {
            "channel": CHANNEL_PREEMPT if self.preemptive else CHANNEL_MAIN,
            "op": "RUN_AR",
            **asdict(self),
        }


@dataclass(frozen=True)
class DitCmd:
    """Diffusion generation / editing command."""

    cmd_id: str
    ctx_id: str
    prompt: str
    height: int = 512
    width: int = 512
    dit_steps: int = 20
    seed: int = 42
    image_paths: tuple[str, ...] = ()
    use_prev_image: bool = False
    release_after_dit: bool = False
    save_image_path: str = ""
    est_dit_ms: float = 0.0

    def to_wire(self) -> dict[str, Any]:
        return {"channel": CHANNEL_MAIN, "op": "RUN_DIT", **asdict(self)}


@dataclass(frozen=True)
class TransferCmd:
    """Cross-GPU state transfer command routed on `xfer_q`."""

    cmd_id: str
    op: str  # PIN_STREAM_CTX | PREP_STREAM_RECV | STREAM_SEND_NCCL | STREAM_RECV_NCCL |
    # COMMIT_STREAM_RECV | DROP_STREAM_RECV | UNPIN_STREAM_CTX |
    # PACK_CTX | ALLOC_RECV_BUF | SEND_NCCL | RECV_NCCL | UNPACK_CTX |
    # DROP_PACKED_CTX | DROP_RECV_BUF | SEND_SHM | RECV_SHM | ENSURE_CTX_RESIDENT
    payload: dict[str, Any] = field(default_factory=dict)

    def to_wire(self) -> dict[str, Any]:
        return {"channel": CHANNEL_XFER, "op": self.op, "cmd_id": self.cmd_id, **self.payload}


@dataclass(frozen=True)
class ReleaseCmd:
    """High-priority context release, think-time swap hint, or headroom reclaim command."""

    cmd_id: str
    op: str  # RELEASE_CTX | MARK_THINKING | RECLAIM_HEADROOM
    ctx_id: str = ""
    needed_bytes: int = 0
    expect_ack: bool = True

    def to_wire(self) -> dict[str, Any]:
        return {"channel": CHANNEL_PREEMPT, **asdict(self)}


@dataclass(frozen=True)
class WorkerSnapshot:
    """Worker readiness and telemetry snapshot returned by a GPU rank."""

    rank: int
    resident_alpha: float = 1.0
    kv_free_bytes: int = 0
    pt_free_bytes: int = 0
    reserved_mib: float = 0.0
    supports_stream_transfer: bool = False
    telemetry_seq: int = 0
    gen_expert_bytes: int = 0
    num_dit_layers: int = 0
    min_ar_kv_bytes: int = 0


@dataclass(frozen=True)
class WorkerAck:
    """Standardized worker acknowledgement envelope."""

    cmd_id: str
    status: str = "ok"
    error: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_wire(cls, msg: dict[str, Any]) -> "WorkerAck":
        return cls(
            cmd_id=str(msg.get("cmd_id", "")),
            status=str(msg.get("status", "ok")),
            error=str(msg.get("error", "")),
            data=dict(msg),
        )


@dataclass
class TurnMetrics:
    """Per-turn latency and routing breakdown."""

    turn_idx: int
    modality_plan: str
    status: str = "ok"
    ar_ttft_ms: float | None = None
    ar_tpots_ms: list[float] = field(default_factory=list)
    dit_ms: float | None = None
    height: int = 0
    dit_steps: int = 0
    kv_bytes: int = 0
    shipped: bool = False
    morphed: bool = False
    has_image: bool = False
    num_images: int = 0
    image_res: int = 0
    queue_ms: float = 0.0
    h2d_weight_ms: float = 0.0
    kv_transfer_ms: float = 0.0
    vae_ms: float = 0.0
    preempt_yield_ms: float = 0.0


@dataclass
class SessionResult:
    """End-to-end outcome of a single session executed by `CrossfadeOrchestrator`."""

    session_id: str
    quadrant: str
    status: str
    e2e_ms: float
    arrival_offset_s: float = 0.0
    completed_offset_s: float = 0.0
    phase_label: str = ""
    think_time_ms: float = 0.0
    active_jct_ms: float = 0.0
    turns: list[TurnMetrics] = field(default_factory=list)
    ar_texts: list[str] = field(default_factory=list)
    image_paths_out: list[str] = field(default_factory=list)
    path_a_ships: int = 0
    path_b_morphs: int = 0
    path_b_weight_morphs: int = 0
    path_b_local_hot: int = 0
    cross_node_ships: int = 0
    ship_bytes_list: list[int] = field(default_factory=list)
    ship_ms_list: list[float] = field(default_factory=list)
    preempted_ar_turns: int = 0
    total_yields: int = 0
    oom_retries: int = 0
    ar_batch_widths: list[int] = field(default_factory=list)
    resident_alpha_sample: float = 1.0
    error: str = ""
