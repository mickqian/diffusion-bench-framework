"""TCO calculations: $/video-min (primary video North Star) and $/1K images.

Every cell's cost is derived from measured wall-clock latency (or QPS for
throughput rows), GPU count, output video duration (`num_frames / fps`), and
the reference per-GPU hourly rate in `configs/benchmark/gpu_pricing.json`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DEFAULT_PRICING_PATH = Path(__file__).resolve().parents[2] / "configs" / "benchmark" / "gpu_pricing.json"

_FAMILY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("gb300", re.compile(r"\bgb300\b", re.I)),
    ("b300", re.compile(r"\bb300\b", re.I)),
    ("gb200", re.compile(r"\bgb200\b", re.I)),
    ("b200", re.compile(r"\bb200\b", re.I)),
    ("mi355x", re.compile(r"\bmi355x\b", re.I)),
    ("mi350x", re.compile(r"\bmi350x\b", re.I)),
    ("mi300x", re.compile(r"\bmi300x\b", re.I)),
    ("h200", re.compile(r"\bh200\b", re.I)),
    ("h100", re.compile(r"\bh100\b", re.I)),
    ("rtxpro6000", re.compile(r"\brtx\s*pro\s*6000\b", re.I)),
    ("rtx5090", re.compile(r"\brtx\s*5090\b", re.I)),
    ("rtx4090", re.compile(r"\brtx\s*4090\b", re.I)),
    ("gb10", re.compile(r"\bgb10\b", re.I)),
)


def load_gpu_pricing(path: Path | None = None) -> dict[str, dict[str, Any]]:
    pricing_path = path or DEFAULT_PRICING_PATH
    if not pricing_path.is_file():
        return {}
    raw = json.loads(pricing_path.read_text(encoding="utf-8"))
    return raw.get("gpu_hourly_usd") or {}


def resolve_gpu_family(
    gpu_label: str | None,
    hardware: dict[str, Any] | None = None,
) -> str | None:
    """Identify the canonical GPU family key from run label or hardware metadata."""
    candidates: list[str] = []
    if gpu_label:
        candidates.append(str(gpu_label))
    if isinstance(hardware, dict):
        override = hardware.get("hardware_profile_override")
        if override:
            candidates.append(str(override))
        for item in hardware.get("gpus") or []:
            candidates.append(str(item))
    for text in candidates:
        for family, pattern in _FAMILY_PATTERNS:
            if pattern.search(text):
                return family
    return None


def resolve_gpu_hourly_usd(
    gpu_label: str | None,
    *,
    hardware: dict[str, Any] | None = None,
    pricing: dict[str, dict[str, Any]] | None = None,
) -> tuple[str | None, float | None]:
    table = load_gpu_pricing() if pricing is None else pricing
    family = resolve_gpu_family(gpu_label, hardware)
    if family is None or family not in table:
        return family, None
    rate = table[family].get("usd_per_gpu_hour")
    return family, (float(rate) if isinstance(rate, (int, float)) and rate > 0 else None)


def case_modality_and_duration(case_cfg: dict[str, Any]) -> tuple[str, float | None]:
    """Return ``("video", duration_seconds)`` or ``("image", None)``."""
    num_frames = case_cfg.get("num_frames")
    fps = case_cfg.get("fps")
    if (
        isinstance(num_frames, (int, float))
        and num_frames > 1
        and isinstance(fps, (int, float))
        and fps > 0
    ):
        return "video", round(float(num_frames) / float(fps), 4)
    # Fallback for video cases declaring explicit target duration without frames/fps.
    task = str(case_cfg.get("task") or "").lower()
    if "video" in task or "t2v" in task or "i2v" in task or "t2va" in task:
        extra = (case_cfg.get("framework_request_extra") or {}).get("sglang") or {}
        dur = (extra.get("target") or {}).get("duration_seconds")
        if isinstance(dur, (int, float)) and dur > 0:
            return "video", round(float(dur), 4)
        return "video", None
    return "image", None


def compute_cell_tco(
    *,
    modality: str,
    video_duration_s: float | None,
    gpus: int | float | None,
    gpu_hourly_usd: float | None,
    latency_s: float | None = None,
    qps: float | None = None,
) -> dict[str, float]:
    """Compute per-cell TCO metrics.

    - Video: ``usd_per_video_min`` (North Star) and ``usd_per_clip``.
    - Image: ``usd_per_1k_images``.
    """
    if not (
        isinstance(gpus, (int, float))
        and gpus > 0
        and isinstance(gpu_hourly_usd, (int, float))
        and gpu_hourly_usd > 0
    ):
        return {}
    if isinstance(qps, (int, float)) and qps > 0:
        seconds_per_item = 1.0 / float(qps)
    elif isinstance(latency_s, (int, float)) and latency_s > 0:
        seconds_per_item = float(latency_s)
    else:
        return {}

    usd_per_sec = (float(gpus) * float(gpu_hourly_usd)) / 3600.0
    usd_per_item = usd_per_sec * seconds_per_item
    if modality == "video":
        out = {"usd_per_clip": round(usd_per_item, 4)}
        if isinstance(video_duration_s, (int, float)) and video_duration_s > 0:
            out["usd_per_video_min"] = round(
                usd_per_item * (60.0 / float(video_duration_s)), 4
            )
        return out
    return {"usd_per_1k_images": round(usd_per_item * 1000.0, 4)}
