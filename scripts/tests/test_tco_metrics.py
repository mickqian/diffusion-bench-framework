#!/usr/bin/env python3
"""Verify $/video-min (North Star), $/1K images, and AMD MI355X/MI350X TCO export."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from diffusion_bench.page_export import build_sections  # noqa: E402
from diffusion_bench.tco import (  # noqa: E402
    case_modality_and_duration,
    compute_cell_tco,
    load_gpu_pricing,
    resolve_gpu_family,
    resolve_gpu_hourly_usd,
)

fail = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global fail
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{(' -- ' + detail) if detail else ''}")
    if not cond:
        fail = 1


pricing = load_gpu_pricing()
for family in ("b300", "b200", "h200", "h100", "mi355x", "mi350x", "mi300x", "rtxpro6000"):
    check(f"gpu_pricing.json covers {family}", family in pricing and pricing[family]["usd_per_gpu_hour"] > 0)

check(
    "resolve_gpu_family detects AMD MI355X",
    resolve_gpu_family("8x AMD Instinct MI355X 288GB") == "mi355x",
)
check(
    "resolve_gpu_family detects AMD MI350X",
    resolve_gpu_family("8x AMD Instinct MI350X 288GB") == "mi350x",
)
check(
    "resolve_gpu_family detects RTX PRO 6000",
    resolve_gpu_family("1x NVIDIA RTX PRO 6000 Blackwell 96GB") == "rtxpro6000",
)

fam, rate = resolve_gpu_hourly_usd("4x AMD Instinct MI355X 288GB")
check("MI355X hourly rate resolves cleanly", fam == "mi355x" and rate == 4.2, f"{fam}={rate}")

# Video $/video-min single-request formula:
# 2 GPUs * $5.50/hr / 3600 * 62.08s * (60 / (124/24)) = $2.2035 / video-min
mod, dur = case_modality_and_duration({"num_frames": 124, "fps": 24})
check("video modality + duration from frames/fps", mod == "video" and math.isclose(dur, 124 / 24, rel_tol=1e-4))
vid_tco = compute_cell_tco(
    modality=mod, video_duration_s=dur, gpus=2, gpu_hourly_usd=5.5, latency_s=62.08
)
expected_vid_min = (2 * 5.5 / 3600.0) * 62.08 * (60.0 / dur)
check(
    "video $/video-min single_e2e formula exact",
    math.isclose(vid_tco["usd_per_video_min"], expected_vid_min, rel_tol=1e-3),
    f"got {vid_tco['usd_per_video_min']} vs {expected_vid_min:.4f}",
)

# Video $/video-min throughput formula: QPS = 0.0168 clip/s on 2 GPUs
vid_tput_tco = compute_cell_tco(
    modality="video", video_duration_s=5.0, gpus=2, gpu_hourly_usd=4.2, qps=0.0168
)
expected_tput_vid_min = (2 * 4.2 / (3600.0 * 0.0168)) * (60.0 / 5.0)
check(
    "video $/video-min throughput formula exact",
    math.isclose(vid_tput_tco["usd_per_video_min"], expected_tput_vid_min, rel_tol=1e-3),
    f"got {vid_tput_tco['usd_per_video_min']} vs {expected_tput_vid_min:.4f}",
)

# Image $/1K images formula: 1 GPU * $5.50/hr / 3600 * 1.8s * 1000 = $2.75 / 1K images
img_mod, img_dur = case_modality_and_duration({"width": 1024, "height": 1024})
check("image modality has no duration", img_mod == "image" and img_dur is None)
img_tco = compute_cell_tco(
    modality=img_mod, video_duration_s=img_dur, gpus=1, gpu_hourly_usd=5.5, latency_s=1.8
)
expected_img_1k = (1 * 5.5 / 3600.0) * 1.8 * 1000.0
check(
    "image $/1K images formula exact",
    math.isclose(img_tco["usd_per_1k_images"], expected_img_1k, rel_tol=1e-3),
    f"got {img_tco['usd_per_1k_images']} vs {expected_img_1k:.4f}",
)

# End-to-end page_export.build_sections emits TCO fields on AMD MI355X run
merged = {
    "hardware": {"gpus": ["AMD Instinct MI355X, 288000 MiB"], "hardware_profile_override": "mi355x"},
    "results": [
        {"case_id": "minimax_h3_t2va_5s", "framework": "sglang", "num_gpus": 2, "latency_s": 70.0, "framework_metadata": {"profile": "mi355x-2gpu"}},
        {"case_id": "minimax_h3_t2va_5s", "framework": "vllm-omni", "num_gpus": 2, "latency_s": 82.0, "framework_metadata": {"profile": "default"}},
        {"case_id": "krea2_turbo_t2i_1024", "framework": "sglang", "num_gpus": 1, "latency_s": 1.2, "framework_metadata": {"profile": "default"}},
    ],
    "throughput_results": [
        {
            "case_id": "minimax_h3_t2va_5s",
            "framework": "sglang",
            "num_gpus": 2,
            "metrics": {"throughput_rps": 0.025, "p50_s": 75.0, "p99_s": 78.0},
            "framework_metadata": {"profile": "mi355x-dp2"},
        }
    ],
}
config = {
    "cases": [
        {"id": "minimax_h3_t2va_5s", "label": "MiniMax-H3 T2V+A", "width": 1344, "height": 768, "num_frames": 124, "fps": 24, "num_inference_steps": 50, "num_gpus": 2},
        {"id": "krea2_turbo_t2i_1024", "label": "Krea-2 Turbo", "width": 1024, "height": 1024, "num_inference_steps": 8, "num_gpus": 1},
    ]
}
sections = build_sections(
    merged,
    config,
    run_id="mi355x-20261220",
    run_label="AMD MI355X video baseline",
    gpu="4x AMD Instinct MI355X 288GB",
    date="2026-12-20",
)
check("build_sections emits both single_e2e and throughput", len(sections) == 2)
single = sections[0]
check(
    "section carries MI355X tco_pricing",
    (single.get("tco_pricing") or {}).get("gpu_family") == "mi355x"
    and (single.get("tco_pricing") or {}).get("gpu_hourly_usd") == 4.2,
)
vid_row = single["rows"][0]
img_row = single["rows"][1]
check(
    "video row exports $/video-min per cell",
    vid_row["modality"] == "video"
    and vid_row["tco_unit"] == "$/video-min"
    and vid_row["cells"]["sglang"]["usd_per_video_min"] < vid_row["cells"]["vllm-omni"]["usd_per_video_min"],
)
check(
    "image row exports $/1K images per cell",
    img_row["modality"] == "image"
    and img_row["tco_unit"] == "$/1K images"
    and img_row["cells"]["sglang"]["usd_per_1k_images"] > 0,
)
tput = sections[1]
check(
    "throughput video row exports $/video-min from QPS",
    tput["rows"][0]["cells"]["sglang"]["usd_per_video_min"] > 0,
)

# Verify docs/index.html renders TCO columns & preserves MI355X/MI350X suffix in shortGpu
page = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
check("docs/index.html has TCO column header", "TCO ($/vid-min · $/1K)" in page)
check("docs/index.html has MI355X & MI350X pricing", "mi355x: 4.2" in page and "mi350x: 3.6" in page)
check("docs/index.html preserves MI3xxX suffix in shortGpu", "MI\\d{3}X" in page)

sys.exit(fail)
