"""Vidu S3 synthetic media staging and vLLM-Omni WebSocket `/v1/realtime/video` client.

Vidu S3 serves audio-driven Avatar (`avatar-mini`/`avatar-pro`) and video Editing
(`editing-mini`/`editing-pro`). SGLang serves both via `/v1/videos` (MP4 output)
while vLLM-Omni serves them online via WebSocket `/v1/realtime/video` (streamed
fMP4 chunks). Both sides consume the exact same per-request media files generated
here and time from request submission until the final MP4/fMP4 byte is received.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import struct
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

from PIL import Image

from diffusion_bench import fastvideo_client

VIDU_S3_MEDIA_ROOT = Path(
    os.environ.get(
        "DIFFUSION_BENCH_VIDU_S3_MEDIA_DIR",
        os.path.join(tempfile.gettempdir(), "diffusion_bench_vidu_s3_media"),
    )
)
REF_PATCH_PX = 8


def _mark_image_variant(image: Image.Image, variant: int) -> Image.Image:
    """Stamp two 8x8 grey squares at center encoding `variant` (00..99)."""
    marked = image.copy()
    cx, cy = marked.width // 2, marked.height // 2
    for column, digit in enumerate(divmod(int(variant) % 100, 10)):
        level = 8 + 24 * digit
        fill = (level, level, level)
        left = cx + (column - 1) * REF_PATCH_PX
        marked.paste(fill, (left, cy - REF_PATCH_PX // 2, left + REF_PATCH_PX, cy + REF_PATCH_PX // 2))
    return marked


def _write_synthetic_portrait(path: Path, variant: int, width: int = 384, height: int = 688) -> None:
    if path.exists():
        return
    ramp_h = Image.linear_gradient("L").resize((width, height))
    ramp_v = Image.linear_gradient("L").transpose(Image.Transpose.ROTATE_90).resize((width, height))
    blue = Image.new("L", (width, height), 110)
    img = Image.merge("RGB", (ramp_h, ramp_v, blue))
    img = _mark_image_variant(img, variant)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.png")
    img.save(tmp, format="PNG")
    os.replace(tmp, path)


def _write_synthetic_wav(path: Path, variant: int, duration_s: float = 2.5, sample_rate: int = 48000) -> None:
    if path.exists():
        return
    n_samples = int(round(duration_s * sample_rate))
    # Vary carrier frequency slightly by variant so audio embeddings are distinct per request.
    f1 = 220.0 + (int(variant) % 100) * 0.5
    f2 = 440.0 + (int(variant) % 100) * 0.25
    frames = bytearray(n_samples * 2)
    two_pi = 2.0 * math.pi
    for i in range(n_samples):
        t = i / sample_rate
        val = 0.18 * math.sin(two_pi * f1 * t) + 0.12 * math.sin(two_pi * f2 * t)
        struct.pack_into("<h", frames, i * 2, max(-32767, min(32767, int(val * 32767))))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    os.replace(tmp, path)


def _write_synthetic_source_mp4(path: Path, duration_s: float = 2.0, fps: int = 24) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=480x720:rate={fps}:duration={duration_s}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(tmp),
        ],
        check=True,
    )
    os.replace(tmp, path)


def ensure_vidu_s3_media(case: dict[str, Any]) -> dict[str, Any]:
    """Ensure deterministic per-request media files exist on disk and return their paths."""
    spec = case.get("vidu_s3_media") or {}
    mode = str(spec.get("mode") or "avatar").lower()
    variant = int(case.get("input_variant", 0))
    case_dir = VIDU_S3_MEDIA_ROOT / str(case["id"]) / f"take_{variant:02d}"
    VIDU_S3_MEDIA_ROOT.mkdir(parents=True, exist_ok=True)

    if mode == "avatar":
        portrait = case_dir / "avatar_portrait.png"
        audio = case_dir / "avatar_audio.wav"
        duration_s = float(spec.get("audio_duration_s", 2.5))
        _write_synthetic_portrait(portrait, variant)
        _write_synthetic_wav(audio, variant, duration_s=duration_s)
        return {
            "media_dir": str(VIDU_S3_MEDIA_ROOT),
            "image_path": str(portrait),
            "audio_path": str(audio),
        }
    if mode == "editing":
        source_mp4 = VIDU_S3_MEDIA_ROOT / str(case["id"]) / "editing_source.mp4"
        ref_png = case_dir / "editing_ref.png"
        duration_s = float(spec.get("video_duration_s", 2.0))
        fps = int(case.get("fps", 24))
        _write_synthetic_source_mp4(source_mp4, duration_s=duration_s, fps=fps)
        _write_synthetic_portrait(ref_png, variant, width=480, height=720)
        return {
            "media_dir": str(VIDU_S3_MEDIA_ROOT),
            "video_path": str(source_mp4),
            "reference_image_paths": [str(ref_png)],
        }
    raise ValueError(f"Unsupported vidu_s3_media mode: {mode!r}")


def write_vllm_omni_deploy_yaml(case: dict[str, Any], fw_cfg: dict[str, Any], port: int) -> tuple[str, str]:
    """Serialize a vLLM-Omni deploy_config dict to a YAML file and return (yaml_path, media_dir)."""
    deploy_cfg = fw_cfg.get("vllm_omni_deploy_config")
    if not isinstance(deploy_cfg, dict):
        raise ValueError("vllm_omni_deploy_config must be a mapping")
    VIDU_S3_MEDIA_ROOT.mkdir(parents=True, exist_ok=True)
    yaml_path = Path(tempfile.gettempdir()) / f"vllm_omni_deploy_{case['id']}_{port}.yaml"
    try:
        import yaml  # type: ignore

        text = yaml.safe_dump(deploy_cfg, sort_keys=False)
    except ImportError:
        text = json.dumps(deploy_cfg, indent=2) + "\n"
    yaml_path.write_text(text)
    return str(yaml_path), str(VIDU_S3_MEDIA_ROOT)


def build_vllm_omni_realtime_payload(
    case: dict[str, Any],
    media: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct the WebSocket `session.start` JSON message for vLLM-Omni `/v1/realtime/video`."""
    extra = dict(extra or {})
    served_model = extra.pop("served_model_name", None) or case["model"]
    extra_params = dict(extra.pop("extra_params", {}) or {})
    if "image_path" in media:
        extra_params["image_path"] = media["image_path"]
    if "audio_path" in media:
        extra_params["audio_path"] = media["audio_path"]
    if "video_path" in media:
        extra_params["video_path"] = media["video_path"]
    if "reference_image_paths" in media:
        extra_params["reference_image_paths"] = media["reference_image_paths"]

    payload: dict[str, Any] = {
        "type": "session.start",
        "model": served_model,
        "prompt": case["prompt"],
        "fps": int(case.get("fps", 24)),
        "num_frames": int(case.get("num_frames", 49)),
        "width": int(case["width"]),
        "height": int(case["height"]),
        "seed": int(case.get("seed", 42)),
    }
    for k, v in extra.items():
        if v is not None and not str(k).startswith("_"):
            payload[k] = v
    if extra_params:
        payload["extra_params"] = extra_params
    return payload


def _ws_url(base_url: str, path: str = "/v1/realtime/video") -> str:
    base = base_url.rstrip("/")
    if base.startswith("https://"):
        base = "wss://" + base[len("https://") :]
    elif base.startswith("http://"):
        base = "ws://" + base[len("http://") :]
    return base + path


async def _stream_vllm_omni_realtime(
    ws_url: str,
    payload: dict[str, Any],
    timeout_s: float,
) -> tuple[float, float | None, bytes, int]:
    try:
        from websockets.asyncio.client import connect  # type: ignore
    except ImportError:
        from websockets import connect  # type: ignore

    chunks: list[bytes] = []
    first_chunk_s: float | None = None
    done = False

    async def _run() -> tuple[float, float | None, bytes, int]:
        nonlocal first_chunk_s, done
        started = time.perf_counter()
        async with connect(ws_url, max_size=None, compression=None) as ws:
            await ws.send(json.dumps(payload, ensure_ascii=False))
            while True:
                msg = await ws.recv()
                if isinstance(msg, (bytes, bytearray)):
                    if msg:
                        if first_chunk_s is None:
                            first_chunk_s = time.perf_counter() - started
                        chunks.append(bytes(msg))
                    continue
                data = json.loads(msg)
                msg_type = data.get("type")
                if msg_type == "session.done":
                    done = True
                    break
                if msg_type == "error":
                    raise RuntimeError(f"vLLM-Omni /v1/realtime/video error: {data.get('message', data)}")
        total_s = time.perf_counter() - started
        if not done:
            raise RuntimeError("vLLM-Omni /v1/realtime/video closed before session.done")
        return total_s, first_chunk_s, b"".join(chunks), len(chunks)

    return await asyncio.wait_for(_run(), timeout=timeout_s)


def send_vllm_omni_realtime_video(
    base_url: str,
    payload: dict[str, Any],
    timeout_s: float,
    *,
    expect_audio: bool = False,
) -> tuple[float, dict[str, Any], bytes]:
    """Send one `/v1/realtime/video` session and return (total_s, stream_stats, mp4_bytes)."""
    url = _ws_url(base_url, "/v1/realtime/video")
    total_s, first_chunk_s, media_bytes, chunk_count = asyncio.run(
        _stream_vllm_omni_realtime(url, payload, timeout_s)
    )
    if not media_bytes:
        raise RuntimeError("vLLM-Omni /v1/realtime/video returned 0 media bytes")
    fastvideo_client.check_mp4(media_bytes, audio=expect_audio)
    stats = {
        "ttfw_s": round(first_chunk_s, 4) if first_chunk_s is not None else None,
        "chunk_count": chunk_count,
        "bytes": len(media_bytes),
    }
    return total_s, stats, media_bytes
