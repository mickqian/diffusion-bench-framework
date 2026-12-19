"""Cross-framework comparison benchmark for diffusion serving.

Launches servers (SGLang, vLLM-Omni, LightX2V) for each test case, sends a
single request and/or bench_serving traffic, then writes comparison-results.json.

Usage:
    # Full run (requires GPU and installed serving frameworks)
    diffusion-bench-compare

    # Dry-run (config parsing + command preview only)
    diffusion-bench-compare --dry-run

    # Run only specific case(s)
    diffusion-bench-compare --case-ids flux1_dev_t2i_1024

    # Run only specific framework(s)
    diffusion-bench-compare --frameworks sglang

    # Run single-request E2E plus high-pressure throughput
    diffusion-bench-compare --modes single_e2e throughput
"""

import argparse
import base64
import copy
import csv
import io
import itertools
import json
import os
import re
import shlex
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import requests

from diffusion_bench import comfyui_client, fastvideo_client, vidu_s3_client
from diffusion_bench.config_guard import apply_hardware_statuses

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_PATH = Path(__file__).parent / "comparison_configs.json"
INSTALL_SCRIPT = REPO_ROOT / "scripts" / "install_comparison_frameworks.sh"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 30000
HEALTH_TIMEOUT = (
    2400  # seconds (40 min — large checkpoints can need long download/load time)
)
REQUEST_TIMEOUT = 1200  # seconds
KILL_REAP_TIMEOUT_S = 120

# requests' non-streaming path reads a response body in 10 KiB pieces
# (`CONTENT_CHUNK_SIZE`). Against vLLM-Omni's image responses each of those
# reads costs ~134ms, so a 4.2MB reply took 55s of pure client overhead on top
# of a 3.2s generation -- and the harness recorded that 58s as the framework's
# latency. Measured on the same request and server: curl 3.28s, stdlib
# http.client 3.28s, requests default 58.20s, and by read size
# iter_content(10240) 54.93s vs 32 KiB 0.20s vs 256 KiB 0.00s. So drain every
# measured response ourselves with a read size far above the cliff.
#
# This is a fairness fix, not a tuning one: the overhead scales with response
# size, so it penalised whichever framework returned the biggest payload.


# Async generation is measured by polling for completion, so the poll interval
# is a quantum on every video latency: the number recorded is the first tick
# AFTER the work finished, not when it finished.
#
# At the old 1s this was visible in the nightly data. Every sglang video result
# sits at N x (1s + ~4ms of loop overhead) -- the fractional part scales with
# the integer part, which is how you can tell (ltx2.3 at 13/14/16/17s carries
# .055/.066/.078/.086). For long cases that rounding is under 0.5% and harmless,
# but ltx2.3 generates in 13-17s, so a 1s quantum is up to 7% and its nightly
# series bounced between "regressions" and "recoveries" that were mostly the
# boundary being crossed.
#
# 0.2s bounds the error at ~1.5% for that case while costing a few extra status
# GETs. NOTE: video latencies measured after this change read up to one old
# quantum LOWER than earlier published numbers -- the work did not get faster,
# the ruler got finer.
# FastVideo's /v1/videos/sync answers at the last MP4 byte with no poll at all, so a
# polled framework's quantum must be small next to it (2026-10-08: 0.2 s was ~2% of an 11 s case).
POLL_INTERVAL_S = 0.02


# One keep-alive connection for status polls. A fresh connection per 20 ms poll left
# thousands of TIME_WAIT sockets on random ephemeral ports, and the next server to
# bind one of them died on "Address already in use" (2026-10-08: vLLM-Omni on 51160
# and 52180, each started right after an sglang arm).
_POLL_SESSION = requests.Session()


def _raise_for_status(resp: requests.Response) -> None:
    """raise_for_status keeping the server's error body: "400 Bad Request" alone names no cause."""
    try:
        resp.raise_for_status()
    except requests.HTTPError as exc:
        body = " ".join((resp.text or "").split())[:500]
        if not body:
            raise
        raise requests.HTTPError(f"{exc} -- {body}", response=resp) from None


def _poll_get(url: str, deadline: float, timeout: int = 30):
    """GET a job-status URL, tolerating transient failures.

    Long video generations poll for minutes, and the harness used to abort the
    whole measurement on a single slow or refused poll: a wan22 run that had
    already produced a 690s video died on `Read timed out (read timeout=30)`
    during its second request, discarding an eleven-minute measurement because
    one status check was late while the server was busy generating.

    A transient failure is not a result. Keep polling until the caller's overall
    deadline, and only then give up -- a server that is really gone will fail
    every attempt and still hit that deadline.
    """
    last: Exception | None = None
    while time.time() < deadline:
        try:
            resp = _POLL_SESSION.get(url, timeout=timeout)
            _raise_for_status(resp)
            return resp
        except (requests.Timeout, requests.ConnectionError) as exc:
            last = exc
            time.sleep(2)
    raise TimeoutError(
        f"status polling for {url} did not succeed before the deadline"
        + (f" (last error: {type(last).__name__}: {str(last)[:120]})" if last else "")
    )


HTTP_READ_CHUNK = 1 << 18  # 256 KiB


def _drain(resp):
    # What Response.content would do, minus the 10 KiB read size.
    resp._content = b"".join(resp.iter_content(HTTP_READ_CHUNK))
    resp._content_consumed = True
    return resp


def _post_drained(url: str, **kwargs):
    """POST and read the whole body in large reads.

    Returns a normal Response -- `.content`, `.text` and `.json()` work -- with
    the body already materialised, so the caller's timing stops when the last
    byte arrives, as it would with curl.
    """
    return _drain(requests.post(url, stream=True, **kwargs))


def _get_drained(url: str, **kwargs):
    """GET with the body read as `_post_drained` reads it."""
    return _drain(requests.get(url, stream=True, **kwargs))

GPU_CLEAR_WAIT = 15  # seconds between framework runs
LIGHTX2V_SYNC_POLL_S = 0.02
MODE_SINGLE_E2E = "single_e2e"
MODE_THROUGHPUT = "throughput"


def _modes_for_case(case: dict, modes: list[str]) -> list[str]:
    """Throughput is opt-in per case.

    A full-matrix throughput sweep costs hours and repeats the same finding;
    a representative pair (one video, one popular image model) carries it. Cases
    opt in with `"throughput": true` — see configs/benchmark/workloads.json.
    """
    if MODE_THROUGHPUT in modes and not case.get("throughput"):
        return [m for m in modes if m != MODE_THROUGHPUT]
    return modes
DEFAULT_BENCHMARK = {
    # video_num_requests: extra warmups for expensive video cases so a single
    # measured request lands in steady state instead of catching a cold path.
    "warmup": {"num_requests": 2, "num_inference_steps": 3, "video_num_requests": 3},
    # single_e2e is measured as the median of several back-to-back requests
    # (not one isolated request, which can catch a cold/idle stall). Video is
    # expensive, so it repeats fewer times and leans on extra warmup instead.
    "single": {"image_repeats": 5, "video_repeats": 2},
    "throughput": {"num_requests": 4, "max_concurrency": 2},
}
SGLANG_DEFAULT_WARMUP_STEPS = 3
DEFAULT_PROFILE = "default"
DEFAULT_SGLANG_PROFILE = DEFAULT_PROFILE
HARDWARE_PROFILE_ENV = "SGLANG_BENCH_HARDWARE_PROFILE"
SGLANG_EXTRA_SERVE_ARGS_ENV = "DIFFUSION_BENCH_SGLANG_EXTRA_SERVE_ARGS"
HF_CACHE_DIR_ENV = "DIFFUSION_BENCH_HF_CACHE_DIR"
SKIP_FRAMEWORK_INSTALL_ENV = "SGLANG_DIFFUSION_SKIP_FRAMEWORK_INSTALL"
DISABLE_TORCH_COMPILE_ENV = "DIFFUSION_BENCH_DISABLE_TORCH_COMPILE"
# Directory that keeps every MP4 a framework answers as bytes (vLLM-Omni, FastVideo), written
# after the clock stops, so an encode audit can read x264's options from the stream.
KEEP_VIDEO_DIR_ENV = "DIFFUSION_BENCH_KEEP_VIDEO_DIR"
# A venv whose pip-installed sglang serves instead of the harness's own, with no source tree on PYTHONPATH.
SGLANG_VENV_ENV = "DIFFUSION_BENCH_SGLANG_VENV"
# Sweeps only: measure the first N entries of a prompt set; the result says so.
PROMPT_SET_LIMIT_ENV = "DIFFUSION_BENCH_PROMPT_SET_LIMIT"
VLLM_DISABLE_TORCH_COMPILE_ARGS = [
    "--enforce-eager",
    "--compilation-config",
    '{"mode":0}',
]
# LightX2V reads `use_compile`; it has no `compile` or `compile_shapes` key.
LIGHTX2V_DISABLE_TORCH_COMPILE_CONFIG = {"use_compile": False}


@dataclass(frozen=True)
class LatencyBreakdown:
    client_s: float
    server_s: float | None = None


# Frameworks that need separate installation (conflict with sglang's deps)
INSTALLABLE_FRAMEWORKS = {"vllm-omni", "lightx2v", "trtllm-visual", "comfyui", "fastvideo"}
FRAMEWORK_ORDER = ["sglang", "vllm-omni", "lightx2v", "trtllm-visual", "comfyui", "fastvideo"]

# Frameworks served through the generic, config-driven HTTP path (no bespoke
# command builder / request sender). A framework opts in by declaring an
# `http_server` block in its per-case config; its launch command and request
# shape come entirely from config so new OpenAI-compatible backends can be
# added without editing this file. `trtllm-visual` (TensorRT-LLM VisualGen via
# `trtllm-serve`) is the first such framework.
GENERIC_HTTP_FRAMEWORKS = {"trtllm-visual"}

# Frameworks whose pipelines REQUIRE torch.compile to run correctly, so the
# cache-free `TORCH_COMPILE_DISABLE=1` policy must not be applied to them.
# (Empty by default.) TensorRT-LLM VisualGen used to belong here — it crashed in
# eager mode with a layer_norm "expected scalar type Float but found BFloat16"
# error — but scripts/patches/apply_trtllm_visual_patches.py (applied at install)
# fixes that, so trtllm-visual now honors the global compile flag uniformly and
# can be benchmarked both compile-on and compile-off. See
# scripts/run_trtllm_visual_h200.md.
REQUIRES_TORCH_COMPILE: set[str] = set()
SGLANG_PROFILE_RUNTIME_KEYS = {
    "serve_args",
    "num_gpus",
    "extra_env",
    "benchmark",
    "model",
    "model_path",
}
FRAMEWORK_PROFILE_RUNTIME_KEYS = SGLANG_PROFILE_RUNTIME_KEYS | {
    "lightx2v_config",
    "server_bin",
    "use_omni_arg",
    "required_help_args",
    "http_server",
    "http_request",
    "comfyui",
    "visual_gen_args",
    "request_extra",
    "vllm_omni_deploy_config",
    "realtime_video",
}

# Downloaded reference images keyed by URL; per-request variant files keyed by
# (URL, input variant).
_cached_ref_images: dict[str, bytes] = {}
_cached_ref_image_paths: dict[tuple[str, int], str] = {}


def _truthy_env(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


def _torch_compile_disabled() -> bool:
    return _truthy_env(DISABLE_TORCH_COMPILE_ENV, default=True)


def _benchmark_env() -> dict[str, str]:
    return {"TORCH_COMPILE_DISABLE": "1"} if _torch_compile_disabled() else {}


def _apply_benchmark_env(env: dict[str, str]) -> dict[str, str]:
    if _torch_compile_disabled():
        env["TORCH_COMPILE_DISABLE"] = "1"
    else:
        env.pop("TORCH_COMPILE_DISABLE", None)
    return env


def _vllm_torch_compile_args() -> list[str]:
    return VLLM_DISABLE_TORCH_COMPILE_ARGS if _torch_compile_disabled() else []


def _lightx2v_torch_compile_config() -> dict:
    # compile OFF -> force it off. compile ON ("no precision loss, best perf"
    # mode) -> request torch.compile; the caller applies this with setdefault
    # so a profile's lightx2v_config may still opt a specific model out
    # (use_compile:false) if that model's compile path breaks.
    if _torch_compile_disabled():
        return dict(LIGHTX2V_DISABLE_TORCH_COMPILE_CONFIG)
    return {"use_compile": True}


# ---------------------------------------------------------------------------
# Server lifecycle — command builders
# ---------------------------------------------------------------------------


def _sglang_venv() -> Path | None:
    value = os.environ.get(SGLANG_VENV_ENV, "").strip()
    return Path(value) if value else None


def _build_sglang_cmd(case: dict, fw_cfg: dict, port: int) -> list[str]:
    model_path = _server_model_path(case, fw_cfg)
    num_gpus = fw_cfg.get("num_gpus", case["num_gpus"])
    venv = _sglang_venv()
    cmd = [
        str(venv / "bin" / "sglang") if venv else "sglang",
        "serve",
        "--model-path",
        model_path,
        "--port",
        str(port),
        "--host",
        DEFAULT_HOST,
        # Force the native SGLang pipeline so we never silently benchmark the
        # vanilla-diffusers fallback (which happens under --backend auto when
        # model_index.json can't be resolved -- e.g. gated FLUX 403s, or
        # HF_HUB_OFFLINE). With sglang backend the server fails loudly instead,
        # keeping the comparison apples-to-apples. A profile's serve_args may
        # still append --backend to override this (argparse takes the last).
        "--backend",
        "sglang",
    ]
    if num_gpus > 1:
        cmd += ["--num-gpus", str(num_gpus)]
    if fw_cfg.get("serve_args", "").strip():
        cmd += fw_cfg["serve_args"].strip().split()
    if os.environ.get(SGLANG_EXTRA_SERVE_ARGS_ENV, "").strip():
        cmd += shlex.split(os.environ[SGLANG_EXTRA_SERVE_ARGS_ENV])
    if "--warmup" in cmd and "--warmup-steps" not in cmd:
        cmd += ["--warmup-steps", str(SGLANG_DEFAULT_WARMUP_STEPS)]
    return cmd


def _build_vllm_cmd(case: dict, fw_cfg: dict, port: int) -> list[str]:
    model_path = _server_model_path(case, fw_cfg)
    num_gpus = fw_cfg.get("num_gpus", case["num_gpus"])
    cmd = [
        fw_cfg.get("server_bin") or os.environ.get("VLLM_OMNI_SERVER_BIN", "vllm"),
        "serve",
        model_path,
        "--port",
        str(port),
        "--host",
        DEFAULT_HOST,
    ]
    if fw_cfg.get("use_omni_arg", True):
        cmd.append("--omni")
    if fw_cfg.get("vllm_omni_deploy_config"):
        deploy_yaml, media_dir = vidu_s3_client.write_vllm_omni_deploy_yaml(case, fw_cfg, port)
        cmd += ["--deploy-config", deploy_yaml, "--allowed-local-media-path", media_dir]
    if fw_cfg.get("serve_args", "").strip():
        cmd += fw_cfg["serve_args"].strip().split()
    # vLLM-Omni's --usp/--ring are its Ulysses/ring degrees. Missing them here
    # added TP2 on top of `--usp 2`, and a "2-GPU" cell ran on four (2026-10-10).
    parallel_args = {
        "--tensor-parallel-size",
        "--num-gpus",
        "--cfg-parallel-size",
        "--ulysses-degree",
        "--ring-degree",
        "--usp",
        "--ring",
        "--vae-patch-parallel-size",
    }
    has_parallel_arg = any(
        arg in parallel_args or any(arg.startswith(f"{name}=") for name in parallel_args)
        for arg in cmd
    )
    if num_gpus > 1 and not has_parallel_arg:
        cmd += ["--tensor-parallel-size", str(num_gpus)]
    cmd += _vllm_torch_compile_args()
    return cmd


def _resolve_hf_model_path(
    model_id: str, *, required: bool = False, allow_patterns: list[str] | None = None
) -> str:
    """Resolve a HuggingFace model ID to a local cache path, or return as-is.

    `allow_patterns` fetches only the files a framework reads: MiniMax-H3 ships
    two checkpoint layouts side by side (464 GiB), of which LightX2V reads one.
    """
    if os.path.isdir(model_id):
        return model_id
    try:
        from huggingface_hub import snapshot_download

        cache_dir = os.environ.get(HF_CACHE_DIR_ENV) or None
        path = snapshot_download(model_id, cache_dir=cache_dir, allow_patterns=allow_patterns)
        print(f"  Resolved {model_id} -> {path}")
        return path
    except Exception as exc:
        if required:
            raise RuntimeError(
                f"Failed to resolve HuggingFace model '{model_id}' to a local path. "
                f"Set {HF_CACHE_DIR_ENV} or HF_HOME to a filesystem with enough space."
            ) from exc
        return model_id


def _hf_file_ref(value: str) -> tuple[str, str] | None:
    parts = value.split("/")
    if len(parts) < 3 or parts[0] in ("", ".", ".."):
        return None
    return "/".join(parts[:2]), "/".join(parts[2:])


def _resolve_lightx2v_ckpt_path(value: str, model_path: str, model_id: str) -> str:
    if not value or os.path.isabs(value) or not os.path.isdir(model_path):
        return value
    prefix = model_id.rstrip("/") + "/"
    if value.startswith(prefix):
        relative = value[len(prefix) :]
        return str(Path(model_path) / relative)
    hf_ref = _hf_file_ref(value)
    if hf_ref is not None:
        repo_id, relative = hf_ref
        return str(Path(_resolve_hf_model_path(repo_id, required=True)) / relative)
    relative = value
    return str(Path(model_path) / relative)


def _set_first_present(cfg: dict, target: str, source: dict, *keys: str) -> None:
    if target in cfg:
        return
    for key in keys:
        if key in source:
            cfg[target] = source[key]
            return


def _merge_ltx2_single_file_metadata(cfg: dict) -> None:
    ckpt = cfg.get("dit_original_ckpt") or cfg.get("dit_quantized_ckpt")
    if not ckpt or not Path(ckpt).is_file():
        return

    from safetensors import safe_open

    with safe_open(str(ckpt), framework="numpy") as f:
        raw_config = (f.metadata() or {}).get("config")
    if not raw_config:
        return

    metadata = json.loads(raw_config)
    transformer = metadata.get("transformer", {})
    if not isinstance(transformer, dict):
        return

    cfg.setdefault("transformer", transformer)
    for key in (
        "attention_head_dim",
        "audio_attention_head_dim",
        "audio_cross_attention_dim",
        "audio_num_attention_heads",
        "caption_channels",
        "cross_attention_dim",
        "in_channels",
        "norm_elementwise_affine",
        "norm_eps",
        "num_attention_heads",
        "num_layers",
        "out_channels",
        "qk_norm",
        "timestep_scale_multiplier",
    ):
        _set_first_present(cfg, key, transformer, key)
    # The checkpoint's own "rope_type" metadata describes the model's rope
    # *layout* (e.g. "split"), a different axis from lightx2v's ROPE_REGISTER
    # key (which computation backend to use, e.g. "torch_real_rope"). Passing
    # the checkpoint value straight through raises KeyError: 'split' since no
    # such backend is registered -- leave it unset so lightx2v picks its own
    # default backend for the `layout=` it's given elsewhere.

    _set_first_present(cfg, "audio_pos_embed_max_pos", transformer, "audio_pos_embed_max_pos")
    if "audio_pos_embed_max_pos" not in cfg:
        audio_pos = transformer.get("audio_positional_embedding_max_pos")
        if isinstance(audio_pos, list) and audio_pos:
            cfg["audio_pos_embed_max_pos"] = audio_pos[0]
    _set_first_present(
        cfg,
        "cross_attn_timestep_scale_multiplier",
        transformer,
        "cross_attn_timestep_scale_multiplier",
        "av_ca_timestep_scale_multiplier",
    )
    _set_first_present(cfg, "rope_theta", transformer, "rope_theta", "positional_embedding_theta")
    if "pos_embed_max_pos" not in cfg:
        pos = transformer.get("positional_embedding_max_pos")
        if isinstance(pos, list) and pos:
            cfg["pos_embed_max_pos"] = pos[0]
    if "rope_double_precision" not in cfg:
        cfg["rope_double_precision"] = transformer.get("frequencies_precision") == "float64"

    audio = metadata.get("audio_vae", {})
    preprocessing = audio.get("preprocessing", {}) if isinstance(audio, dict) else {}
    audio_pre = preprocessing.get("audio", {}) if isinstance(preprocessing, dict) else {}
    stft_pre = preprocessing.get("stft", {}) if isinstance(preprocessing, dict) else {}
    _set_first_present(cfg, "audio_sampling_rate", audio_pre, "sampling_rate")
    _set_first_present(cfg, "audio_hop_length", stft_pre, "hop_length")

    cfg.setdefault("audio_scale_factor", 4)
    cfg.setdefault("base_height", 2048)
    cfg.setdefault("base_width", 2048)
    cfg.setdefault("causal_offset", 1)
    cfg.setdefault("patch_size", 1)
    cfg.setdefault("patch_size_t", 1)
    cfg.setdefault("audio_patch_size", 1)
    cfg.setdefault("audio_patch_size_t", 1)
    cfg.setdefault("vae_scale_factors", [8, 32, 32])


def _write_lightx2v_config(
    case: dict, fw_cfg: dict, model_path: str, server_model_id: str
) -> str:
    """Write a minimal LightX2V config JSON and return its path."""
    cfg = {
        "infer_steps": case.get("num_inference_steps", 50),
        "seed": case.get("seed", 42),
    }
    if "guidance_scale" in case:
        cfg["guidance_scale"] = case["guidance_scale"]
    if (
        str(fw_cfg.get("model_cls", "")).startswith("wan")
        and "guidance_scale" in case
    ):
        cfg["sample_guide_scale"] = (
            [case["guidance_scale"], case["guidance_scale_2"]]
            if "guidance_scale_2" in case
            else case["guidance_scale"]
        )
    if "num_frames" in case:
        cfg["target_video_length"] = case["num_frames"]
    if "fps" in case:
        cfg["fps"] = case["fps"]
    if "height" in case:
        cfg["height"] = case["height"]
        cfg["target_height"] = case["height"]
    if "width" in case:
        cfg["width"] = case["width"]
        cfg["target_width"] = case["width"]
    cfg.update(fw_cfg.get("lightx2v_config", {}))
    if cfg.get("dit_original_ckpt"):
        cfg["dit_original_ckpt"] = _resolve_lightx2v_ckpt_path(
            str(cfg["dit_original_ckpt"]),
            model_path,
            server_model_id,
        )
    if fw_cfg.get("model_cls") == "ltx2":
        _merge_ltx2_single_file_metadata(cfg)
    if _torch_compile_disabled():
        cfg.update(LIGHTX2V_DISABLE_TORCH_COMPILE_CONFIG)
    else:
        # best lossless perf: torch.compile on by default; a profile's
        # lightx2v_config may set use_compile:false to opt a model out if it breaks.
        cfg.setdefault("use_compile", True)

    # LightX2V #1725 rejects request fields at the top level of --config_json
    # and requires them under `request_defaults`.
    request_defaults = dict(cfg.pop("request_defaults", {}) or {})
    for key in (
        "seed",
        "resolution",
        "aspect_ratio",
        "num_frames",
        "size",
        "prompt",
        "negative_prompt",
        "save_result_path",
        "image_path",
        "video_path",
        "audio_path",
        "last_frame_path",
        "i2i_denoise_strength",
        "draft_steps",
        "resample_source_video",
        "resample_start_step",
    ):
        if key in cfg:
            request_defaults.setdefault(key, cfg.pop(key))
    if request_defaults:
        cfg["request_defaults"] = request_defaults

    config_path = os.path.join(
        tempfile.gettempdir(), f"lightx2v_config_{case['id']}.json"
    )
    with open(config_path, "w") as f:
        json.dump(cfg, f)
    return config_path


def _build_lightx2v_cmd(case: dict, fw_cfg: dict, port: int) -> list[str]:
    """Build LightX2V server launch command.

    Single GPU:  python -m lightx2v.server --model_path ... --model_cls ... --task ... --port ...
    Multi GPU:   torchrun --nproc_per_node=N -m lightx2v.server ...

    LightX2V requires a local model path and a config JSON with infer params.
    MiniMax-H3 has no startup task: its serve_args pick the weights
    (--model-variant fl2av|ref2av) and each request names its task.
    """
    model_cls = fw_cfg["model_cls"]
    num_gpus = fw_cfg.get("num_gpus", case["num_gpus"])
    model_path = _server_model_path(case, fw_cfg)
    if not fw_cfg.get("_skip_model_path_resolution"):
        model_path = _resolve_hf_model_path(
            model_path, required=True, allow_patterns=fw_cfg.get("model_allow_patterns")
        )
    config_path = _write_lightx2v_config(
        case, fw_cfg, model_path, _server_model_path(case, fw_cfg)
    )

    server_args = ["--model_path", model_path, "--model_cls", model_cls]
    if "lightx2v_task" in fw_cfg:
        server_args += ["--task", fw_cfg["lightx2v_task"]]
    server_args += [
        "--config_json",
        config_path,
        "--host",
        DEFAULT_HOST,
        "--port",
        str(port),
    ]
    if fw_cfg.get("serve_args", "").strip():
        server_args += fw_cfg["serve_args"].strip().split()

    if num_gpus > 1:
        cmd = [
            "torchrun",
            f"--nproc_per_node={num_gpus}",
            "-m",
            "lightx2v.server",
        ] + server_args
    else:
        cmd = ["python3", "-m", "lightx2v.server"] + server_args

    return cmd


HF_URI_PREFIX = "hf://"


def _resolve_hf_uri(value: str) -> str:
    """`hf://<org>/<repo>/<path>`: a file is downloaded, a folder snapshotted; the local path."""
    from huggingface_hub import hf_hub_download, snapshot_download

    org, repo, *rest = value[len(HF_URI_PREFIX) :].split("/")
    repo_id, path = f"{org}/{repo}", "/".join(rest)
    if not path:
        return snapshot_download(repo_id=repo_id)
    if os.path.splitext(path)[1]:
        return hf_hub_download(repo_id=repo_id, filename=path)
    return os.path.join(snapshot_download(repo_id=repo_id, allow_patterns=[f"{path}/*"]), path)


def _resolve_hf_uris(value):
    """`value` with every `hf://` string inside it resolved (see `_resolve_hf_uri`)."""
    if isinstance(value, str):
        return _resolve_hf_uri(value) if value.startswith(HF_URI_PREFIX) else value
    if isinstance(value, dict):
        return {key: _resolve_hf_uris(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_hf_uris(item) for item in value]
    return value


def _server_model_path(case: dict, fw_cfg: dict) -> str:
    return _resolve_hf_uris(os.path.expandvars(str(fw_cfg.get("model_path") or case["model"])))


def _build_generic_http_cmd(case: dict, fw_cfg: dict, port: int) -> list[str]:
    """Build the launch command for a generic config-driven HTTP framework.

    The command is described entirely by the framework's ``http_server`` block
    so new OpenAI-compatible backends need no bespoke builder. Schema::

        "http_server": {
          "bin": "trtllm-serve",                # executable (env vars expanded)
          "args_template": ["{model}", "--host", "{host}", "--port", "{port}"],
          "tp_flag": "--tp_size",               # appended as [flag, num_gpus] when num_gpus > 1
          "health_path": "/health"              # consumed by wait_for_health via case lookup
        }

    Placeholders ``{model}``, ``{host}``, ``{port}`` and ``{num_gpus}`` are
    substituted. ``serve_args`` (case/profile) are appended verbatim, matching
    the other builders.
    """
    server = fw_cfg.get("http_server") or {}
    bin_name = os.path.expandvars(str(server.get("bin") or fw_cfg.get("server_bin") or "")).strip()
    if not bin_name:
        raise ValueError(
            "generic HTTP framework requires an 'http_server.bin' (or 'server_bin') entry"
        )
    model_path = _server_model_path(case, fw_cfg)
    num_gpus = fw_cfg.get("num_gpus", case["num_gpus"])
    subst = {
        "model": model_path,
        "host": DEFAULT_HOST,
        "port": str(port),
        "num_gpus": str(num_gpus),
    }

    def _render(token: str) -> str:
        return os.path.expandvars(str(token)).format(**subst)

    args_template = server.get("args_template") or [
        "{model}",
        "--host",
        "{host}",
        "--port",
        "{port}",
    ]
    cmd = [bin_name] + [_render(token) for token in args_template]

    if fw_cfg.get("visual_gen_args"):
        cmd += [server.get("config_flag", "--visual_gen_args"), _write_visual_gen_args(case, fw_cfg, port)]

    tp_flag = server.get("tp_flag")
    if num_gpus > 1 and tp_flag:
        has_tp = any(arg == tp_flag or arg.startswith(f"{tp_flag}=") for arg in cmd)
        if not has_tp:
            cmd += [tp_flag, str(num_gpus)]

    if fw_cfg.get("vllm_omni_deploy_config"):
        deploy_yaml, media_dir = vidu_s3_client.write_vllm_omni_deploy_yaml(case, fw_cfg, port)
        cmd += ["--deploy-config", deploy_yaml, "--allowed-local-media-path", media_dir]
    if fw_cfg.get("serve_args", "").strip():
        cmd += fw_cfg["serve_args"].strip().split()
    return cmd


def _write_visual_gen_args(case: dict, fw_cfg: dict, port: int) -> str:
    """The profile's `visual_gen_args` as the YAML file trtllm-serve reads (JSON is valid YAML)."""
    root = Path(tempfile.gettempdir()) / "diffusion-bench-trtllm"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{case['id']}-{port}.yaml"
    path.write_text(json.dumps(_resolve_hf_uris(fw_cfg["visual_gen_args"]), indent=2) + "\n")
    return str(path)


COMFYUI_WORKSPACE_ENV = "DIFFUSION_BENCH_COMFYUI_WORKSPACE"


def _comfyui_workspace(case: dict) -> Path:
    root = os.environ.get(COMFYUI_WORKSPACE_ENV) or os.path.join(
        tempfile.gettempdir(), "diffusion-bench-comfyui"
    )
    return Path(root) / case["id"]


COMFYUI_DEQUANT_FP8_PREFIX = "dequant-fp8:"
# A sharded BF16 folder (e.g. a transformers text encoder) needs only the merge.
COMFYUI_MERGE_PREFIX = "merge:"


def _dequantized_fp8_checkpoint(spec: str) -> str:
    """`repo:folder`'s safetensors shards as one BF16 file, cached by revision.

    FP8 weights are dequantized exactly as sglang's weight-only FP8 linears do
    (`weight.to(bf16) * weight_scale.to(bf16)` per row), so ComfyUI runs the same
    weights in BF16: its own loader runs FP8 checkpoints as W8A8 on sm90+, a lossy
    class. Other tensors pass through unchanged.
    """
    import torch
    from huggingface_hub import constants, snapshot_download
    from safetensors.torch import load_file, save_file

    repo, _, folder = spec.partition(":")
    snapshot = Path(snapshot_download(repo_id=repo, allow_patterns=[f"{folder}/*.safetensors"]))
    out = (
        Path(constants.HF_HUB_CACHE).parent
        / "diffusion-bench-derived"
        / f"{repo.replace('/', '--')}--{folder}--{snapshot.name}.bf16.safetensors"
    )
    if out.exists():
        return str(out)
    tensors = {}
    for shard in sorted((snapshot / folder).glob("*.safetensors")):
        tensors.update(load_file(shard))
    dequantized = {}
    for key, tensor in tensors.items():
        if key.endswith(".weight_scale"):
            continue
        if tensor.dtype == torch.float8_e4m3fn:
            scale = tensors[f"{key}_scale"].to(torch.bfloat16)
            tensor = tensor.to(torch.bfloat16) * (scale.unsqueeze(1) if scale.ndim == 1 else scale)
        dequantized[key] = tensor
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    save_file(dequantized, str(tmp))
    os.replace(tmp, out)
    return str(out)


def _resolve_comfyui_model(source: str) -> str:
    """`repo:path` names a file in a Hugging Face repo; `dequant-fp8:repo:folder`
    that folder's FP8 weights dequantized to BF16, `merge:repo:folder` its shards
    as one file; anything else is a local path."""
    for prefix in (COMFYUI_DEQUANT_FP8_PREFIX, COMFYUI_MERGE_PREFIX):
        if source.startswith(prefix):
            return _dequantized_fp8_checkpoint(source[len(prefix) :])
    if os.path.isabs(source):
        if not os.path.exists(source):
            raise FileNotFoundError(f"ComfyUI model file {source} does not exist")
        return source
    repo, _, filename = source.partition(":")
    if not filename:
        raise ValueError(f"ComfyUI model source {source!r} is neither a path nor repo:path")
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo, filename=filename)


def _prepare_comfyui_workspace(case: dict, fw_cfg: dict) -> None:
    """Lay out the one case's models, directories and paths file ComfyUI starts against.

    Each case gets its own model tree of symlinks because the checkpoints do not
    have unique names: FLUX.1, Z-Image and FLUX.2 all ship a `vae/ae.safetensors`.
    Reference images are written per request, by `_write_comfyui_reference`.
    """
    spec = fw_cfg["comfyui"]
    workspace = _comfyui_workspace(case)
    models_dir = workspace / "models"
    if models_dir.exists():
        shutil.rmtree(models_dir)  # symlinks only; the targets are untouched
    for rel, source in spec["models"].items():
        target = models_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(_resolve_comfyui_model(source))
    for sub in ("input", "output"):
        (workspace / sub).mkdir(parents=True, exist_ok=True)
    folders = sorted({Path(rel).parts[0] for rel in spec["models"]})
    lines = ["diffusion_bench:", f"  base_path: {models_dir}", "  is_default: true"]
    lines += [f"  {folder}: {folder}" for folder in folders]
    (workspace / "extra_model_paths.yaml").write_text("\n".join(lines) + "\n")


def _write_comfyui_reference(case: dict, config: dict) -> None:
    """Put this request's reference image where its graph loads it from."""
    spec = case["_comfyui"]
    # MiniMax-H3 Ref2VA takes its reference through request extras, not the
    # harness's reference_image field, so the spec can ask for the image too.
    if not (case.get("reference_image") or spec.get("reference_image")):
        return
    target = _comfyui_workspace(case) / "input" / comfyui_client.reference_name(case["input_variant"])
    shutil.copyfile(_get_ref_image_path(config, case), target)


def _prepared_reference(data: bytes, case: dict) -> bytes:
    """The reference at the size the case's reference pipeline encodes it, for every framework.

    MiniMax-H3 Ref2VA resizes an image reference to a 2048px short edge, upscaling if needed,
    LANCZOS, each side to the nearest multiple of 32 (diffusers' `reference_image_short_edge`,
    sglang's reference_encoding.py). ComfyUI never upscales and vLLM-Omni stopped on 2026-09-28
    (#8253), so a small test image reached them at ~8x fewer reference tokens; resized here, every
    framework encodes the same pixels.
    """
    short_edge = case.get("reference_short_edge")
    if not short_edge:
        return data
    from PIL import Image

    multiple = int(case.get("reference_multiple", 1))
    with Image.open(io.BytesIO(data)) as image:
        image = image.convert("RGB")
        scale = int(short_edge) / min(image.size)
        size = tuple(max(multiple, round(side * scale / multiple) * multiple) for side in image.size)
        resized = image.resize(size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    resized.save(buffer, format="PNG")
    return buffer.getvalue()


def _build_comfyui_cmd(case: dict, fw_cfg: dict, port: int) -> list[str]:
    workspace = _comfyui_workspace(case)
    main_py = _framework_venv_path("comfyui") / "ComfyUI" / "main.py"
    cmd = [
        "python3",
        str(main_py),
        "--listen",
        DEFAULT_HOST,
        "--port",
        str(port),
        "--disable-auto-launch",
        "--extra-model-paths-config",
        str(workspace / "extra_model_paths.yaml"),
        "--input-directory",
        str(workspace / "input"),
        "--output-directory",
        str(workspace / "output"),
    ]
    if fw_cfg.get("vllm_omni_deploy_config"):
        deploy_yaml, media_dir = vidu_s3_client.write_vllm_omni_deploy_yaml(case, fw_cfg, port)
        cmd += ["--deploy-config", deploy_yaml, "--allowed-local-media-path", media_dir]
    if fw_cfg.get("serve_args", "").strip():
        cmd += fw_cfg["serve_args"].strip().split()
    return cmd


def _fastvideo_workspace(case: dict) -> Path:
    return Path(tempfile.gettempdir()) / "diffusion-bench-fastvideo" / case["id"]


def _build_fastvideo_cmd(case: dict, fw_cfg: dict, port: int) -> list[str]:
    """`fastvideo serve` on a stub config, every setting a dotted override (see fastvideo_client)."""
    workspace = _fastvideo_workspace(case)
    workspace.mkdir(parents=True, exist_ok=True)
    stub = workspace / "serve.json"
    stub.write_text(json.dumps(fastvideo_client.SERVE_STUB))
    serve_args = fw_cfg.get("serve_args", "").strip().split()
    owned = sorted(set(fastvideo_client.serve_overrides(serve_args)) & set(fastvideo_client.HARNESS_KEYS))
    if owned:
        raise ValueError(f"{case['id']}: fastvideo serve_args set {owned}, which the harness passes itself")
    cmd = [
        "fastvideo",
        "serve",
        "--config",
        str(stub),
        "--generator.model_path",
        _server_model_path(case, fw_cfg),
        "--generator.engine.num_gpus",
        str(fw_cfg.get("num_gpus", case["num_gpus"])),
        "--server.host",
        DEFAULT_HOST,
        "--server.port",
        str(port),
        "--server.output_dir",
        str(workspace / "outputs"),
        *serve_args,
    ]
    if _torch_compile_disabled():
        cmd += fastvideo_client.COMPILE_OFF_ARGS
    return cmd


def _visible_gpus_env(env: dict[str, str], num_gpus: int) -> dict[str, str]:
    """Expose only the first `num_gpus` of the GPUs this process can see.

    Every framework gets exactly its cell's GPU count, so a command that asks for
    more fails at startup instead of quietly using them: vLLM-Omni's
    `--usp 2 --tensor-parallel-size 2` ran a "2-GPU" cell on four GPUs of a 4-GPU
    pod (GB300, 2026-10-10). ComfyUI has no GPU-count flag at all.
    """
    visible = env.get("CUDA_VISIBLE_DEVICES")
    ids = [x for x in visible.split(",") if x.strip()] if visible else [str(i) for i in range(num_gpus)]
    if len(ids) < num_gpus:
        raise RuntimeError(f"case needs {num_gpus} GPU(s) but only {ids} are visible")
    env = dict(env)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(ids[:num_gpus])
    return env


def build_server_cmd(framework: str, case: dict, fw_cfg: dict, port: int) -> list[str]:
    builders = {
        "sglang": _build_sglang_cmd,
        "vllm-omni": _build_vllm_cmd,
        "lightx2v": _build_lightx2v_cmd,
        "comfyui": _build_comfyui_cmd,
        "fastvideo": _build_fastvideo_cmd,
    }
    builder = builders.get(framework)
    if builder is None:
        if framework in GENERIC_HTTP_FRAMEWORKS or fw_cfg.get("http_server"):
            return _build_generic_http_cmd(case, fw_cfg, port)
        raise ValueError(f"Unknown framework: {framework}")
    return builder(case, fw_cfg, port)


def _explicit_sglang_profile(profile: str | None) -> str | None:
    return (
        profile
        or os.environ.get("SGLANG_BENCH_SGLANG_PROFILE")
        or os.environ.get("SGLANG_BENCH_PROFILE")
    )


def _explicit_framework_profile(framework: str, sglang_profile: str | None) -> str | None:
    if framework == "sglang":
        return _explicit_sglang_profile(sglang_profile)
    env_key = f"DIFFUSION_BENCH_{framework.upper().replace('-', '_')}_PROFILE"
    return os.environ.get(env_key) or os.environ.get("DIFFUSION_BENCH_FRAMEWORK_PROFILE")


def _requested_sglang_profile(profile: str | None) -> str:
    return _explicit_sglang_profile(profile) or "auto"


def _requested_framework_profile(framework: str, sglang_profile: str | None) -> str:
    return _explicit_framework_profile(framework, sglang_profile) or "auto"


HARDWARE_PROFILE_TOKENS = (
    "gb300",
    "gb200",
    "b300",
    "b200",
    "h200",
    "h100",
    "a100",
    "l40",
    "l4",
    "rtxpro6000",
    "rtx5090",
    "rtx4090",
    "rtx3090",
    "mi355x",
    "mi350x",
    "mi325x",
    "mi300x",
)
# One left-to-right scan in which a token claims its span; the tuple lists each
# token before any token it contains. `gb300` contains `b300`, so a substring test
# made a GB300 box select B300-only profiles and a B300 box select `gb300-*` ones.
# MIRRORED by config_guard.hardware_tokens.
_HARDWARE_TOKEN_RE = re.compile(
    "|".join(token.replace("rtx", "rtx ?") for token in HARDWARE_PROFILE_TOKENS)
)


def _hardware_tokens(text: str) -> set[str]:
    return {
        match.group(0).replace(" ", "")
        for match in _HARDWARE_TOKEN_RE.finditer(text.lower())
    }


def _hardware_profile_candidates(hardware_metadata: dict | None) -> list[str]:
    metadata = hardware_metadata or {}
    values = [
        metadata.get("hardware_profile_override"),
        os.environ.get(HARDWARE_PROFILE_ENV),
        metadata.get("gpu_config"),
        metadata.get("runner_labels"),
        *(metadata.get("gpus") or []),
    ]
    found = _hardware_tokens(" ".join(str(value) for value in values if value))
    return [token for token in HARDWARE_PROFILE_TOKENS if token in found]


def _profile_hardware_values(profile_cfg: dict) -> list[str]:
    hardware = (
        profile_cfg.get("hardware")
        or profile_cfg.get("hardware_profile")
        or profile_cfg.get("hardware_profiles")
    )
    if not hardware:
        return []
    if isinstance(hardware, str):
        values = [hardware]
    elif isinstance(hardware, list):
        values = hardware
    else:
        values = []
    return [str(value).lower() for value in values]


def _profile_matches_hardware(
    profile_name: str, profile_cfg: dict, candidates: list[str]
) -> bool:
    if not candidates:
        return False
    values = [profile_name, *_profile_hardware_values(profile_cfg)]
    return any(
        candidate in _hardware_tokens(value) for candidate in candidates for value in values
    )


def _select_command_profile(
    framework: str,
    profiles: dict,
    explicit_profile: str | None,
    hardware_metadata: dict | None,
) -> tuple[str | None, str, list[str]]:
    candidates = _hardware_profile_candidates(hardware_metadata)
    if explicit_profile:
        if explicit_profile not in profiles:
            available = ", ".join(sorted(profiles))
            raise ValueError(
                f"Unknown {framework} command profile '{explicit_profile}'. "
                f"Available profiles: {available}"
            )
        return explicit_profile, "explicit", candidates

    hardware_matches = [
        profile_name
        for profile_name, profile_cfg in profiles.items()
        if profile_name != DEFAULT_PROFILE
        and _profile_matches_hardware(profile_name, profile_cfg, candidates)
    ]
    if hardware_matches:
        if len(hardware_matches) > 1:
            print(
                f"  WARNING: {framework}: {len(hardware_matches)} profiles match "
                f"hardware {candidates}: {hardware_matches} — dict order selects "
                f"{hardware_matches[0]!r}. Edit THAT profile (see "
                f"configs/benchmark/SELECTED.md) or remove the ambiguity."
            )
        return hardware_matches[0], "hardware", candidates

    if DEFAULT_PROFILE in profiles:
        return DEFAULT_PROFILE, "default", candidates
    if profiles:
        return next(iter(profiles)), "first", candidates
    return None, "inline", candidates


def _resolve_framework_config(
    framework: str,
    fw_cfg: dict,
    sglang_profile: str | None = None,
    hardware_metadata: dict | None = None,
) -> dict:
    resolved = {
        key: value
        for key, value in fw_cfg.items()
        if key not in ("command_profiles", "_benchmark_metadata")
    }
    profiles = fw_cfg.get("command_profiles") or {}
    profile_name = None
    profile_cfg = {}
    profile_source = "inline"
    hardware_candidates: list[str] = []
    if profiles:
        profile_name, profile_source, hardware_candidates = _select_command_profile(
            framework,
            profiles,
            _explicit_framework_profile(framework, sglang_profile),
            hardware_metadata,
        )
        profile_cfg = profiles[profile_name]
        runtime_cfg = {
            key: value
            for key, value in profile_cfg.items()
            if key in FRAMEWORK_PROFILE_RUNTIME_KEYS
        }
        resolved = _merge_nested(resolved, runtime_cfg)

    metadata = {
        "profile": profile_name,
        "profile_request": _requested_framework_profile(framework, sglang_profile),
        "profile_source": profile_source,
        "framework_ref": profile_cfg.get("framework_ref"),
        "hardware": profile_cfg.get("hardware"),
        "hardware_candidates": hardware_candidates,
        "description": profile_cfg.get("description"),
        "notes": profile_cfg.get("notes"),
        "install_specs": profile_cfg.get("install_specs") or fw_cfg.get("install_specs"),
        "server_bin": resolved.get("server_bin"),
        "use_omni_arg": resolved.get("use_omni_arg"),
        "required_help_args": resolved.get("required_help_args"),
        "serve_args": resolved.get("serve_args", ""),
        "num_gpus": resolved.get("num_gpus"),
        "extra_env_keys": sorted((resolved.get("extra_env") or {}).keys()),
        "request_extra": resolved.get("request_extra"),
        # Rows measured before 2026-09-30 lack this: every request repeated one
        # prompt and reference image, which sglang's conditioning cache answered.
        "request_inputs": REQUEST_INPUTS,
    }
    if framework == "sglang":
        metadata.update(
            {
                "sglang_profile": profile_name,
                "sglang_profile_request": _requested_sglang_profile(sglang_profile),
                "sglang_profile_source": profile_source,
                "sglang_ref": profile_cfg.get("sglang_ref"),
            }
        )
    if "lightx2v_config" in resolved:
        metadata["lightx2v_config_keys"] = sorted(resolved["lightx2v_config"])
    if "comfyui" in resolved:
        # A ComfyUI row is defined by its graph and the files it loads, not by
        # the case's model id, so both go into the published row.
        metadata["comfyui_workflow"] = resolved["comfyui"].get("workflow")
        metadata["comfyui_models"] = resolved["comfyui"].get("models")
        metadata["comfyui_params"] = resolved["comfyui"].get("params")
        metadata["comfyui_compile"] = bool(resolved["comfyui"].get("compile"))
    resolved["_benchmark_metadata"] = metadata
    return resolved


# ---------------------------------------------------------------------------
# Server lifecycle — health check & cleanup
# ---------------------------------------------------------------------------

# Health check endpoints per framework
HEALTH_ENDPOINTS = {
    "sglang": "/health",
    "vllm-omni": "/health",
    "lightx2v": "/v1/service/status",
    "comfyui": comfyui_client.HEALTH_PATH,
    # Served only after the model loads: uvicorn binds once FastVideo's startup returns.
    "fastvideo": fastvideo_client.HEALTH_PATH,
}


# sglang moves to another port when the requested one is taken (unless
# --strict-ports), so the client polls a port nobody serves until the health
# timeout: 40 minutes for a FastH3 arm on 4xH200 (2026-10-11).
_PORT_MOVED_RE = re.compile(r"Port (\d+) was unavailable, using port (\d+) instead")


def _moved_http_port(line: str, port: int) -> str | None:
    """The startup error for a server log line that moves the HTTP port, else None."""
    m = _PORT_MOVED_RE.search(line)
    if m is None or int(m.group(1)) != port:
        return None  # an internal (scheduler/master) port may move freely
    return f"server could not bind port {port} and listens on {m.group(2)} instead"


def wait_for_health(
    base_url: str,
    framework: str = "sglang",
    timeout: int = HEALTH_TIMEOUT,
    proc: subprocess.Popen | None = None,
    health_path: str | None = None,
    startup_errors: list[str] | None = None,
) -> None:
    """Poll health endpoint until 200, then verify model is loaded.

    ``health_path`` lets a generic, config-driven framework override the probe
    path (from its ``http_server.health_path``); otherwise the per-framework
    default is used, falling back to ``/health`` for OpenAI-compatible servers.
    ``startup_errors`` is filled from the server log; the first entry fails the
    wait at once.
    """
    endpoint = health_path or HEALTH_ENDPOINTS.get(framework, "/health")
    health_url = f"{base_url}{endpoint}"
    print(f"  Waiting for server at {health_url} ...")
    start = time.time()
    while True:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(
                f"{framework} server exited before health check passed "
                f"(exit {proc.returncode})"
            )
        if startup_errors:
            raise RuntimeError(f"{framework} {startup_errors[0]}")
        try:
            resp = requests.get(health_url, timeout=2)
            if resp.status_code == 200:
                break
        except requests.exceptions.RequestException:
            pass
        if time.time() - start > timeout:
            raise TimeoutError(
                f"Server at {health_url} did not start within {timeout}s"
            )
        time.sleep(2)

    # For SGLang, /health can return 200 before model routes are registered.
    # Poll /v1/models to confirm the model is fully loaded.
    if framework == "sglang":
        models_url = f"{base_url}/v1/models"
        while True:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(
                    f"{framework} server exited before model routes were ready "
                    f"(exit {proc.returncode})"
                )
            try:
                resp = requests.get(models_url, timeout=5)
                if resp.status_code == 200:
                    break
            except requests.exceptions.RequestException:
                pass
            if time.time() - start > timeout:
                raise TimeoutError(f"Model at {models_url} not ready within {timeout}s")
            time.sleep(2)

    elapsed = time.time() - start
    print(f"  Server ready in {elapsed:.1f}s")


def kill_server(proc: subprocess.Popen) -> None:
    """Kill the server process group."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        # A multi-rank server with offload pins tens of GiB of host memory per
        # rank, and unpinning it at exit outlasts a short reap; the cell has
        # already been measured, so a slow reap must not fail it.
        try:
            proc.wait(timeout=KILL_REAP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            print(
                f"  WARNING: server pid {proc.pid} not reaped {KILL_REAP_TIMEOUT_S}s "
                "after SIGKILL; continuing",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Per-request conditioning inputs
# ---------------------------------------------------------------------------

# sglang answers a prompt or reference image it has already encoded from an
# exact, content-hashed conditioning cache, so repeating one request times that
# cache while the competitors, which have none, run their encoders. Every
# request a server sees therefore carries its own prompt tag and reference
# patch; sampling params, seed and negative prompt stay the case's.
REQUEST_INPUTS = "distinct-per-request"
# Two-digit tags: a server sees <= 17 requests by default, 45 with the largest scripted throughput (32).
MAX_REQUEST_INPUTS = 100
# Side of the grey square each tag digit is drawn as, at level 8 + 24 * digit (#41689's).
REF_PATCH_PX = 8


# Where a case puts the negative prompts it sends: top level and shared or per-framework
# request extras (any depth); ComfyUI's are in its workflow params (see _tagged_negatives).
NEGATIVE_PROMPT_SOURCES = ("negative_prompt", "request_extra", "framework_request_extra")


def _input_tag(text: str, index: int) -> str:
    return f"{text} (take {index:02d})"


def _tag_negative_prompts(node, index: int):
    """`node` with every non-blank `negative_prompt` string in it tagged like the prompt.

    A blank negative stays blank: tagging it would add tokens, i.e. work.
    """
    if isinstance(node, dict):
        return {
            key: _input_tag(value, index)
            if key == "negative_prompt" and isinstance(value, str) and value.strip()
            else _tag_negative_prompts(value, index)
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [_tag_negative_prompts(value, index) for value in node]
    return node


def _tagged_negatives(case: dict, index: int) -> dict:
    """The entries of `case` that hold the negative prompts it sends, each one tagged."""
    tagged = _tag_negative_prompts({key: case[key] for key in NEGATIVE_PROMPT_SOURCES if key in case}, index)
    spec = case.get("_comfyui")
    if spec and spec.get("params"):
        # the params only: the workflow graph's inputs are {{placeholders}}
        tagged["_comfyui"] = {**spec, "params": _tag_negative_prompts(spec["params"], index)}
    return tagged


def _request_case(case: dict, index: int) -> dict:
    """`case` as request `index` to its server: same params, its own conditioning inputs.

    The prompt and every negative prompt the request sends carry the tag, so no
    encoder output is reusable across requests (sglang caches negatives by content).
    Fixed-width digits keep the token count, and so every shape, the same across
    requests (T5 varies by a token, but FLUX pads it to 512).
    """
    if not 0 <= index < MAX_REQUEST_INPUTS:
        raise ValueError(
            f"{case['id']}: request {index} to one server, but two-digit input tags "
            f"cover {MAX_REQUEST_INPUTS}; widen the tag rather than repeat an input"
        )
    return {**case, **_tagged_negatives(case, index), "prompt": _input_tag(case["prompt"], index), "input_variant": index}


# A case field holding a fixed workload (InferenceX VideoGenX's): one warmup entry, then
# one measured request per entry, each {id, prompt, seed}, plus where the set came from.
PROMPT_SET_FIELD = "prompt_set"


def _prompt_set_request(case: dict, entry: dict) -> dict:
    """`case` as the request for one prompt-set entry: that entry's prompt and seed, untagged.

    The set's prompts are distinct already, and its servers run with their
    conditioning caches off (the profiles' flags), as VideoGenX runs them.
    """
    return {**case, "prompt": entry["prompt"], "seed": entry["seed"]}


def _mark_reference(image, variant: int):
    """A copy of `image` carrying `variant` as grey squares at its centre, one per tag digit.

    The centre, because Cosmos3 I2V resizes and then center-crops, which cuts a
    corner away; each square spans several pixels after the servers' resizes.
    """
    marked = image.copy()
    cx, cy = marked.width // 2, marked.height // 2
    for column, digit in enumerate(divmod(variant, 10)):
        level = 8 + 24 * digit
        fill = tuple(255 if band == "A" else level for band in marked.getbands())
        left = cx + (column - 1) * REF_PATCH_PX
        marked.paste(fill, (left, cy - REF_PATCH_PX // 2, left + REF_PATCH_PX, cy + REF_PATCH_PX // 2))
    return marked


def _ref_image_variant(data: bytes, variant: int) -> bytes:
    """The reference image as request `variant` sends it: marked, lossless, same size and mode."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        marked = _mark_reference(image, variant)
        # EXIF orientation and the ICC profile can change what a loader decodes
        keep = {key: image.info[key] for key in ("exif", "icc_profile") if key in image.info}
    buffer = io.BytesIO()
    marked.save(buffer, format="PNG", **keep)
    return buffer.getvalue()


def _reference_image_url(config: dict, case: dict | None = None) -> str:
    if case and case.get("reference_image_url"):
        return str(case["reference_image_url"])
    return str(config.get("test_image_url", ""))


def _download_ref_image(config: dict, case: dict) -> bytes:
    """Download and cache a case-specific or shared test reference image."""
    url = _reference_image_url(config, case)
    if not url:
        raise RuntimeError("No test_image_url in config for image-conditioned case")
    if url in _cached_ref_images:
        return _cached_ref_images[url]
    print(f"  Downloading reference image from {url} ...")
    resp = requests.get(url, timeout=60)
    _raise_for_status(resp)
    _cached_ref_images[url] = resp.content
    return _cached_ref_images[url]


def _get_ref_image_path(config: dict, case: dict) -> str:
    """This request's reference image, written once to a temp file."""
    key = (_reference_image_url(config, case), case.get("reference_short_edge"), case["input_variant"])
    cached_path = _cached_ref_image_paths.get(key)
    if cached_path and os.path.exists(cached_path):
        return cached_path
    data = _ref_image_variant(_prepared_reference(_download_ref_image(config, case), case), case["input_variant"])
    fd, path = tempfile.mkstemp(suffix=".png")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    _cached_ref_image_paths[key] = path
    return path


def _get_ref_image_bytes(config: dict, case: dict) -> bytes:
    """This request's reference image."""
    return Path(_get_ref_image_path(config, case)).read_bytes()


def _get_ref_image_b64(config: dict, case: dict) -> str:
    """This request's reference image as base64."""
    return base64.b64encode(_get_ref_image_bytes(config, case)).decode("utf-8")


def _deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


REF_IMAGE_TOKEN = "__TEST_IMAGE_URL__"


def _substitute_ref_image(node, uri: str):
    """Replace REF_IMAGE_TOKEN anywhere inside a request-extra tree.

    Some models take their reference image in a model-specific shape rather
    than the harness's common image field -- MiniMax-H3 Ref2VA wants it as a
    conditions[] entry with role=reference -- so the case declares the shape
    and marks where the request's reference image belongs.
    """
    if isinstance(node, dict):
        return {k: _substitute_ref_image(v, uri) for k, v in node.items()}
    if isinstance(node, list):
        return [_substitute_ref_image(v, uri) for v in node]
    if node == REF_IMAGE_TOKEN:
        return uri
    return node


def _without_comments(extras: dict) -> dict:
    """A request-extras dict minus its `_`-prefixed keys: cases record why a field is set as `_note`."""
    return {key: value for key, value in (extras or {}).items() if not key.startswith("_")}


def _request_extra(case: dict, framework: str, config: dict | None = None) -> dict:
    extras = copy.deepcopy(_without_comments(case.get("request_extra", {})))
    framework_extras = _without_comments((case.get("framework_request_extra") or {}).get(framework, {}))
    merged = _deep_merge(extras, framework_extras)
    if REF_IMAGE_TOKEN in json.dumps(merged):
        if not _reference_image_url(config or {}, case):
            raise RuntimeError(
                f"{case['id']}: request extras use {REF_IMAGE_TOKEN} but no test_image_url is configured"
            )
        # Inline, like the multipart uploads: the request carries its own copy
        # instead of a URL the server downloads inside the measured window.
        uri = "data:image/png;base64," + _get_ref_image_b64(config or {}, case)
        merged = _substitute_ref_image(merged, uri)
    return merged


def _case_with_profile_request_extra(case: dict, framework: str, fw_cfg: dict) -> dict:
    """`case` with the selected profile's `request_extra` laid over that framework's request extras.

    A feature a framework takes per request (vLLM-Omni's `extra_params.preencode_mp4`) can then be an A/B arm or a
    hardware-specific selection like any serve argument.
    """
    extra = _without_comments(fw_cfg.get("request_extra") or {})
    if not extra:
        return case
    merged = copy.deepcopy(case)
    per_framework = merged.setdefault("framework_request_extra", {})
    per_framework[framework] = _deep_merge(per_framework.get(framework) or {}, extra)
    return merged


def _form_value(value: object) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _update_form_data(data: dict, values: dict) -> None:
    for key, value in values.items():
        data[key] = _form_value(value)


# ---------------------------------------------------------------------------
# Request helpers — SGLang (OpenAI-compatible)
# ---------------------------------------------------------------------------


# Every image cell answers the same lossless format. sglang answers JPEG q75 when a
# request names none (choose_output_image_ext), except for models whose default is
# PNG; vLLM-Omni, TRT-LLM, LightX2V's sync endpoint and ComfyUI's SaveImage answer
# PNG. The field that asks for it, per framework (LightX2V and ComfyUI have none).
IMAGE_TASKS = ("text-to-image", "image-edit", "image-to-image")
IMAGE_OUTPUT_FORMAT = "png"
IMAGE_FORMAT_FIELD = {"sglang": "output_format", "vllm-omni": "output_format", "trtllm-visual": "format"}


def _build_sglang_payload(case: dict, config: dict | None = None) -> dict:
    """Build common SGLang request payload."""
    payload = {
        "model": case["model"],
        "prompt": case["prompt"],
        "size": f"{case['width']}x{case['height']}",
        "n": 1,
        "response_format": "b64_json",
    }
    if case["task"] in IMAGE_TASKS:
        payload[IMAGE_FORMAT_FIELD["sglang"]] = IMAGE_OUTPUT_FORMAT
    for key in (
        "num_inference_steps",
        "guidance_scale",
        "guidance_scale_2",
        "true_cfg_scale",
        "seed",
        "num_frames",
        "fps",
        "negative_prompt",
    ):
        if key in case:
            payload[key] = case[key]
    payload.update(_request_extra(case, "sglang", config))
    if case.get("vidu_s3_media"):
        media = vidu_s3_client.ensure_vidu_s3_media(case)
        if "image_path" in media:
            payload["input_reference"] = media["image_path"]
        if "audio_path" in media:
            payload["audio_path"] = media["audio_path"]
        if "video_path" in media:
            payload["video_path"] = media["video_path"]
        if "reference_image_paths" in media:
            payload["reference_images"] = list(media["reference_image_paths"])
        for k in [k for k, v in payload.items() if v is None]:
            payload.pop(k, None)
    return payload


def _read_perf_dump(perf_dump_path: str, timeout: float = 10.0) -> float | None:
    """Read total_duration_ms from a perf dump JSON written by the server.

    The server writes the file asynchronously after the HTTP response,
    so we poll briefly.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with open(perf_dump_path) as f:
                data = json.load(f)
            total_ms = data.get("total_duration_ms")
            if total_ms is not None:
                return total_ms / 1000.0
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        time.sleep(0.5)
    return None


def _stage_breakdown(dump: dict, client_s: float, poll_interval_s: float | None) -> dict:
    """Itemize one instrumented request: its stages, and the tail no stage covers.

    The dump's stages stop before the output is saved/encoded, so save, transport
    and any poll quantum all land in client_s - sum(stages). Empty when the dump
    has no stages: a zero sum would publish the whole latency as tail.
    """
    stages = {s["name"]: s["duration_ms"] / 1000.0 for s in dump.get("steps") or []}
    if not stages:
        return {}
    stage_sum = sum(stages.values())
    tail = client_s - stage_sum
    breakdown = {
        "diagnostic_stages_s": {name: round(s, 3) for name, s in stages.items()},
        "diagnostic_stage_sum_s": round(stage_sum, 3),
        "diagnostic_client_latency_s": round(client_s, 3),
        "unattributed_tail_s": round(tail, 3),
        "unattributed_tail_frac": round(tail / client_s, 3),
    }
    if poll_interval_s is not None:
        breakdown["poll_interval_s"] = poll_interval_s
    return breakdown


def _require_video_track(data: bytes, source: str) -> None:
    """Fail a reply that is not an MP4 with a video track: its clock timed no video."""
    try:
        tracks = fastvideo_client.mp4_handler_types(data)
    except (ValueError, struct.error):
        tracks = set()
    if "vide" not in tracks:
        raise RuntimeError(
            f"{source} answered {len(data)} bytes "
            f"without an MP4 video track (tracks: {sorted(tracks) or 'none'})"
        )


def _prompt_set_video_reply(base_url: str, job_id: str, status: dict, case: dict) -> float | None:
    """For a prompt-set request, read the finished MP4 before the clock stops; return the job's own time.

    VideoGenX times submit to the last byte of /content. Other cases stop at the
    `completed` status, as they always have, and get None.
    """
    if PROMPT_SET_FIELD not in case:
        return None
    resp = _get_drained(f"{base_url}/v1/videos/{job_id}/content", timeout=REQUEST_TIMEOUT)
    _raise_for_status(resp)
    _require_video_track(resp.content, "sglang /v1/videos/<id>/content")
    return status.get("inference_time_s")


def send_image_request_sglang(
    base_url: str, case: dict, config: dict | None = None, perf_dump_path: str | None = None
) -> LatencyBreakdown:
    """Send a single T2I request via SGLang's /v1/images/generations."""
    payload = _build_sglang_payload(case, config)
    if perf_dump_path:
        payload["perf_dump_path"] = perf_dump_path

    start = time.time()
    resp = _post_drained(
        f"{base_url}/v1/images/generations",
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )
    client_latency = time.time() - start
    _raise_for_status(resp)
    data = resp.json()
    if "data" not in data or len(data["data"]) == 0:
        raise RuntimeError(f"Image request returned no data: {data}")

    if perf_dump_path:
        server_latency = _read_perf_dump(perf_dump_path)
        if server_latency is not None:
            print(
                f"  Image generated in {server_latency:.2f}s (server-side), "
                f"client={client_latency:.2f}s"
            )
            return LatencyBreakdown(client_s=client_latency, server_s=server_latency)
    print(f"  Image generated in {client_latency:.2f}s")
    return LatencyBreakdown(client_s=client_latency)


def send_video_request_sglang(
    base_url: str, case: dict, config: dict | None = None, perf_dump_path: str | None = None
) -> LatencyBreakdown:
    """Send a single T2V request via SGLang's /v1/videos (async)."""
    payload = _build_sglang_payload(case, config)
    if perf_dump_path:
        payload["perf_dump_path"] = perf_dump_path

    start = time.time()

    # Submit job
    resp = _post_drained(
        f"{base_url}/v1/videos",
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )
    _raise_for_status(resp)
    job = resp.json()
    job_id = job.get("id")
    if not job_id:
        raise RuntimeError(f"Video submit returned no job id: {job}")

    # Poll for completion
    poll_url = f"{base_url}/v1/videos/{job_id}"
    while True:
        time.sleep(POLL_INTERVAL_S)
        poll_resp = _poll_get(poll_url, start + REQUEST_TIMEOUT)
        _raise_for_status(poll_resp)
        poll_data = poll_resp.json()
        status = poll_data.get("status")
        if status == "completed":
            break
        elif status == "failed":
            raise RuntimeError(f"Video generation failed: {poll_data}")
        if time.time() - start > REQUEST_TIMEOUT:
            raise TimeoutError(f"Video generation timed out after {REQUEST_TIMEOUT}s")

    server_s = _prompt_set_video_reply(base_url, job_id, poll_data, case)
    if case.get("vidu_s3_media") and server_s is None:
        content_resp = _get_drained(f"{base_url}/v1/videos/{job_id}/content", timeout=REQUEST_TIMEOUT)
        _raise_for_status(content_resp)
        expect_audio = bool((case.get("vidu_s3_media") or {}).get("expect_audio"))
        fastvideo_client.check_mp4(content_resp.content, audio=expect_audio)
        _keep_video_reply("sglang", case, content_resp.content)
    client_latency = time.time() - start

    if server_s is not None:
        print(f"  Video generated in {client_latency:.2f}s (server-side {server_s:.2f}s)")
        return LatencyBreakdown(client_s=client_latency, server_s=server_s)
    if perf_dump_path:
        server_latency = _read_perf_dump(perf_dump_path)
        if server_latency is not None:
            print(
                f"  Video generated in {server_latency:.2f}s (server-side), "
                f"client={client_latency:.2f}s"
            )
            return LatencyBreakdown(client_s=client_latency, server_s=server_latency)
    print(f"  Video generated in {client_latency:.2f}s")
    return LatencyBreakdown(client_s=client_latency)


def send_image_conditioned_request_sglang(
    base_url: str, case: dict, config: dict, perf_dump_path: str | None = None
) -> LatencyBreakdown:
    """Send an image-conditioned request (edit/I2V/TI2V) via SGLang multipart API."""
    task = case["task"]
    ref_bytes = _get_ref_image_bytes(config, case)

    # Build multipart form — field name depends on endpoint:
    # image edits use "image", video (I2V/TI2V) uses "input_reference"
    if task in ("image-to-video", "text-image-to-video"):
        file_field = "input_reference"
    else:
        file_field = "image"
    files = {file_field: ("ref.png", io.BytesIO(ref_bytes), "image/png")}
    data = {
        "model": case["model"],
        "prompt": case["prompt"],
        "size": f"{case['width']}x{case['height']}",
        "n": "1",
        "response_format": "b64_json",
    }
    for key in (
        "num_inference_steps",
        "guidance_scale",
        "guidance_scale_2",
        "true_cfg_scale",
        "seed",
        "num_frames",
        "fps",
        "negative_prompt",
    ):
        if key in case:
            data[key] = str(case[key])
    if perf_dump_path:
        data["perf_dump_path"] = perf_dump_path
    if task in IMAGE_TASKS:
        data[IMAGE_FORMAT_FIELD["sglang"]] = IMAGE_OUTPUT_FORMAT
    _update_form_data(data, _request_extra(case, "sglang"))
    # Choose endpoint based on task
    if task in ("image-edit", "image-to-image"):
        endpoint = "/v1/images/edits"
    elif task in ("image-to-video", "text-image-to-video"):
        endpoint = "/v1/videos"
    else:
        endpoint = "/v1/images/generations"

    start = time.time()
    resp = _post_drained(
        f"{base_url}{endpoint}",
        files=files,
        data=data,
        timeout=REQUEST_TIMEOUT,
    )

    # For video endpoints, need to poll
    server_s = None
    if task in ("image-to-video", "text-image-to-video"):
        _raise_for_status(resp)
        job = resp.json()
        job_id = job.get("id")
        if not job_id:
            raise RuntimeError(f"Video submit returned no job id: {job}")
        poll_url = f"{base_url}/v1/videos/{job_id}"
        while True:
            time.sleep(POLL_INTERVAL_S)
            poll_resp = _poll_get(poll_url, start + REQUEST_TIMEOUT)
            _raise_for_status(poll_resp)
            poll_data = poll_resp.json()
            status = poll_data.get("status")
            if status == "completed":
                break
            elif status == "failed":
                raise RuntimeError(f"Video generation failed: {poll_data}")
            if time.time() - start > REQUEST_TIMEOUT:
                raise TimeoutError(f"Timed out after {REQUEST_TIMEOUT}s")
        server_s = _prompt_set_video_reply(base_url, job_id, poll_data, case)
    else:
        _raise_for_status(resp)

    client_latency = time.time() - start

    if server_s is not None:
        print(f"  Generated in {client_latency:.2f}s (sglang, image-conditioned; server-side {server_s:.2f}s)")
        return LatencyBreakdown(client_s=client_latency, server_s=server_s)
    if perf_dump_path:
        server_latency = _read_perf_dump(perf_dump_path)
        if server_latency is not None:
            print(
                f"  Generated in {server_latency:.2f}s (server-side), "
                f"client={client_latency:.2f}s"
            )
            return LatencyBreakdown(client_s=client_latency, server_s=server_latency)
    print(f"  Generated in {client_latency:.2f}s (sglang, image-conditioned)")
    return LatencyBreakdown(client_s=client_latency)


# ---------------------------------------------------------------------------
# Request helpers — vLLM-Omni
# ---------------------------------------------------------------------------


def send_request_vllm_omni(base_url: str, case: dict, config: dict) -> LatencyBreakdown:
    """Send request via vLLM-Omni's OpenAI-compatible diffusion endpoints."""
    task = case["task"]
    fw_entry = (case.get("frameworks") or {}).get("vllm-omni") or {}
    if case.get("vidu_s3_media") or fw_entry.get("realtime_video"):
        media = vidu_s3_client.ensure_vidu_s3_media(case)
        extra = _request_extra(case, "vllm-omni", config)
        payload = vidu_s3_client.build_vllm_omni_realtime_payload(case, media, extra)
        expect_audio = bool((case.get("vidu_s3_media") or {}).get("expect_audio"))
        latency, stats, media_bytes = vidu_s3_client.send_vllm_omni_realtime_video(
            base_url, payload, REQUEST_TIMEOUT, expect_audio=expect_audio
        )
        _keep_video_reply("vllm-omni", case, media_bytes)
        print(
            f"  Generated in {latency:.2f}s (vllm-omni realtime; "
            f"ttfw={stats.get('ttfw_s')}s, chunks={stats.get('chunk_count')}, bytes={stats.get('bytes')})"
        )
        return LatencyBreakdown(client_s=latency)
    if task in ("text-to-video", "image-to-video", "text-image-to-video"):
        data = {
            "prompt": case["prompt"],
            "size": f"{case['width']}x{case['height']}",
            "width": str(case["width"]),
            "height": str(case["height"]),
        }
        for key in (
            "num_inference_steps",
            "guidance_scale",
            "guidance_scale_2",
            "seed",
            "num_frames",
            "fps",
            "negative_prompt",
        ):
            if key in case:
                data[key] = str(case[key])
        _update_form_data(data, _request_extra(case, "vllm-omni"))
        fw_entry = (case.get("frameworks") or {}).get("vllm-omni") or {}
        # LTX applies a top-level guidance_scale to BOTH video and audio CFG, after extra_params.
        for key in fw_entry.get("request_omit_keys", ()):
            data.pop(key, None)
        # A case may condition on a reference image without setting the
        # top-level `reference_image`: for sglang, ref2va is selected by a
        # `conditions[]` entry, and setting `reference_image` would reroute
        # sglang to its image-conditioned path entirely. So the framework entry
        # opts in separately -- otherwise vLLM-Omni receives no reference and
        # answers `ref2va requires at least one image or video reference`,
        # which reads like an unsupported case rather than a missing argument.
        files = None
        if case.get("reference_image") or fw_entry.get("reference_image"):
            files = {
                "input_reference": (
                    "ref.png",
                    io.BytesIO(_get_ref_image_bytes(config, case)),
                    "image/png",
                )
            }

        # Omni's /v1/videos/sync (documented for benchmarks) awaits the generation and
        # returns the MP4 bytes: no poll quantum and no poll traffic into the API
        # process, which also hosts Omni's inline stage client.
        start = time.time()
        resp = _post_drained(
            f"{base_url}/v1/videos/sync",
            data=data,
            files=files,
            timeout=REQUEST_TIMEOUT,
        )
        _raise_for_status(resp)
        latency = time.time() - start
        _require_video_track(resp.content, "vLLM-Omni /v1/videos/sync")
        _keep_video_reply("vllm-omni", case, resp.content)
        print(f"  Generated in {latency:.2f}s (vllm-omni)")
        # the sync endpoint's own generation time, recorded per request of a prompt set
        server_s = None
        if PROMPT_SET_FIELD in case and "X-Inference-Time-S" in resp.headers:
            server_s = float(resp.headers["X-Inference-Time-S"])
        return LatencyBreakdown(client_s=latency, server_s=server_s)

    if task == "text-to-image":
        payload = _build_sglang_payload(case, config)
        payload.update(_request_extra(case, "vllm-omni", config))
        start = time.time()
        resp = _post_drained(
            f"{base_url}/v1/images/generations",
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )
        latency = time.time() - start
        _raise_for_status(resp)
        return LatencyBreakdown(client_s=latency)
    if task in ("image-edit", "image-to-image"):
        files = {
            "image": ("ref.png", io.BytesIO(_get_ref_image_bytes(config, case)), "image/png")
        }
        data = {
            "model": case["model"],
            "prompt": case["prompt"],
            "size": f"{case['width']}x{case['height']}",
            "n": "1",
            "response_format": "b64_json",
        }
        for key in (
            "num_inference_steps",
            "guidance_scale",
            "true_cfg_scale",
            "seed",
            "negative_prompt",
        ):
            if key in case:
                data[key] = str(case[key])
        data[IMAGE_FORMAT_FIELD["vllm-omni"]] = IMAGE_OUTPUT_FORMAT
        _update_form_data(data, _request_extra(case, "vllm-omni"))
        start = time.time()
        resp = _post_drained(
            f"{base_url}/v1/images/edits",
            files=files,
            data=data,
            timeout=REQUEST_TIMEOUT,
        )
        latency = time.time() - start
        _raise_for_status(resp)
        return LatencyBreakdown(client_s=latency)

    extra_body = {
        "height": case["height"],
        "width": case["width"],
        "num_inference_steps": case.get("num_inference_steps", 50),
        "guidance_scale": case.get("guidance_scale", 4.0),
        "seed": case.get("seed", 42),
    }
    if "num_frames" in case:
        extra_body["num_frames"] = case["num_frames"]
    if "fps" in case:
        extra_body["fps"] = case["fps"]
    if "negative_prompt" in case:
        extra_body["negative_prompt"] = case["negative_prompt"]
    if "guidance_scale_2" in case:
        extra_body["guidance_scale_2"] = case["guidance_scale_2"]
    if "true_cfg_scale" in case:
        extra_body["true_cfg_scale"] = case["true_cfg_scale"]

    # Build message content (text or text+image)
    content: list[dict] | str = case["prompt"]
    if case.get("reference_image"):
        ref_b64 = _get_ref_image_b64(config, case)
        content = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{ref_b64}"},
            },
            {"type": "text", "text": case["prompt"]},
        ]

    payload = {
        "model": case["model"],
        "messages": [{"role": "user", "content": content}],
        "extra_body": extra_body,
    }

    start = time.time()
    resp = _post_drained(
        f"{base_url}/v1/chat/completions",
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )
    latency = time.time() - start
    _raise_for_status(resp)
    data = resp.json()
    choices = data.get("choices", [])
    if not choices:
        raise RuntimeError(f"vLLM-Omni request returned no choices: {data}")
    print(f"  Generated in {latency:.2f}s (vllm-omni)")
    return LatencyBreakdown(client_s=latency)


# ---------------------------------------------------------------------------
# Request helpers — LightX2V
# ---------------------------------------------------------------------------


# LightX2V's task API rejects unknown fields (`BaseTaskRequest` is
# `extra="forbid"`), so a request carrying a field it has since dropped fails
# whole with a 422 and no usable detail — which is how every lightx2v cell went
# red on the first B200 matrix. Sizing/steps/fps/guidance now live ONLY in the
# launch config (see `_write_lightx2v_config`); the request carries prompt,
# seed, size, the reference image and, for a multi-task runner (MiniMax-H3),
# the task.
LIGHTX2V_IMAGE_TASKS = IMAGE_TASKS
# Request tasks whose MP4 muxes the generated audio.
LIGHTX2V_AV_TASKS = ("t2av", "i2av", "l2av", "fl2av", "ref2av")
LIGHTX2V_POLL_INTERVAL_S = POLL_INTERVAL_S  # kept for readability at the call site


def _lightx2v_payload(case: dict, config: dict, is_image: bool) -> dict:
    payload = {
        "prompt": case["prompt"],
        "seed": case.get("seed", 42),
    }
    if "height" in case and "width" in case:
        payload["size"] = [case["height"], case["width"]]
    if not is_image and "num_frames" in case:
        payload["num_frames"] = case["num_frames"]
    if "negative_prompt" in case:
        payload["negative_prompt"] = case["negative_prompt"]
    # This framework's extras only: the shared request_extra carries fields
    # (qwen_image_21's output_format) the schema rejects.
    payload.update(copy.deepcopy(_without_comments((case.get("framework_request_extra") or {}).get("lightx2v", {}))))
    # The vLLM-Omni opt-in: H3 Ref2VA conditions sglang through a conditions[]
    # extra, so the case itself sets no reference_image.
    fw_entry = (case.get("frameworks") or {}).get("lightx2v") or {}
    if case.get("reference_image") or fw_entry.get("reference_image"):
        # Inline, as the other frameworks receive it: a server-local path skipped the
        # upload and decode they pay inside the measured window.
        image = "data:image/png;base64," + _get_ref_image_b64(config, case)
        # MiniMax-H3's ref2av task takes a LIST of reference images (a bare string is a 422
        # since the 2026-11-16 refactor); the other tasks keep one path.
        payload["image_path"] = [image] if fw_entry.get("reference_image_as_list") else image
    return payload


def _mp4_tracks(path: str) -> set[str]:
    """Handler types ('vide', 'soun') of an MP4's tracks."""
    # A track's hdlr box: version/flags and pre_defined (eight zero bytes), then the handler type.
    with open(path, "rb") as f:
        return {kind.decode() for kind in re.findall(rb"hdlr\x00{8}(vide|soun)", f.read())}


def send_request_lightx2v(base_url: str, case: dict, config: dict) -> float:
    """Send request via LightX2V's task API.

    Images go to the synchronous endpoint: one blocking call returning the PNG,
    which is both what the other frameworks are measured on and free of the
    poll interval. Video stays on submit + poll.
    """
    is_image = case["task"] in LIGHTX2V_IMAGE_TASKS
    payload = _lightx2v_payload(case, config, is_image)

    if is_image:
        # No save_result_path: the sync endpoint returns the PNG in the
        # response, so we measure generation rather than a disk write the
        # other frameworks do not do.
        start = time.time()
        resp = _post_drained(
            f"{base_url}/v1/tasks/image/sync",
            json=payload,
            # The sync endpoint polls its own task on a 0.5 s default tick, which
            # quantised every LightX2V image latency to 0.5 s multiples.
            params={"poll_interval_seconds": LIGHTX2V_SYNC_POLL_S},
            timeout=REQUEST_TIMEOUT,
        )
        _raise_for_status(resp)
        latency = time.time() - start
        if not resp.content:
            raise RuntimeError("LightX2V sync image request returned no content")
        print(f"  Generated in {latency:.2f}s (lightx2v)")
        return latency

    payload["save_result_path"] = os.path.join(
        tempfile.gettempdir(),
        f"lightx2v_{case['id']}_{int(time.time() * 1000)}.mp4",
    )
    start = time.time()
    resp = _post_drained(
        f"{base_url}/v1/tasks/video/",
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )
    _raise_for_status(resp)
    task_data = resp.json()
    task_id = task_data.get("task_id")
    if not task_id:
        raise RuntimeError(f"LightX2V submit returned no task_id: {task_data}")

    poll_url = f"{base_url}/v1/tasks/{task_id}/status"
    while True:
        time.sleep(LIGHTX2V_POLL_INTERVAL_S)
        poll_resp = _poll_get(poll_url, start + REQUEST_TIMEOUT)
        _raise_for_status(poll_resp)
        poll_data = poll_resp.json()
        status = (
            poll_data.get("task_status") or poll_data.get("status") or ""
        ).upper()
        if status == "COMPLETED":
            break
        elif status in ("FAILED", "CANCELLED"):
            raise RuntimeError(f"LightX2V task {status}: {poll_data}")
        if time.time() - start > REQUEST_TIMEOUT:
            raise TimeoutError(f"LightX2V task timed out after {REQUEST_TIMEOUT}s")

    latency = time.time() - start
    # Off the clock. LightX2V encodes only when a request names an output path,
    # so the cell compares only if that MP4 exists, with the audio track sglang
    # and vLLM-Omni always mux when the task generates audio.
    saved = poll_data.get("save_result_path")
    tracks = _mp4_tracks(saved) if saved and os.path.isfile(saved) else set()
    expected = {"vide", "soun"} if payload.get("task") in LIGHTX2V_AV_TASKS else {"vide"}
    if not expected <= tracks:
        raise RuntimeError(
            f"LightX2V completed without the output it was asked for: {saved!r} has "
            f"tracks {sorted(tracks)}, expected {sorted(expected)}"
        )
    print(f"  Generated in {latency:.2f}s (lightx2v)")
    return latency


# ---------------------------------------------------------------------------
# Request helpers — generic OpenAI-compatible HTTP frameworks
# ---------------------------------------------------------------------------


def _generic_http_request_spec(case: dict, framework: str) -> dict:
    """Per-task request overrides for a generic HTTP framework.

    Read from the framework's ``http_request`` block, keyed by task. Every
    field is optional; OpenAI-compatible defaults are applied when omitted, so
    a backend with standard endpoints needs no request config at all::

        "http_request": {
          "text-to-image": {"endpoint": "/v1/images/generations"},
          "text-to-video": {"endpoint": "/v1/videos", "mode": "async_poll"}
        }
    """
    fw_block = (case.get("frameworks") or {}).get(framework) or {}
    by_task = fw_block.get("http_request") or {}
    return by_task.get(case["task"]) or {}


def _reshape_generic_fields(fields: dict, spec: dict) -> dict:
    """Move `extra_params_keys` under `extra_params` and drop `omit_keys` (dotted paths allowed).

    For servers that reject unknown top-level fields (TRT-LLM answers 422): the case's
    shared request extras are shaped for sglang, so a framework entry reshapes them here.
    """
    fields = copy.deepcopy(fields)
    moved = {key: fields.pop(key) for key in spec.get("extra_params_keys", []) if key in fields}
    if moved:
        fields["extra_params"] = {**moved, **(fields.get("extra_params") or {})}
    for path in spec.get("omit_keys", []):
        *parents, leaf = path.split(".")
        node = fields
        for part in parents:
            node = node.get(part) if isinstance(node, dict) else None
        if isinstance(node, dict):
            node.pop(leaf, None)
    return fields


def _keep_video_reply(framework: str, case: dict, data: bytes) -> None:
    """Write an MP4 reply into $DIFFUSION_BENCH_KEEP_VIDEO_DIR when set; call after the clock stops."""
    keep_dir = os.environ.get(KEEP_VIDEO_DIR_ENV)
    if not keep_dir:
        return
    os.makedirs(keep_dir, exist_ok=True)
    path = os.path.join(keep_dir, f"{framework}_{case['id']}_{time.time_ns() // 1_000_000}.mp4")
    with open(path, "wb") as f:
        f.write(data)


def _check_generic_video(data: bytes, output: str, framework: str) -> None:
    """Raise unless a sync video reply is the MP4 the case asked for (`mp4`, or `mp4+audio`)."""
    try:
        tracks = fastvideo_client.mp4_handler_types(data)
    except (ValueError, struct.error) as exc:
        raise RuntimeError(f"{framework} answered {len(data)} bytes that do not parse as MP4: {exc}") from exc
    wanted = ["vide", "soun"] if output == "mp4+audio" else ["vide"]
    missing = [kind for kind in wanted if kind not in tracks]
    if missing:
        raise RuntimeError(f"{framework}'s MP4 ({len(data)} bytes) has tracks {tracks or 'none'}; missing {missing}")


GENERIC_VIDEO_TASKS = ("text-to-video", "image-to-video", "text-image-to-video")


def _generic_video_fields(case: dict, config: dict, framework: str, spec: dict) -> dict:
    """A generic HTTP video request's fields: the case's, then its request extras, reshaped by `spec`."""
    fields: dict = {
        "model": case["model"],
        "prompt": case["prompt"],
        "size": f"{case['width']}x{case['height']}",
        "width": case["width"],
        "height": case["height"],
    }
    for key in (
        "num_inference_steps",
        "guidance_scale",
        "guidance_scale_2",
        "seed",
        "num_frames",
        "fps",
        "negative_prompt",
    ):
        if key in case:
            fields[key] = case[key]
    return _reshape_generic_fields(_deep_merge(fields, _request_extra(case, framework, config)), spec)


def _generic_http_json_request(case: dict, config: dict, framework: str) -> dict | None:
    """single_e2e's request when it is one JSON POST answered by the output itself, else None.

    `{"endpoint", "json", "output"}`, `output` naming the MP4 tracks a video reply
    must carry. bench_serving's generic backend sends exactly this.
    """
    spec = _generic_http_request_spec(case, framework)
    task = case["task"]
    if task == "text-to-image":
        payload = _deep_merge(_build_sglang_payload(case, config), _request_extra(case, framework, config))
        # sglang's field is not this server's: TRT-LLM's request schema answers 422 to it
        payload.pop(IMAGE_FORMAT_FIELD["sglang"], None)
        payload[IMAGE_FORMAT_FIELD[framework]] = IMAGE_OUTPUT_FORMAT
        return {
            "endpoint": spec.get("endpoint", "/v1/images/generations"),
            "json": _reshape_generic_fields(payload, spec),
            "output": None,
        }
    if task in GENERIC_VIDEO_TASKS and spec.get("body") == "json" and spec.get("mode") == "sync":
        return {
            "endpoint": spec.get("endpoint", "/v1/videos"),
            "json": _generic_video_fields(case, config, framework, spec),
            "output": spec.get("output"),
        }
    return None


def _check_generic_reply(data: bytes, request: dict, framework: str) -> None:
    """Raise unless the reply to a `_generic_http_json_request` is its output: bytes, and the MP4 tracks named."""
    if not data:
        raise RuntimeError(f"{framework} answered an empty body")
    if request["output"]:
        _check_generic_video(data, request["output"], framework)


def send_request_generic_http(
    base_url: str, case: dict, config: dict, framework: str
) -> float:
    """Send a request to a generic OpenAI-compatible visual-generation server.

    Defaults mirror the OpenAI image/video API (the shape TensorRT-LLM
    VisualGen / ``trtllm-serve`` and vLLM-Omni expose): T2I posts the standard
    image payload to ``/v1/images/generations``; video submits to ``/v1/videos``
    and polls. Endpoints/mode are overridable per task via ``http_request`` so
    other config-driven backends can deviate without code changes.
    """
    request = _generic_http_json_request(case, config, framework)
    if request is not None:
        start = time.time()
        resp = _post_drained(f"{base_url}{request['endpoint']}", json=request["json"], timeout=REQUEST_TIMEOUT)
        latency = time.time() - start
        _raise_for_status(resp)
        _check_generic_reply(resp.content, request, framework)
        print(f"  Generated in {latency:.2f}s ({framework})")
        return latency

    task = case["task"]
    spec = _generic_http_request_spec(case, framework)

    if task in GENERIC_VIDEO_TASKS:
        endpoint = spec.get("endpoint", "/v1/videos")
        fields = _generic_video_fields(case, config, framework, spec)
        start = time.time()
        if spec.get("body") == "json":
            resp = _post_drained(f"{base_url}{endpoint}", json=fields, timeout=REQUEST_TIMEOUT)
        else:
            data: dict = {}
            _update_form_data(data, fields)
            files = None
            if case.get("reference_image"):
                files = {
                    spec.get("reference_field", "input_reference"): (
                        "ref.png",
                        io.BytesIO(_get_ref_image_bytes(config, case)),
                        "image/png",
                    )
                }
            resp = _post_drained(
                f"{base_url}{endpoint}", data=data, files=files, timeout=REQUEST_TIMEOUT
            )
        _raise_for_status(resp)
        if spec.get("mode") == "sync":
            latency = time.time() - start
            if spec.get("output"):
                _check_generic_video(resp.content, spec["output"], framework)
            print(f"  Generated in {latency:.2f}s ({framework})")
            return latency
        job = resp.json()
        job_id = job.get("id")
        if not job_id:
            latency = time.time() - start
            print(f"  Generated in {latency:.2f}s ({framework})")
            return latency
        poll_url = f"{base_url}{endpoint.rstrip('/')}/{job_id}"
        while True:
            time.sleep(POLL_INTERVAL_S)
            poll_resp = _poll_get(poll_url, start + REQUEST_TIMEOUT)
            _raise_for_status(poll_resp)
            poll_data = poll_resp.json()
            status = str(poll_data.get("status") or "").lower()
            if status in ("completed", "succeeded", "success"):
                break
            if status in ("failed", "error", "cancelled", "canceled") or poll_data.get("error"):
                raise RuntimeError(f"{framework} video generation failed: {poll_data}")
            if time.time() - start > REQUEST_TIMEOUT:
                raise TimeoutError(f"{framework} video timed out after {REQUEST_TIMEOUT}s")
        latency = time.time() - start
        print(f"  Generated in {latency:.2f}s ({framework})")
        return latency

    if task in ("image-edit", "image-to-image"):
        endpoint = spec.get("endpoint", "/v1/images/edits")
        files = {
            "image": ("ref.png", io.BytesIO(_get_ref_image_bytes(config, case)), "image/png")
        }
        data = {
            "model": case["model"],
            "prompt": case["prompt"],
            "size": f"{case['width']}x{case['height']}",
            "n": "1",
            "response_format": "b64_json",
        }
        for key in (
            "num_inference_steps",
            "guidance_scale",
            "true_cfg_scale",
            "seed",
            "negative_prompt",
        ):
            if key in case:
                data[key] = str(case[key])
        data[IMAGE_FORMAT_FIELD[framework]] = IMAGE_OUTPUT_FORMAT
        _update_form_data(data, _request_extra(case, framework))
        start = time.time()
        resp = _post_drained(
            f"{base_url}{endpoint}", files=files, data=data, timeout=REQUEST_TIMEOUT
        )
        latency = time.time() - start
        _raise_for_status(resp)
        print(f"  Generated in {latency:.2f}s ({framework})")
        return latency

    raise ValueError(f"Unknown task type for generic HTTP framework: {task}")


# ---------------------------------------------------------------------------
# Request helpers — ComfyUI
# ---------------------------------------------------------------------------


def send_request_comfyui(base_url: str, case: dict, config: dict) -> float:
    """Render the case's workflow for one request and run it (see comfyui_client)."""
    _write_comfyui_reference(case, config)
    graph = comfyui_client.build_graph(case, case["_comfyui"])
    latency, info = comfyui_client.run_prompt(
        base_url,
        graph,
        timeout_s=REQUEST_TIMEOUT,
        fetch_outputs=not case.get("num_frames"),
    )
    print(
        f"  Generated in {latency:.2f}s (comfyui, {len(info['cached_nodes'])} cached node(s): "
        f"{','.join(info['cached_nodes']) or '-'})"
    )
    return latency


# ---------------------------------------------------------------------------
# Request helpers — FastVideo
# ---------------------------------------------------------------------------


def _fastvideo_output_audio(case: dict) -> bool:
    """Whether the case's FastVideo output must carry an audio track."""
    return bool(((case.get("frameworks") or {}).get("fastvideo") or {}).get("output_audio"))


def _fastvideo_payload(case: dict, config: dict) -> dict:
    """The case's sampling fields, then its FastVideo request extras, which win."""
    extra = {
        key: case[key]
        for key in ("seed", "guidance_scale", "guidance_scale_2", "true_cfg_scale", "negative_prompt")
        if key in case
    }
    extra.update(_request_extra(case, "fastvideo", config))
    return fastvideo_client.video_payload(
        case["prompt"],
        width=case["width"],
        height=case["height"],
        num_frames=case.get("num_frames"),
        fps=case.get("fps"),
        num_inference_steps=case.get("num_inference_steps"),
        extra=extra,
    )


def send_request_fastvideo(base_url: str, case: dict, config: dict) -> float:
    """One blocking POST /v1/videos/sync; the clock stops at the last MP4 byte."""
    if case["task"] not in fastvideo_client.VIDEO_TASKS:
        raise ValueError(f"FastVideo is benchmarked on video tasks only, not {case['task']!r}")
    payload = _fastvideo_payload(case, config)
    start = time.time()
    resp = _post_drained(
        f"{base_url}{fastvideo_client.SYNC_VIDEO_PATH}",
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )
    latency = time.time() - start
    if resp.status_code != 200:
        raise RuntimeError(f"FastVideo HTTP {resp.status_code}: {resp.text[:500]}")
    fastvideo_client.check_mp4(resp.content, audio=_fastvideo_output_audio(case))
    _keep_video_reply("fastvideo", case, resp.content)
    print(
        f"  Generated in {latency:.2f}s (fastvideo, server "
        f"{resp.headers.get('X-Inference-Time-S', '?')}s, {len(resp.content)} MP4 bytes)"
    )
    return latency


# ---------------------------------------------------------------------------
# Unified request dispatcher
# ---------------------------------------------------------------------------


def send_request(
    base_url: str,
    case: dict,
    framework: str = "sglang",
    config: dict | None = None,
    perf_dump_path: str | None = None,
) -> LatencyBreakdown:
    config = config or {}
    if framework == "vllm-omni":
        return send_request_vllm_omni(base_url, case, config)
    elif framework == "lightx2v":
        return LatencyBreakdown(
            client_s=send_request_lightx2v(base_url, case, config)
        )
    elif framework == "comfyui":
        return LatencyBreakdown(client_s=send_request_comfyui(base_url, case, config))
    elif framework == "fastvideo":
        return LatencyBreakdown(client_s=send_request_fastvideo(base_url, case, config))
    elif framework in GENERIC_HTTP_FRAMEWORKS or (
        framework != "sglang"
        and ((case.get("frameworks") or {}).get(framework) or {}).get("http_server")
    ):
        return LatencyBreakdown(
            client_s=send_request_generic_http(base_url, case, config, framework)
        )
    # SGLang — use OpenAI-compatible endpoints with optional perf log
    task = case["task"]
    if case.get("reference_image"):
        return send_image_conditioned_request_sglang(
            base_url, case, config, perf_dump_path
        )
    elif task == "text-to-image":
        return send_image_request_sglang(base_url, case, config, perf_dump_path)
    elif task == "text-to-video":
        return send_video_request_sglang(base_url, case, config, perf_dump_path)
    else:
        raise ValueError(f"Unknown task type: {task}")


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def _merge_nested(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_nested(merged[key], value)
        else:
            merged[key] = value
    return merged


def _benchmark_config(config: dict | None, case: dict) -> dict:
    cfg = _merge_nested(DEFAULT_BENCHMARK, (config or {}).get("benchmark_defaults", {}))
    return _merge_nested(cfg, case.get("benchmark", {}))


def _base_result(case: dict, framework: str, mode: str) -> dict:
    result = {
        "case_id": case["id"],
        "framework": framework,
        "mode": mode,
        "model": case["model"],
        "task": case["task"],
        "width": case.get("width"),
        "height": case.get("height"),
        "num_frames": case.get("num_frames"),
        "fps": case.get("fps"),
        "num_inference_steps": case.get("num_inference_steps"),
        "guidance_scale": case.get("guidance_scale"),
        "guidance_scale_2": case.get("guidance_scale_2"),
        "true_cfg_scale": case.get("true_cfg_scale"),
        "negative_prompt_set": "negative_prompt" in case,
        "num_gpus": case.get("num_gpus"),
        "latency_s": None,
        "error": None,
    }
    metadata = case.get("_framework_metadata")
    if metadata:
        result["framework_metadata"] = metadata
    command = case.get("_server_command")
    if command:
        result["server_command"] = command
    return result


def _case_for_framework(case: dict, fw_cfg: dict) -> dict:
    overrides = {key: fw_cfg[key] for key in ("model", "num_gpus") if key in fw_cfg}
    case_for_fw = {**case, **overrides} if overrides else dict(case)
    metadata = fw_cfg.get("_benchmark_metadata")
    if metadata:
        case_for_fw["_framework_metadata"] = metadata
    if "comfyui" in fw_cfg:
        case_for_fw["_comfyui"] = fw_cfg["comfyui"]
    return case_for_fw


def _current_commit_sha() -> str:
    try:
        ret = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if ret.returncode == 0:
            return ret.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return os.environ.get("GITHUB_SHA", "unknown")


def _collect_hardware_metadata() -> dict:
    metadata = {
        "runner_labels": os.environ.get("RUNNER_LABELS"),
        "gpu_config": os.environ.get("GPU_CONFIG"),
    }
    try:
        query = "name,memory.total,driver_version"
        ret = subprocess.run(
            [
                "nvidia-smi",
                f"--query-gpu={query}",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if ret.returncode == 0:
            metadata["gpus"] = [
                line.strip() for line in ret.stdout.splitlines() if line.strip()
            ]
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    if "gpus" not in metadata:
        rocm_gpus = _rocm_smi_gpus()
        if rocm_gpus:
            metadata["gpus"] = rocm_gpus
    return metadata


def _rocm_smi_gpus() -> list[str]:
    """AMD GPUs as nvidia-smi-shaped lines: '<name>, <MiB> MiB, <driver>'."""

    def csv_rows(*flags: str) -> list[dict]:
        try:
            ret = subprocess.run(
                ["rocm-smi", *flags, "--csv"], capture_output=True, text=True, timeout=15
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return []
        if ret.returncode != 0:
            return []
        return list(csv.DictReader(io.StringIO(ret.stdout.strip())))

    names = {row["device"]: row.get("Card Series", "") for row in csv_rows("--showproductname")}
    vram = {row["device"]: row.get("VRAM Total Memory (B)", "") for row in csv_rows("--showmeminfo", "vram")}
    driver = next((row.get("Driver version", "") for row in csv_rows("--showdriverversion")), "")
    gpus = []
    for device, name in names.items():
        total = vram.get(device, "")
        mib = f"{int(total) // (1024 * 1024)} MiB" if total.isdigit() else "unknown MiB"
        gpus.append(f"{name}, {mib}, {driver}")
    return gpus


# The GPU library wheels under attention and the collectives. They move a cell without any
# framework commit: cuDNN 9.20 -> 9.24 alone made every CUDNN_ATTN video cell ~3% faster
# between two rounds (2026-11), and no result recorded either version.
GPU_STACK = [
    "nvidia-cudnn-cu13",
    "nvidia-cudnn-cu12",
    "nvidia-nccl-cu13",
    "nvidia-nccl-cu12",
    "triton",
    "flashinfer-python",
]


def _installed_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


# Run by a venv's interpreter: where its sglang is and which versions are installed, without importing sglang.
_VENV_PROBE = """
import importlib.metadata as md, importlib.util, json, sys
def version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None
print(json.dumps({
    "module_path": importlib.util.find_spec("sglang").origin,
    "direct_url": md.distribution("sglang").read_text("direct_url.json"),
    "versions": {name: version(name) for name in sys.argv[1:]},
}))
"""


def _collect_sglang_venv_metadata(venv: Path) -> dict:
    """What a venv arm served: the venv's sglang release and libraries, not a git sha."""
    ret = subprocess.run(
        [str(venv / "bin" / "python3"), "-c", _VENV_PROBE, "sglang", "torch", *GPU_STACK],
        capture_output=True,
        text=True,
        timeout=60,
        env=_sglang_env(dict(os.environ)),
        check=True,
    )
    probe = json.loads(ret.stdout)
    versions = probe["versions"]
    return {
        "install": "pip",
        "venv_path": str(venv),
        "package_version": versions.pop("sglang"),
        "packages": {name: v for name, v in versions.items() if v is not None},
        "module_path": str(Path(probe["module_path"]).resolve()),
        # pip writes direct_url.json for a VCS, local or editable install, never for an index release
        "direct_url": json.loads(probe["direct_url"]) if probe["direct_url"] else None,
    }


def _collect_sglang_runtime_metadata() -> dict:
    venv = _sglang_venv()
    if venv is not None:
        return _collect_sglang_venv_metadata(venv)
    metadata = {}
    package_version = _installed_version("sglang")
    if package_version is not None:
        metadata["package_version"] = package_version
    # sglang runs in the harness's own interpreter, so these are its libraries
    packages = {name: _installed_version(name) for name in ("torch", *GPU_STACK)}
    metadata["packages"] = {name: v for name, v in packages.items() if v is not None}
    try:
        import sglang  # type: ignore

        module_path = Path(sglang.__file__).resolve()
        metadata["module_path"] = str(module_path)
        for parent in module_path.parents:
            if (parent / ".git").exists():
                metadata["git_root"] = str(parent)
                ret = subprocess.run(
                    ["git", "-C", str(parent), "rev-parse", "HEAD"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if ret.returncode == 0:
                    metadata["git_commit"] = ret.stdout.strip()
                # a patched tree is not the commit it sits on
                ret = subprocess.run(
                    ["git", "-C", str(parent), "status", "--porcelain", "--untracked-files=no"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if ret.returncode == 0 and ret.stdout.strip():
                    metadata["git_modified"] = [line[3:] for line in ret.stdout.splitlines()]
                break
            source_commit = parent / ".source_commit"
            if source_commit.exists():
                metadata["source_root"] = str(parent)
                metadata["git_commit"] = source_commit.read_text().strip()
                break
    except Exception:
        pass
    return metadata


def _parse_pip_show(output: str) -> dict:
    packages = {}
    current = {}
    for line in output.splitlines():
        if line.strip() == "---":
            if current.get("Name"):
                packages[current["Name"]] = current
            current = {}
            continue
        if ": " not in line:
            continue
        key, value = line.split(": ", 1)
        if key in {"Name", "Version", "Location", "Home-page"}:
            current[key] = value
    if current.get("Name"):
        packages[current["Name"]] = current
    return packages


def _collect_framework_runtime_metadata() -> dict:
    metadata = {
        "venv_root": str(_framework_venv_root()),
        "install_specs": {
            "vllm": os.environ.get("VLLM_INSTALL_SPEC", "vllm==0.18.0"),
            "vllm_omni": os.environ.get(
                "VLLM_OMNI_INSTALL_SPEC", "vllm-omni==0.18.0"
            ),
            "lightx2v": os.environ.get(
                "LIGHTX2V_INSTALL_SPEC",
                "git+https://github.com/ModelTC/LightX2V.git@7efd05f8e1425b83321fd4f1cef779ef6504076f",
            ),
            "lightx2v_flash_attn": os.environ.get(
                "LIGHTX2V_FLASH_ATTN_INSTALL_SPEC", "flash-attn==2.8.3"
            ),
            "lightx2v_flash_attn3": os.environ.get(
                "LIGHTX2V_FLASH_ATTN3_INSTALL_SPEC", ""
            ),
            "lightx2v_fa3_hf_repo": os.environ.get(
                "LIGHTX2V_FA3_HF_REPO", "varunneal/flash-attention-3"
            ),
            "lightx2v_fa3_hf_revision": os.environ.get(
                "LIGHTX2V_FA3_HF_REVISION",
                "de87b9b5af06dd9984df595bef90b2eba44b181a",
            ),
            "lightx2v_fa3_hf_subdir": os.environ.get(
                "LIGHTX2V_FA3_HF_SUBDIR",
                "build/torch28-cxx11-cu128-x86_64-linux/flash_attention_3",
            ),
            "lightx2v_flashinfer": os.environ.get(
                "LIGHTX2V_FLASHINFER_INSTALL_SPEC", "flashinfer-python==0.6.11"
            ),
            "trtllm": os.environ.get(
                # VisualGen serving is only in the 1.3.0 release candidates, not
                # the 1.2.x stable line; pin an rc that ships it.
                "TRTLLM_INSTALL_SPEC", "tensorrt-llm==1.3.0rc18"
            ),
            "fastvideo": os.environ.get(
                "FASTVIDEO_INSTALL_SPEC", "https://github.com/hao-ai-lab/FastVideo.git@main"
            ),
            "torch_cuda_arch_list": os.environ.get("TORCH_CUDA_ARCH_LIST", ""),
        },
        "launchers": {
            "vllm_omni_server_bin": os.environ.get("VLLM_OMNI_SERVER_BIN", "vllm"),
            "vllm_omni_required_help_args": os.environ.get(
                "VLLM_OMNI_REQUIRED_HELP_ARGS", "--omni"
            ),
            "trtllm_visual_server_bin": os.environ.get(
                "TRTLLM_VISUAL_SERVER_BIN", "trtllm-serve"
            ),
        },
    }
    # The published artifact carries ONE runtime block, so it has to name the
    # versions a cell actually depended on -- not only the framework's own.
    # LightX2V's FLUX.2 cell was a `failed` row for weeks because transformers
    # was pinned below 5, which caps huggingface_hub below 1.0, which breaks
    # every diffusers.pipelines import: three packages that decided whether the
    # cell ran at all and none of which appeared in the block. torch is here for
    # the same reason -- flash-attn is compiled against it, so its version is
    # part of what the row means.
    SHARED_STACK = ["torch", "transformers", "diffusers", "huggingface_hub", *GPU_STACK]
    packages_by_framework = {
        "vllm-omni": ["vllm", "vllm-omni", *SHARED_STACK],
        "lightx2v": [
            "lightx2v",
            "flash-attn",
            "flash-attn-3",
            *SHARED_STACK,
        ],
        "trtllm-visual": ["tensorrt-llm", "tensorrt", *SHARED_STACK],
        "comfyui": [
            "torchvision",
            "torchaudio",
            "comfy-kitchen",
            "comfy-aimdo",
            "comfyui-frontend-package",
            "safetensors",
            *SHARED_STACK,
        ],
        "fastvideo": [
            "fastvideo",
            "fastvideo-kernel",
            "flash-attn-4",
            "nvidia-cutlass-dsl",
            *SHARED_STACK,
        ],
    }
    # Source checkouts whose commit is their version: ComfyUI is not a package,
    # and FastVideo's editable install reports a static one.
    source_checkouts = {"comfyui": "ComfyUI", "fastvideo": "FastVideo"}
    for framework, packages in packages_by_framework.items():
        venv_path = _framework_venv_path(framework)
        framework_metadata = {"venv_path": str(venv_path)}
        python_bin = venv_path / "bin" / "python3"
        if python_bin.exists():
            try:
                ret = subprocess.run(
                    [str(python_bin), "-m", "pip", "show", *packages],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                if ret.stdout:
                    framework_metadata["packages"] = _parse_pip_show(ret.stdout)
            except (FileNotFoundError, subprocess.TimeoutExpired):
                pass
        site_packages = next(venv_path.glob("lib/python*/site-packages"), None)
        checkout_dir = source_checkouts.get(framework)
        if checkout_dir and (venv_path / checkout_dir / ".git").exists():
            try:
                ret = subprocess.run(
                    ["git", "-C", str(venv_path / checkout_dir), "log", "-1", "--format=%H %cI"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if ret.returncode == 0 and ret.stdout.strip():
                    commit, _, date = ret.stdout.strip().partition(" ")
                    framework_metadata["source_commit"] = commit
                    framework_metadata["source_commit_date"] = date
            except (FileNotFoundError, subprocess.TimeoutExpired):
                pass
        if site_packages is not None:
            direct_urls = {}
            for direct_url in site_packages.glob("*.dist-info/direct_url.json"):
                try:
                    direct_urls[direct_url.parent.name] = json.loads(
                        direct_url.read_text()
                    )
                except Exception:
                    pass
            if direct_urls:
                framework_metadata["direct_urls"] = direct_urls
        metadata[framework] = framework_metadata
    return metadata


# A fixed warmup count does not guarantee steady state, so the harness keeps
# warming until consecutive requests agree -- same rule for every framework.
WARMUP_CONVERGE_PCT = 5.0
WARMUP_EXTRA_MAX = 4
# Extra warmups are budgeted by wall clock: cheap cases get them, a 690s video
# request does not (and those already converge).
WARMUP_EXTRA_BUDGET_S = 120.0

# sglang's server-side perf dump is collected in its own request, after the
# measured window. Above this, one extra request costs more than the annotation
# is worth and it is skipped with a recorded reason.
PERF_DUMP_MAX_S = 120.0

# sglang can load a component through a native/Diffusers fallback when it has no
# customized implementation for it -- so a cell can stop measuring sglang's own
# code without saying so in the result. Its loader raises rather than fall back
# only when tp/sp/ulysses/ring/kv_gather > 1 or FSDP is on; with cfg-parallel
# alone (or a single GPU) none of those is set, and the fallback proceeds with
# nothing louder than a log line. Cosmos3 on `--attention-backend fa2` is a live
# example: it has no native transformer for that backend, and only the tp_size=2
# in the profile turned the swap into an error instead of a silent measurement
# of Diffusers published as sglang.
NATIVE_FALLBACK_MARKERS = (
    "using native version",
    "falling back to native version",
    "Native Diffusers fallback",
)


def _incomplete_snapshot(model: str) -> str | None:
    """Why this model's cache is not ready to serve, or None if it is.

    A shared cache is not stable under a run. `/cluster-storage/models` had a
    Z-Image-Turbo snapshot re-materialised at 09:12 while a server started at
    09:11, and what came out blamed the wrong component entirely:

        FileNotFoundError on a transformer shard
        -> the native loader fails
        -> "Native Diffusers fallback for transformer component 'transformer'
            cannot honor requested distributed execution: tp_size=2"
        -> "sglang server exited before health check passed (exit 1)"

    which reads as "sglang has no native implementation for this model". It cost
    twenty minutes to walk back. Launching against a half-built snapshot cannot
    produce a measurement, so check before paying for the server start.
    """
    if not model or model.startswith("/") or os.path.isdir(model):
        return None  # a local path is the caller's business
    cache = os.environ.get("HUGGINGFACE_HUB_CACHE") or os.environ.get("HF_HOME")
    if not cache:
        return None
    repo = Path(cache) / ("models--" + model.replace("/", "--"))
    if not repo.is_dir():
        return None  # not cached yet; the framework will fetch it as usual

    broken: list[str] = []
    for snapshot in (repo / "snapshots").glob("*"):
        for entry in snapshot.rglob("*"):
            if entry.is_symlink() and not entry.exists():
                broken.append(str(entry.relative_to(snapshot)))
    incomplete = [p.name for p in (repo / "blobs").glob("*.incomplete")]
    if not broken and not incomplete:
        return None
    parts = []
    if broken:
        parts.append(f"{len(broken)} dangling symlink(s) ({', '.join(broken[:3])})")
    if incomplete:
        parts.append(f"{len(incomplete)} partial blob(s)")
    return (
        f"the cached snapshot of {model} is mid-download or damaged: "
        + "; ".join(parts)
        + f" under {repo}. This is a cache event, not a framework failure -- "
        "wait for the download to finish, or remove the repo directory and let "
        "it refetch, then re-run the cell."
    )


def _run_warmups(
    base_url: str,
    case: dict,
    framework: str,
    config: dict | None,
    bench_cfg: dict,
    inputs: Iterator[int],
) -> tuple[list[float], list[float]]:
    """Warm the server; return (reduced-step latencies, measured-shape latencies).

    Each warmup takes its own inputs too: one answered from the conditioning
    cache would converge on the cache instead of the measured work.
    """
    prompt_set = case.get(PROMPT_SET_FIELD)
    if prompt_set:
        # exactly the set's own warmup, at the measured shape; its failure fails the cell, as in VideoGenX
        print("  Sending the prompt set's warmup request...")
        warmup = _prompt_set_request(case, prompt_set["warmup"])
        return [send_request(base_url, warmup, framework, config).client_s], []
    warmup_cfg = bench_cfg.get("warmup", {})
    warmup_requests = int(warmup_cfg.get("num_requests", 0) or 0)
    warmup_steps = warmup_cfg.get("num_inference_steps")
    if framework == "lightx2v" and warmup_requests > 0:
        # lightx2v takes infer_steps from launch config; per-request overrides corrupt server reuse
        warmup_requests = min(warmup_requests, 1)
        warmup_steps = None
    elif case.get("num_frames"):
        # video is too slow to repeat many measured requests, so warm harder to
        # reach steady state before the (few) measured requests
        warmup_requests = max(warmup_requests, int(warmup_cfg.get("video_num_requests", 3)))
    if warmup_requests <= 0:
        return [], []
    warmup_case = dict(case)
    if warmup_steps is not None:
        warmup_case["num_inference_steps"] = int(warmup_steps)

    lats: list[float] = []
    steady: list[float] = []

    def _warm(target: dict, sink: list[float], label: str) -> bool:
        print(f"  Sending warmup request ({label})...")
        try:
            sink.append(
                send_request(base_url, _request_case(target, next(inputs)), framework, config).client_s
            )
            return True
        except Exception as e:
            print(f"  Warmup request {label} failed (non-fatal): {e}")
            return False

    for wi in range(1, warmup_requests + 1):
        _warm(warmup_case, lats, f"{wi}/{warmup_requests}")

    # Keep warming until consecutive requests agree, because a fixed count is
    # not a guarantee of steady state: cosmos3's five MEASURED requests still
    # decayed 1.09 -> 0.72s after the configured warmups, so its median scored
    # the warm-up rather than the model.
    #
    # Converge on the shape that will be MEASURED, not on the warmup shape. The
    # fixed warmups above run a reduced-step request (3 steps against the case's
    # 50) because they exist to load weights and trigger compile cheaply. Two of
    # those agreeing says nothing about the 50-step request -- they agree with
    # each other almost immediately, so gating on them made this loop vacuous
    # and left the first measured request paying one-time cost the cheap shape
    # never touches (cosmos3: 1.054s, then 0.827-0.846s).
    #
    # The rule is identical for every framework -- one that settles immediately
    # pays nothing, and no framework gets a private mechanism the others lack.
    # (Neither sglang nor vLLM-Omni warms at the request's shape by default:
    # vLLM-Omni's startup dummy run is a fixed 512x512x2-step request, sglang's
    # is the model's default resolution. Handing sglang --warmup-resolutions to
    # settle it faster would be an advantage vLLM-Omni has no equivalent for.)
    case_steps = case.get("num_inference_steps")
    if warmup_steps is None or (case_steps is not None and int(case_steps) == int(warmup_steps)):
        # The fixed warmups already ran the measured shape; converge on them.
        full_case, full_lats = warmup_case, lats
        est = lats[-1] if lats else 0.0
    else:
        full_case, full_lats = case, steady
        # Cost the full-shape request before charging for it, so a 690s video
        # is not silently billed one because `spent` starts at zero. Steps are
        # the only scaling signal available before the first one runs; it is a
        # rough estimate, and it is replaced by the real cost after that.
        est = (lats[-1] * int(case_steps) / int(warmup_steps)) if lats and warmup_steps else 0.0

    def _converged(xs: list[float]) -> bool:
        if len(xs) < 2 or min(xs[-2:]) <= 0:
            return False
        return (max(xs[-2:]) - min(xs[-2:])) / min(xs[-2:]) * 100 <= WARMUP_CONVERGE_PCT

    # Budgeted by wall clock, so this is free where requests are cheap and
    # simply does not trigger where they are not -- and the expensive video
    # cases are the ones already converging (minimax repeats spread 0.1%).
    extra = 0
    spent = 0.0
    while (
        extra < WARMUP_EXTRA_MAX
        and spent + est <= WARMUP_EXTRA_BUDGET_S
        and not _converged(full_lats)
    ):
        extra += 1
        started = time.time()
        gap = (
            f", last two differ "
            f"{(max(full_lats[-2:]) - min(full_lats[-2:])) / min(full_lats[-2:]) * 100:.0f}%"
            if len(full_lats) >= 2 and min(full_lats[-2:]) > 0
            else " at the measured shape"
        )
        ok = _warm(full_case, full_lats, f"extra {extra}/{WARMUP_EXTRA_MAX}{gap}")
        elapsed = time.time() - started
        spent += elapsed
        if not ok:  # the request failed; stop rather than spin
            break
        est = elapsed  # the estimate was a guess; this is the measurement
    if lats:
        print(
            "  Warmup latencies: "
            + ", ".join(f"{x:.3f}s" for x in lats)
            + (
                "  | at the measured shape: "
                + ", ".join(f"{x:.3f}s" for x in steady)
                if steady
                else ""
            )
            + (f"  (+{extra} adaptive)" if extra else "")
        )
    return lats, steady


def run_single_request(
    base_url: str,
    case: dict,
    framework: str,
    log_dir: Path,
    config: dict | None = None,
    bench_cfg: dict | None = None,
    *,
    inputs: Iterator[int],
) -> dict:
    result = _base_result(case, framework, MODE_SINGLE_E2E)

    # 1. Measure client wall-clock as the median of several back-to-back requests
    #    (already warmed). A single isolated request can catch a cold/idle stall
    #    -- e.g. vLLM-Omni 0.24 stalls ~55s on spaced concurrency-1 requests while
    #    its engine runs in ~1s -- so one shot is not a trustworthy latency.
    # 2. client wall-clock is the cross-framework metric; server_latency (sglang
    #    perf dump) is kept only as a per-framework diagnostic annotation.
    single_cfg = (bench_cfg or {}).get("single", {})
    is_video = bool(case.get("num_frames"))
    default_repeats = single_cfg.get("video_repeats", 2) if is_video else single_cfg.get("image_repeats", 5)
    repeats = max(1, int(single_cfg.get("measured_repeats", default_repeats) or 1))

    # The measured requests are identical to what every other framework is sent.
    # They used to carry `perf_dump_path`, which asks the sglang server to
    # collect a per-stage performance dump -- a request shape NO competitor was
    # ever given (their send paths do not even accept the argument), inside the
    # window whose wall clock is the cross-framework metric.
    #
    # Measured, 40 requests per arm interleaved against one zimage server
    # (scripts/probe_perfdump_cost_20260913.sh): asking for the dump costs
    # +233ms on the FIRST request that asks (0.702s against a 0.474s p50 -- the
    # only outlier in that arm, at position 0) and +6.3ms, +1.35%, on every one
    # after. sglang pays it because the dump triggers a replica-group all_reduce
    # in the worker's peak-memory recording, whose communicator is otherwise
    # unused on the request path, so the first call builds it.
    #
    # That is the "sglang variance" on the short image cases: a 47% spread that
    # was one instrumented request. What remains is not sglang's either -- the
    # uninstrumented arm still produced 2 outliers in 40 at +21% and +34%, and
    # vLLM-Omni shows the same on this box (0.690 among 0.485s warmups, 0.852
    # among 0.66s measurements). That jitter is environmental and hits everyone.
    prompt_set = case.get(PROMPT_SET_FIELD)
    if prompt_set:
        measured = [_prompt_set_request(case, entry) for entry in _prompt_set_entries(prompt_set)]
    else:
        measured = [_request_case(case, next(inputs)) for _ in range(repeats)]
    repeats = len(measured)
    samples: list[LatencyBreakdown] = []
    for i, request in enumerate(measured, 1):
        print(f"  Sending measured single request ({i}/{repeats})...")
        samples.append(send_request(base_url, request, framework, config))
    client_lats = [s.client_s for s in samples]
    server_lats = [s.server_s for s in samples if s.server_s is not None]

    median_client = statistics.median(client_lats)

    # Collect the server-side breakdown OUTSIDE the measured window, in one
    # extra request. It stays a per-framework diagnostic (it is how the
    # client-side read stall was caught -- server timing flat at 0.36s while
    # the client varied 45%), it just no longer taxes the number it annotates.
    # Skipped when a whole extra request is too expensive to spend on an
    # annotation; the reason is recorded so its absence is not a mystery.
    perf_dump_note = None
    breakdown: dict = {}
    if framework == "sglang":
        if prompt_set:
            perf_dump_note = "skipped: a prompt-set cell sends its set's requests and no other"
        elif median_client > PERF_DUMP_MAX_S:
            perf_dump_note = (
                f"skipped: one extra {median_client:.0f}s request is too much to "
                f"spend on an annotation (limit {PERF_DUMP_MAX_S:.0f}s)"
            )
            print(f"  Server-side perf dump {perf_dump_note}")
        else:
            # SGLang validates that perf_dump_path stays within the server's
            # output directory (`outputs/` relative to cwd).
            perf_dir = Path("outputs") / "_bench_perf"
            perf_dir.mkdir(parents=True, exist_ok=True)
            perf_dump_path = os.path.join("outputs", "_bench_perf", f"perf_{case['id']}_measured.json")
            if os.path.exists(perf_dump_path):
                os.remove(perf_dump_path)
            print("  Sending one unmeasured request for the server-side breakdown...")
            try:
                diag = send_request(
                    base_url,
                    _request_case(case, next(inputs)),
                    framework,
                    config,
                    perf_dump_path=perf_dump_path,
                )
                if diag.server_s is not None:
                    server_lats.append(diag.server_s)
                    # Stages and client clock of the SAME request, so the
                    # difference is a decomposition, unlike server vs median.
                    with open(perf_dump_path) as f:
                        breakdown = _stage_breakdown(
                            json.load(f), diag.client_s, POLL_INTERVAL_S if is_video else None
                        )
                    if breakdown:
                        print(
                            f"  Stages {breakdown['diagnostic_stage_sum_s']:.3f}s, unattributed "
                            f"tail {breakdown['unattributed_tail_s']:.3f}s of "
                            f"{breakdown['diagnostic_client_latency_s']:.3f}s client"
                        )
            except Exception as e:
                perf_dump_note = f"failed: {e}"
                print(f"  Server-side perf dump {perf_dump_note}")
            finally:
                if os.path.exists(perf_dump_path):
                    os.remove(perf_dump_path)
    result["latency_s"] = round(median_client, 3)
    metrics = {
        "client_latency_s": round(median_client, 3),
        "client_latency_min_s": round(min(client_lats), 3),
        "client_latency_max_s": round(max(client_lats), 3),
        "measured_repeats": repeats,
    }
    if server_lats:
        median_server = statistics.median(server_lats)
        metrics["server_latency_s"] = round(median_server, 3)
        # Say where this came from, because the obvious subtraction is wrong.
        # It is measured on the separate instrumented request, and asking for
        # the dump adds per-stage timing inside the server's own measured region
        # too -- on cosmos3 with CFG parallel the server figure (0.66s) came out
        # ABOVE the client median of the uninstrumented repeats (0.584s). The
        # old `client_overhead_s = client - server` would have published -0.076s
        # of "client overhead"; the two numbers are different requests, not a
        # decomposition of one.
        metrics["server_latency_source"] = (
            "the server's own time for each measured request"
            if prompt_set
            else "separate instrumented request, not one of the measured repeats"
        )
    elif perf_dump_note:
        metrics["server_latency_note"] = perf_dump_note
    metrics.update(breakdown)
    # Always keep the raw samples and how far apart they are. A median summarises
    # a distribution it does not describe, and on the short image cases the
    # difference is the whole story: sglang's repeats spread 45-63% on B200
    # (zimage 0.47-0.68s, qwen 2.66-4.27s) while every competitor sits at
    # 0.3-2%. Reading only the medians there says "sglang is 3-7% slower"; the
    # samples say sglang's fast mode is FASTER than the competitor's median and
    # its distribution has a slow tail. Without the samples that is invisible.
    if repeats >= 2 and min(client_lats) > 0:
        metrics["latency_samples_s"] = [round(x, 3) for x in client_lats]
        metrics["latency_spread_pct"] = round(
            (max(client_lats) - min(client_lats)) / min(client_lats) * 100, 1
        )
        # Dispersed != untrustworthy: a bimodal framework really does produce
        # both modes, so the median still means something and is still
        # published. This only tells the reader to look at the samples.
        if metrics["latency_spread_pct"] >= 25.0:
            metrics["latency_dispersed"] = True
    # A framework whose repeated measured latencies do not converge AT ALL (e.g.
    # an intermittent idle/scheduler stall) has no trustworthy single number:
    # flag it so the report marks it anomalous rather than fast, and withholds
    # the value.
    if repeats >= 3 and min(client_lats) > 0 and max(client_lats) / min(client_lats) >= 3.0:
        metrics["latency_unstable"] = True
    if prompt_set:
        metrics[PROMPT_SET_FIELD] = _prompt_set_metrics(prompt_set, samples)
    result["metrics"] = metrics
    return result


def _prompt_set_entries(prompt_set: dict) -> list[dict]:
    limit = os.environ.get(PROMPT_SET_LIMIT_ENV, "").strip()
    return prompt_set["cases"][: int(limit)] if limit else prompt_set["cases"]


def _prompt_set_metrics(prompt_set: dict, samples: list[LatencyBreakdown]) -> dict:
    """One row per set entry and the summary; p50 is the cell's latency_s.

    p90 interpolates linearly, as bench_serving's np.percentile does.
    """
    lats = [s.client_s for s in samples]
    return {
        "provenance": prompt_set["provenance"],
        "warmup_id": prompt_set["warmup"]["id"],
        # a sweep subset is not the set's p50
        "subset_of": len(prompt_set["cases"]) if len(samples) < len(prompt_set["cases"]) else None,
        "requests": [
            {
                "id": entry["id"],
                "seed": entry["seed"],
                "client_latency_s": round(s.client_s, 3),
                "server_latency_s": None if s.server_s is None else round(s.server_s, 3),
            }
            for entry, s in zip(prompt_set["cases"], samples)
        ],
        "summary": {
            "count": len(lats),
            "p50_s": round(statistics.median(lats), 3),
            "mean_s": round(statistics.mean(lats), 3),
            "p90_s": round(statistics.quantiles(lats, n=10, method="inclusive")[-1], 3),
            "min_s": round(min(lats), 3),
            "max_s": round(max(lats), 3),
        },
    }


def _bench_serving_task(task: str) -> str:
    return {
        "image-edit": "image-to-image",
        "text-image-to-video": "image-to-video",
    }.get(task, task)


def _bench_extra_body(case: dict, framework: str, config: dict) -> dict:
    if framework == "lightx2v":
        # single_e2e's payload: the task API forbids every other field. bench_serving
        # adds the prompt, reference path and output path per request.
        payload = _lightx2v_payload(case, config, case["task"] in LIGHTX2V_IMAGE_TASKS)
        return {key: value for key, value in payload.items() if key not in ("prompt", "image_path")}
    extra_body = {}
    for key in (
        "guidance_scale",
        "guidance_scale_2",
        "true_cfg_scale",
        "negative_prompt",
        "seed",
    ):
        if key in case:
            extra_body[key] = case[key]
    if case["task"] in IMAGE_TASKS and framework in IMAGE_FORMAT_FIELD:
        extra_body[IMAGE_FORMAT_FIELD[framework]] = IMAGE_OUTPUT_FORMAT
    extra_body = _deep_merge(extra_body, _request_extra(case, framework, config))
    return extra_body


# bench_serving's own warmups, passed explicitly so the harness numbers every
# request it sends.
BENCH_SERVING_WARMUPS = 1
# Their step count, passed explicitly too: a prebuilt generic HTTP warmup carries its own.
BENCH_SERVING_WARMUP_STEPS = 3


def _bench_request_inputs(case: dict, framework: str, config: dict) -> dict:
    """What bench_serving sends for one request case (see datasets.FixedDataset)."""
    if framework in GENERIC_HTTP_FRAMEWORKS:
        request = _generic_http_json_request(case, config, framework)
        if request is None:
            raise ValueError(
                f"{case['id']}: {framework}'s {case['task']} request is not one JSON POST answered by "
                "the output, which is all bench_serving sends"
            )
        # single_e2e's own request, so throughput sends the reshaped body single_e2e does.
        return {
            "prompt": case["prompt"],
            "extra_body": {},
            "image_paths": None,
            "input_variant": case["input_variant"],
            "http_request": request,
        }
    if framework == "comfyui":
        _write_comfyui_reference(case, config)
    # The same opt-in as send_request_vllm_omni: MiniMax-H3 Ref2VA's reference is
    # an upload there, and a request extra for sglang.
    fw_entry = (case.get("frameworks") or {}).get(framework) or {}
    upload = case.get("reference_image") or fw_entry.get("reference_image")
    return {
        "prompt": case["prompt"],
        "extra_body": _bench_extra_body(case, framework, config),
        "image_paths": [_get_ref_image_path(config, case)] if upload else None,
        "input_variant": case["input_variant"],
    }


def run_throughput(
    base_url: str,
    case: dict,
    framework: str,
    config: dict | None,
    bench_cfg: dict,
    log_dir: Path,
    inputs: Iterator[int],
) -> dict:
    result = _base_result(case, framework, MODE_THROUGHPUT)
    throughput_cfg = bench_cfg.get("throughput", {})
    num_requests = int(throughput_cfg.get("num_requests", 4) or 4)
    max_concurrency = int(throughput_cfg.get("max_concurrency", 2) or 2)
    max_concurrency = max(1, min(max_concurrency, num_requests))

    metrics_path = log_dir / f"bench_serving_{case['id']}_{framework}.json"
    cmd = [
        sys.executable,
        "-m",
        "diffusion_bench.bench_serving",
        "--backend",
        framework,
        "--base-url",
        base_url,
        "--dataset",
        "fixed",
        "--model",
        case["model"],
        "--task",
        _bench_serving_task(case["task"]),
        "--num-prompts",
        str(num_requests),
        "--warmup-requests",
        str(BENCH_SERVING_WARMUPS),
        "--warmup-inference-steps",
        str(BENCH_SERVING_WARMUP_STEPS),
        "--max-concurrency",
        str(max_concurrency),
        "--request-rate",
        str(throughput_cfg.get("request_rate", "inf")),
        "--request-timeout",
        str(REQUEST_TIMEOUT * max(1, max_concurrency)),
        "--output-file",
        str(metrics_path),
        "--disable-tqdm",
    ]
    for key in ("width", "height", "num_frames", "fps", "num_inference_steps"):
        if key in case:
            cmd.extend([f"--{key.replace('_', '-')}", str(case[key])])
    # Its warmups first, continuing this server's numbering, so no throughput
    # request repeats the inputs of any request before it.
    warmup_case = {**case, "num_inference_steps": BENCH_SERVING_WARMUP_STEPS}
    try:
        request_inputs = [
            _bench_request_inputs(
                _request_case(warmup_case if i < BENCH_SERVING_WARMUPS else case, next(inputs)),
                framework,
                config or {},
            )
            for i in range(BENCH_SERVING_WARMUPS + num_requests)
        ]
    except ValueError as exc:  # recorded here, so the single_e2e result stands
        result["error"] = str(exc)
        return result
    inputs_path = log_dir / f"bench_serving_{case['id']}_{framework}_inputs.json"
    inputs_path.write_text(json.dumps(request_inputs))
    cmd.extend(["--request-inputs", str(inputs_path)])
    if framework == "comfyui":
        bundle_path = log_dir / f"comfyui_request_{case['id']}.json"
        bundle = {
            "case": {k: v for k, v in case.items() if not k.startswith("_") and k != "frameworks"},
            "spec": case["_comfyui"],
        }
        bundle_path.write_text(json.dumps(bundle))
        cmd.extend(["--comfyui-request-json", str(bundle_path)])
    if framework == "fastvideo" and _fastvideo_output_audio(case):
        cmd.append("--expect-audio")

    print(
        f"  Running bench_serving throughput: requests={num_requests}, "
        f"max_concurrency={max_concurrency}"
    )
    ret = subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=REQUEST_TIMEOUT * max(1, num_requests),
    )
    bench_log_path = log_dir / f"bench_serving_{case['id']}_{framework}.log"
    with open(bench_log_path, "w", encoding="utf-8") as f:
        f.write(ret.stdout)
    if ret.returncode != 0:
        result["error"] = f"bench_serving failed (exit {ret.returncode})"
        return result

    with open(metrics_path) as f:
        metrics = json.load(f)

    completed_requests = int(metrics.get("completed_requests", 0) or 0)
    failed_requests = int(metrics.get("failed_requests", 0) or 0)
    observed_requests = completed_requests + failed_requests

    result.update(
        {
            "latency_s": round(metrics.get("latency_p50", 0), 3),
            "metrics": {
                "duration_s": round(metrics.get("duration", 0), 3),
                "num_requests": observed_requests,
                "completed_requests": completed_requests,
                "failed_requests": failed_requests,
                "max_concurrency": max_concurrency,
                "throughput_rps": round(metrics.get("throughput_qps", 0), 4),
                "output_throughput_ops": round(
                    metrics.get("output_throughput_ops", 0), 4
                ),
                "latency_mean_s": round(metrics.get("latency_mean", 0), 3),
                "latency_p50_s": round(metrics.get("latency_p50", 0), 3),
                "latency_p90_s": round(metrics.get("latency_p90", 0), 3),
                "latency_p95_s": round(metrics.get("latency_p95", 0), 3),
                "latency_p99_s": round(metrics.get("latency_p99", 0), 3),
                "errors": metrics.get("errors", []),
            },
        }
    )
    if failed_requests or completed_requests != num_requests:
        result["error"] = (
            "bench_serving partial failure "
            f"({completed_requests}/{num_requests} completed, "
            f"{failed_requests} failed)"
        )
    return result


def run_case_framework(
    case: dict,
    framework: str,
    fw_cfg: dict,
    modes: list[str],
    port: int,
    log_dir: Path,
    config: dict | None = None,
) -> tuple[dict | None, dict | None]:
    """Run one server lifecycle and collect requested benchmark modes."""
    case = _case_for_framework(case, fw_cfg)
    single_result = None
    throughput_result = None
    cache_problem = _incomplete_snapshot(str(case.get("model") or ""))
    if cache_problem:
        raise RuntimeError(cache_problem)

    cmd = build_server_cmd(framework, case, fw_cfg, port)
    case["_server_command"] = shlex.join(cmd)
    print(f"\n  Command: {shlex.join(cmd)}")

    env = os.environ.copy()
    env.update(fw_cfg.get("extra_env", {}))
    env = _apply_benchmark_env(env)
    if framework in REQUIRES_TORCH_COMPILE:
        # This framework cannot run in eager mode; let it keep torch.compile.
        env.pop("TORCH_COMPILE_DISABLE", None)
    env = _framework_env(framework, env)

    log_file = log_dir / f"{case['id']}_{framework}.log"
    log_fh = open(log_file, "w", encoding="utf-8", buffering=1)
    log_thread = None
    native_fallbacks: list[str] = []
    checkpoint_errors: list[str] = []
    startup_errors: list[str] = []

    proc = None
    startup_t0 = time.time()
    server_startup_s: float | None = None
    warmup_s: float | None = None
    try:
        # Inside the guarded region on purpose: a framework whose CLI has
        # drifted (upstream renamed a flag) must fail its own cells, not
        # abort the whole matrix and discard every framework already run.
        _preflight_framework_command(framework, fw_cfg, env)
        env = _visible_gpus_env(env, int(fw_cfg.get("num_gpus") or case.get("num_gpus") or 1))
        if framework == "comfyui":
            _prepare_comfyui_workspace(case, fw_cfg)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            preexec_fn=os.setsid,
            text=True,
            bufsize=1,
        )

        # Tee server output to both log file and stdout (like test_server_utils)
        def _log_pipe(pipe, fh):
            try:
                for line in iter(pipe.readline, ""):
                    sys.stdout.write(f"  [server] {line}")
                    sys.stdout.flush()
                    fh.write(line)
                    for pattern in NATIVE_FALLBACK_MARKERS:
                        if pattern in line:
                            native_fallbacks.append(line.strip())
                            break
                    # A missing checkpoint file is the FIRST link in a chain
                    # that ends up blaming the framework; keep it so the
                    # reported error can name it.
                    if "FileNotFoundError" in line or "No such file or directory" in line:
                        checkpoint_errors.append(line.strip()[:300])
                    moved = _moved_http_port(line, port)
                    if moved:
                        startup_errors.append(moved)
            except ValueError:
                pass  # pipe closed

        log_thread = threading.Thread(target=_log_pipe, args=(proc.stdout, log_fh))
        log_thread.daemon = True
        log_thread.start()

        base_url = f"http://{DEFAULT_HOST}:{port}"
        wait_for_health(
            base_url,
            framework,
            proc=proc,
            health_path=(fw_cfg.get("http_server") or {}).get("health_path"),
            startup_errors=startup_errors,
        )
        # Time-to-ready (process start -> health pass) captures the cold-start
        # cost, which for compile-on serving includes graph compilation. The
        # compile-on vs compile-off delta in this number is the compile cost.
        server_startup_s = round(time.time() - startup_t0, 2)
        bench_cfg = _merge_nested(
            _benchmark_config(config, case), fw_cfg.get("benchmark", {})
        )
        # One numbering for everything this server is sent (see _request_case).
        inputs = itertools.count()
        warmup_t0 = time.time()
        warmup_lats, warmup_steady = _run_warmups(
            base_url, case, framework, config, bench_cfg, inputs
        )
        warmup_s = round(time.time() - warmup_t0, 2)

        if MODE_SINGLE_E2E in modes:
            single_result = run_single_request(
                base_url, case, framework, log_dir, config, bench_cfg, inputs=inputs
            )
            # Keep the warmup curve next to the measurement: it is the evidence
            # that the measured window opened at steady state, and when it did
            # not, it is the first place to look.
            if isinstance(single_result.get("metrics"), dict):
                if warmup_lats:
                    single_result["metrics"]["warmup_latencies_s"] = [
                        round(x, 3) for x in warmup_lats
                    ]
                # The measured-shape curve is the one that says whether the
                # measured window opened at steady state; the reduced-step
                # curve above cannot, and reading it as if it could is what
                # made the convergence check vacuous in the first place.
                if warmup_steady:
                    single_result["metrics"]["warmup_steady_latencies_s"] = [
                        round(x, 3) for x in warmup_steady
                    ]
        if MODE_THROUGHPUT in modes:
            throughput_result = run_throughput(
                base_url, case, framework, config, bench_cfg, log_dir, inputs
            )

    except Exception as e:
        message = str(e)
        if checkpoint_errors:
            # The framework's own error is three layers downstream of this. On
            # sglang a missing shard becomes "Native Diffusers fallback ...
            # cannot honor tp_size=2", which reads as "no native implementation
            # for this model" and sent me looking in entirely the wrong place.
            message = (
                f"{message} -- but the server first failed to READ the "
                f"checkpoint, which is the real cause: {checkpoint_errors[0]}"
            )
        print(f"  ERROR: {message}")
        if MODE_SINGLE_E2E in modes:
            single_result = _base_result(case, framework, MODE_SINGLE_E2E)
            single_result["error"] = message
        if MODE_THROUGHPUT in modes:
            throughput_result = _base_result(case, framework, MODE_THROUGHPUT)
            throughput_result["error"] = str(e)
    finally:
        if proc:
            kill_server(proc)
        if log_thread:
            log_thread.join(timeout=5)
        log_fh.close()

    # Attach cold-start / warmup timing (incl. compile) to whichever results ran.
    for _result in (single_result, throughput_result):
        if isinstance(_result, dict):
            metrics = _result.setdefault("metrics", {})
            if server_startup_s is not None:
                metrics["server_startup_s"] = server_startup_s
            if warmup_s is not None:
                metrics["warmup_s"] = warmup_s
            # A cell that loaded a component through the native fallback is not
            # measuring this framework's own implementation of it. Say so in the
            # result rather than leaving it in a server log nobody greps.
            if native_fallbacks:
                metrics["native_fallback_components"] = native_fallbacks[:8]
    if native_fallbacks:
        print(
            f"  WARNING: {framework} loaded {len(native_fallbacks)} component(s) "
            "through a native fallback -- this cell is not measuring its own "
            "implementation of them:"
        )
        for line in native_fallbacks[:8]:
            print(f"    {line}")

    return single_result, throughput_result


def _install_framework(fw_name: str, dry_run: bool = False) -> bool:
    """Install a comparison framework via the install script. Returns True on success."""
    if fw_name not in INSTALLABLE_FRAMEWORKS:
        return True
    if os.environ.get(SKIP_FRAMEWORK_INSTALL_ENV) == "1":
        print(f"  Skipping {fw_name} installation ({SKIP_FRAMEWORK_INSTALL_ENV}=1)")
        return True
    if not INSTALL_SCRIPT.exists():
        print(f"  WARNING: Install script not found at {INSTALL_SCRIPT}")
        return False
    if dry_run:
        print(f"  [DRY-RUN] Would install: bash {INSTALL_SCRIPT} {fw_name}")
        return True
    print(f"\n{'='*60}")
    print(f"Installing framework: {fw_name}")
    print(f"{'='*60}")
    ret = subprocess.run(
        ["bash", str(INSTALL_SCRIPT), fw_name],
        timeout=600,
    )
    if ret.returncode != 0:
        print(f"  WARNING: {fw_name} installation failed (exit {ret.returncode})")
        return False
    return True


def _framework_venv_path(fw_name: str) -> Path:
    return _framework_venv_root() / fw_name


def _framework_venv_root() -> Path:
    return Path(
        os.environ.get(
            "SGLANG_DIFFUSION_FRAMEWORK_VENV_ROOT",
            "/tmp/sglang-diffusion-framework-venvs",
        )
    )


def _framework_env(fw_name: str, env: dict[str, str]) -> dict[str, str]:
    if fw_name == "sglang":
        return _sglang_env(env)
    if fw_name not in INSTALLABLE_FRAMEWORKS:
        return env
    venv_path = _framework_venv_path(fw_name)
    bin_path = os.path.join(venv_path, "bin")
    framework_env = dict(env)
    framework_env["VIRTUAL_ENV"] = str(venv_path)
    framework_env["PATH"] = f"{bin_path}:{framework_env.get('PATH', '')}"
    _isolate_rocm_userspace(framework_env, Path(venv_path))
    return framework_env


def _sglang_env(env: dict[str, str]) -> dict[str, str]:
    """sglang's server environment: as given, or its venv's without PYTHONPATH, where a source tree would shadow it."""
    venv = _sglang_venv()
    if venv is None:
        return env
    sglang_env = {key: value for key, value in env.items() if key != "PYTHONPATH"}
    sglang_env["VIRTUAL_ENV"] = str(venv)
    sglang_env["PATH"] = f"{venv / 'bin'}:{env.get('PATH', '')}"
    return sglang_env


def _isolate_rocm_userspace(env: dict[str, str], venv_path: Path) -> None:
    """Run a ROCm-built venv on the ROCm it was built against, not the host image's SDK.

    sglang's ROCm images point ROCM_HOME, ROCM_PATH and LD_LIBRARY_PATH at their
    own SDK (ROCm 10), and /opt/rocm links to it. vLLM's +rocm723 wheels link torch
    against the system ROCm, so on that SDK its amdsmi fails to import (undefined
    symbol amdsmi_set_gpu_clk_range) and, past that, the first H3 request faults
    the GPU in hipBLASLt (MI355X, 2026-10-10). scripts/install_rocm_userspace.sh
    unpacks the matching release into <venv>/rocm. Without it, the venv at least
    loads its own amdsmi library.
    """
    rocm = venv_path / "rocm"
    if (rocm / "lib").is_dir():
        env["ROCM_HOME"] = env["ROCM_PATH"] = str(rocm)
        env["LD_LIBRARY_PATH"] = str(rocm / "lib")
        return
    smi = next(venv_path.glob("lib/python3*/site-packages/amdsmi/libamd_smi.so"), None)
    if smi is None:
        return
    env.pop("ROCM_HOME", None)
    env.pop("ROCM_PATH", None)
    env["LD_LIBRARY_PATH"] = str(smi.parent)


def _preflight_framework_command(
    framework: str, fw_cfg: dict, env: dict[str, str]
) -> None:
    required_args = fw_cfg.get("required_help_args") or []
    if framework != "vllm-omni" or not required_args:
        return
    server_bin = fw_cfg.get("server_bin") or env.get("VLLM_OMNI_SERVER_BIN") or "vllm"
    help_cmd = [server_bin, "serve"]
    if fw_cfg.get("use_omni_arg", True):
        help_cmd.append("--omni")
    help_cmd.append("--help=all")
    ret = subprocess.run(
        help_cmd,
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    output = f"{ret.stdout}\n{ret.stderr}"
    if ret.returncode != 0:
        tail = "\n".join(output.splitlines()[-20:])
        raise RuntimeError(f"{framework} CLI preflight failed: {tail}")
    missing = [arg for arg in required_args if arg not in output]
    if missing:
        raise RuntimeError(
            f"{framework} CLI preflight missing expected args: {', '.join(missing)}"
        )




def _write_run_artifact(
    output: str,
    results: list,
    throughput_results: list,
    *,
    partial: bool,
    **meta,
) -> dict:
    """Write the run artifact, including mid-run.

    Called after every framework so a finished measurement survives whatever
    happens to the ones after it -- a per-case `timeout` used to kill the
    process before anything was written, discarding 90 minutes of completed
    wan22 measurements. `partial` marks a checkpoint so a reader can tell an
    interrupted run from a complete one rather than assuming the missing
    frameworks were skipped.
    """
    data = dict(meta)
    data["results"] = results
    data["throughput_results"] = throughput_results
    data["partial"] = partial
    if not partial:
        # One hub round-trip per model, so only on the final write.
        data["model_revisions"] = _collect_model_revisions(results, throughput_results)
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    tmp = f"{output}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    # Atomic: a checkpoint must never leave a half-written file behind if the
    # timeout lands mid-write.
    os.replace(tmp, output)
    return data


def _collect_model_revisions(results: list[dict], throughput_results: list[dict]) -> dict:
    """Resolve each benchmarked model to the HF commit actually served.

    A run records framework versions but recorded only the model *id*, and an
    id is not a version: `nvidia/Cosmos3-Nano` was re-uploaded on 2026-08-26,
    so the same case measured 29s in July and 223s now. Without the revision
    that reads as a 7.7x regression instead of a different checkpoint, and
    every cross-run comparison is a guess.

    Best-effort: a model served from a local path, or an unreachable hub,
    records why rather than failing the run.
    """
    models = {
        str(entry.get("model"))
        for entry in list(results) + list(throughput_results)
        if entry.get("model")
    }
    revisions: dict[str, str] = {}
    for model in sorted(models):
        if os.path.isdir(model) or model.startswith("/"):
            revisions[model] = "local-path"
            continue
        try:
            from huggingface_hub import HfApi

            info = HfApi().model_info(model)
            revisions[model] = info.sha or "unknown"
        except Exception as exc:  # noqa: BLE001 - never fail a finished run
            revisions[model] = f"unresolved: {type(exc).__name__}"
    return revisions


def run_comparison(
    config: dict,
    case_ids: list[str] | None = None,
    frameworks: list[str] | None = None,
    modes: list[str] | None = None,
    sglang_profile: str | None = None,
    hardware_profile: str | None = None,
    run_id: str | None = None,
    port: int = DEFAULT_PORT,
    output: str = "comparison-results.json",
    dry_run: bool = False,
) -> dict:
    """Run all comparison cases, grouped by framework to minimize installs.

    Order: sglang first (already installed), then vllm-omni, then lightx2v.
    Each non-sglang framework is installed right before its cases run.
    """
    benchmark_env = _benchmark_env()
    if benchmark_env:
        os.environ.update(benchmark_env)
    else:
        os.environ.pop("TORCH_COMPILE_DISABLE", None)
    timestamp = datetime.now(timezone.utc).isoformat()
    commit_sha = _current_commit_sha()
    run_id = (
        run_id
        or os.environ.get("DIFFUSION_BENCH_RUN_ID")
        or os.environ.get("GITHUB_RUN_ID")
        or "local"
    )
    hardware_metadata = _collect_hardware_metadata()
    if hardware_profile:
        hardware_metadata["hardware_profile_override"] = hardware_profile

    # Resolve `status_by_hardware` once, here, against this box: a framework
    # classified unsupported/failed for THIS hardware leaves `case["frameworks"]`
    # and is never attempted, while the same cell stays runnable elsewhere.
    config, status_notes = apply_hardware_statuses(
        config, _hardware_profile_candidates(hardware_metadata)
    )
    for note in status_notes:
        print(f"  {note}")

    log_dir = Path("comparison-logs")
    log_dir.mkdir(exist_ok=True)

    modes = modes or [MODE_SINGLE_E2E]
    invalid_modes = sorted(set(modes) - {MODE_SINGLE_E2E, MODE_THROUGHPUT})
    if invalid_modes:
        raise ValueError(f"Unknown benchmark mode(s): {invalid_modes}")

    if MODE_THROUGHPUT in modes:
        opted_in = [c["id"] for c in config["cases"] if c.get("throughput")]
        skipped = [
            c["id"]
            for c in config["cases"]
            if not c.get("throughput") and (not case_ids or c["id"] in case_ids)
        ]
        if skipped:
            print(
                f"Throughput is opt-in per case; running it for {opted_in} "
                f"and skipping {len(skipped)} other case(s)."
            )

    fw_cases: dict[str, list[tuple[dict, dict]]] = {fw: [] for fw in FRAMEWORK_ORDER}

    for case in config["cases"]:
        if case_ids and case["id"] not in case_ids:
            continue
        for fw_name, fw_cfg in case["frameworks"].items():
            if frameworks and fw_name not in frameworks:
                continue
            resolved_fw_cfg = _resolve_framework_config(
                fw_name, fw_cfg, sglang_profile, hardware_metadata
            )
            if fw_name not in fw_cases:
                fw_cases[fw_name] = []
            fw_cases[fw_name].append(
                (_case_with_profile_request_extra(case, fw_name, resolved_fw_cfg), resolved_fw_cfg)
            )

    results = []
    throughput_results = []
    installed_fws: set[str] = set()

    # Static run metadata, built once so every checkpoint carries it.
    artifact_meta = {
        "timestamp": timestamp,
        "commit_sha": commit_sha,
        "run_id": run_id,
        "hardware": hardware_metadata,
        "sglang_runtime": _collect_sglang_runtime_metadata(),
        "framework_runtime": _collect_framework_runtime_metadata(),
        "benchmark_env": benchmark_env,
        "benchmark_framework_args": {
            "vllm-omni": _vllm_torch_compile_args(),
            "lightx2v": {"config": _lightx2v_torch_compile_config()},
            "fastvideo": fastvideo_client.COMPILE_OFF_ARGS if _torch_compile_disabled() else [],
        },
        "torch_compile_disabled": _torch_compile_disabled(),
        "benchmark_modes": modes,
        "requested_sglang_profile": _requested_sglang_profile(sglang_profile),
        "request_inputs": REQUEST_INPUTS,
    }

    for fw_name in FRAMEWORK_ORDER:
        pairs = fw_cases.get(fw_name, [])
        if not pairs:
            continue

        # Install framework if needed (once per framework)
        if fw_name not in installed_fws and fw_name in INSTALLABLE_FRAMEWORKS:
            if not _install_framework(fw_name, dry_run):
                # Skip all cases for this framework
                for case, pair_fw_cfg in pairs:
                    case_for_fw = _case_for_framework(case, pair_fw_cfg)
                    case_modes = _modes_for_case(case, modes)
                    if MODE_SINGLE_E2E in case_modes:
                        result = _base_result(case_for_fw, fw_name, MODE_SINGLE_E2E)
                        result["error"] = f"{fw_name} installation failed"
                        results.append(result)
                    if MODE_THROUGHPUT in case_modes:
                        result = _base_result(case_for_fw, fw_name, MODE_THROUGHPUT)
                        result["error"] = f"{fw_name} installation failed"
                        throughput_results.append(result)
                continue
            installed_fws.add(fw_name)

        for case, fw_cfg in pairs:
            print(f"\n{'='*60}")
            print(f"Case: {case['id']} | Model: {case['model']} | Framework: {fw_name}")
            print(f"{'='*60}")

            if dry_run:
                case_for_fw = _case_for_framework(case, fw_cfg)
                dry_fw_cfg = dict(fw_cfg)
                dry_fw_cfg["_skip_model_path_resolution"] = True
                cmd = build_server_cmd(fw_name, case_for_fw, dry_fw_cfg, port)
                case_for_fw["_server_command"] = shlex.join(cmd)
                print(f"  [DRY-RUN] Would run: {shlex.join(cmd)}")
                if fw_name in INSTALLABLE_FRAMEWORKS:
                    print(f"  [DRY-RUN] venv: {_framework_venv_path(fw_name)}")
                case_modes = _modes_for_case(case, modes)
                if MODE_SINGLE_E2E in case_modes:
                    result = _base_result(case_for_fw, fw_name, MODE_SINGLE_E2E)
                    result["error"] = "dry-run"
                    results.append(result)
                if MODE_THROUGHPUT in case_modes:
                    result = _base_result(case_for_fw, fw_name, MODE_THROUGHPUT)
                    result["error"] = "dry-run"
                    throughput_results.append(result)
                continue

            single_result, throughput_result = run_case_framework(
                case, fw_name, fw_cfg, _modes_for_case(case, modes), port, log_dir, config
            )
            if single_result is not None:
                results.append(single_result)
            if throughput_result is not None:
                throughput_results.append(throughput_result)

            # Checkpoint after every framework. The artifact used to be written
            # only at the very end, so when the per-case `timeout` fired on
            # wan22 -- 90 minutes in, with sglang and vLLM-Omni both measured --
            # the process was killed before writing and every one of those
            # measurements was lost. A finished measurement should survive
            # whatever happens to the ones after it.
            _write_run_artifact(
                output, results, throughput_results, partial=True, **artifact_meta
            )

            # Wait for GPU memory to clear
            print(f"  Waiting {GPU_CLEAR_WAIT}s for GPU memory to clear...")
            time.sleep(GPU_CLEAR_WAIT)

    output_data = _write_run_artifact(
        output, results, throughput_results, partial=False, **artifact_meta
    )
    print(f"\nResults written to {output}")

    # Print summary table
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for r in results:
        lat = f"{r['latency_s']:.2f}s" if r["latency_s"] else r.get("error", "N/A")
        print(f"  {r['case_id']:30s} | {r['framework']:12s} | {lat}")
    if throughput_results:
        print("\nTHROUGHPUT")
        for r in throughput_results:
            metrics = r.get("metrics", {})
            throughput = metrics.get("throughput_rps")
            value = (
                f"{throughput:.4f} req/s"
                if isinstance(throughput, (float, int))
                else r.get("error", "N/A")
            )
            print(f"  {r['case_id']:30s} | {r['framework']:12s} | {value}")

    return output_data


def _apply_throughput_overrides(
    config: dict,
    num_requests: int | None,
    max_concurrency: int | None,
    request_rate: str | None,
) -> dict:
    if num_requests is None and max_concurrency is None and request_rate is None:
        return config
    config = copy.deepcopy(config)
    throughput_overrides = {}
    if num_requests is not None:
        throughput_overrides["num_requests"] = num_requests
    if max_concurrency is not None:
        throughput_overrides["max_concurrency"] = max_concurrency
    if request_rate is not None:
        throughput_overrides["request_rate"] = request_rate

    throughput_cfg = config.setdefault("benchmark_defaults", {}).setdefault(
        "throughput", {}
    )
    throughput_cfg.update(throughput_overrides)
    for case in config.get("cases", []):
        case.setdefault("benchmark", {}).setdefault("throughput", {}).update(
            throughput_overrides
        )
        for fw_cfg in case.get("frameworks", {}).values():
            fw_cfg.setdefault("benchmark", {}).setdefault("throughput", {}).update(
                throughput_overrides
            )
    return config


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Cross-framework diffusion serving comparison benchmark"
    )
    parser.add_argument(
        "--config",
        default=str(CONFIGS_PATH),
        help="Path to comparison_configs.json",
    )
    parser.add_argument(
        "--case-ids",
        nargs="+",
        default=None,
        help="Only run specific case IDs",
    )
    parser.add_argument(
        "--frameworks",
        nargs="+",
        default=None,
        help="Only run specific frameworks (sglang, vllm-omni, lightx2v)",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=[MODE_SINGLE_E2E],
        choices=[MODE_SINGLE_E2E, MODE_THROUGHPUT],
        help="Benchmark modes to run",
    )
    parser.add_argument(
        "--sglang-profile",
        default=None,
        help=(
            "Command profile to use from each case's command_profiles. "
            "Defaults to SGLANG_BENCH_SGLANG_PROFILE, SGLANG_BENCH_PROFILE, "
            "then hardware auto-selection and 'default'. Other frameworks can "
            "use DIFFUSION_BENCH_<FRAMEWORK>_PROFILE or "
            "DIFFUSION_BENCH_FRAMEWORK_PROFILE."
        ),
    )
    parser.add_argument(
        "--hardware-profile",
        default=None,
        help=(
            "Hardware class override for SGLang profile auto-selection "
            "(for example h100 or h200). Defaults to "
            f"{HARDWARE_PROFILE_ENV}, GPU_CONFIG, RUNNER_LABELS, then nvidia-smi."
        ),
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Stable identifier to record in the output JSON",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="Server port",
    )
    parser.add_argument(
        "--output",
        default="comparison-results.json",
        help="Output JSON path",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse config and print commands without launching servers",
    )
    parser.add_argument(
        "--throughput-num-requests",
        type=int,
        default=None,
        help="Override benchmark_defaults.throughput.num_requests",
    )
    parser.add_argument(
        "--throughput-max-concurrency",
        type=int,
        default=None,
        help="Override benchmark_defaults.throughput.max_concurrency",
    )
    parser.add_argument(
        "--throughput-request-rate",
        default=None,
        help="Override benchmark_defaults.throughput.request_rate",
    )

    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)
    config = _apply_throughput_overrides(
        config,
        args.throughput_num_requests,
        args.throughput_max_concurrency,
        args.throughput_request_rate,
    )

    print(f"Loaded {len(config['cases'])} comparison case(s) from {args.config}")

    output_data = run_comparison(
        config=config,
        case_ids=args.case_ids,
        frameworks=args.frameworks,
        modes=args.modes,
        sglang_profile=args.sglang_profile,
        hardware_profile=args.hardware_profile,
        run_id=args.run_id,
        port=args.port,
        output=args.output,
        dry_run=args.dry_run,
    )

    # Exit with non-zero if any case had an error
    errors = [
        r
        for r in output_data.get("results", [])
        + output_data.get("throughput_results", [])
        if r.get("error")
    ]
    if errors and not args.dry_run:
        print(f"\n{len(errors)} case(s) had errors:")
        for e in errors:
            print(f"  {e['case_id']} ({e['framework']}): {e['error']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
