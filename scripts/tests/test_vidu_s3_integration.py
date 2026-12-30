#!/usr/bin/env python3
"""Offline tests for Vidu S3 synthetic media staging, server cmd, and request payloads."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from diffusion_bench import run_comparison as rc  # noqa: E402
from diffusion_bench import vidu_s3_client as vc  # noqa: E402

fail = 0


def check(name, cond, detail=""):
    global fail
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{(' -- ' + str(detail)[:300]) if detail and not cond else ''}")
    if not cond:
        fail = 1


os.environ[rc.DISABLE_TORCH_COMPILE_ENV] = "0"
cfg = json.loads((ROOT / "configs" / "comparison_configs.json").read_text())
case = next(c for c in cfg["cases"] if c["id"] == "vidu_s3_avatar_mini_1gpu")

# 1. Distinct synthetic portrait + WAV per request variant
r0 = rc._request_case(case, 0)
r1 = rc._request_case(case, 1)
m0 = vc.ensure_vidu_s3_media(r0)
m1 = vc.ensure_vidu_s3_media(r1)
check("portrait files exist and differ across request variants",
      Path(m0["image_path"]).is_file() and Path(m1["image_path"]).is_file()
      and Path(m0["image_path"]).read_bytes() != Path(m1["image_path"]).read_bytes())
check("driving WAV files exist and differ across request variants",
      Path(m0["audio_path"]).is_file() and Path(m1["audio_path"]).is_file()
      and Path(m0["audio_path"]).read_bytes() != Path(m1["audio_path"]).read_bytes())

# 2. SGLang payload carries input_reference, audio_path, x264_preset, output_compression and omits None fields
p0 = rc._build_sglang_payload(r0, cfg)
p1 = rc._build_sglang_payload(r1, cfg)
check("sglang payload carries distinct media paths and prompt tags",
      p0["input_reference"] != p1["input_reference"]
      and p0["audio_path"] != p1["audio_path"]
      and "(take 00)" in p0["prompt"] and "(take 01)" in p1["prompt"], p0)
check("sglang payload drops null size/steps and sets x264 ultrafast CRF 18",
      "num_inference_steps" not in p0 and "size" not in p0
      and p0.get("x264_preset") == "ultrafast" and p0.get("output_compression") == 63, p0)

# 3. vLLM-Omni launch command writes deploy YAML and passes --allowed-local-media-path
fw_cfg = rc._resolve_framework_config("vllm-omni", case["frameworks"]["vllm-omni"], None, {"hardware_profile_override": "b300"})
cmd = rc.build_server_cmd("vllm-omni", case, fw_cfg, 61234)
check("vllm-omni cmd passes --deploy-config and --allowed-local-media-path",
      "--deploy-config" in cmd and "--allowed-local-media-path" in cmd, cmd)
yaml_path = Path(cmd[cmd.index("--deploy-config") + 1])
check("deploy YAML file exists and sets avatar-mini with fp8_linear off",
      yaml_path.is_file() and "avatar-mini" in yaml_path.read_text() and "fp8_linear" in yaml_path.read_text())

# 4. vLLM-Omni realtime session.start payload
extra = rc._request_extra(r0, "vllm-omni", cfg)
ws_payload = vc.build_vllm_omni_realtime_payload(r0, m0, extra)
check("vllm-omni session.start carries model, 49 frames, 24 fps, backbone_resolution=512, and local media paths",
      ws_payload.get("type") == "session.start"
      and ws_payload.get("model") == "vidu-s3-mini"
      and ws_payload.get("num_frames") == 49
      and ws_payload.get("fps") == 24
      and ws_payload.get("extra_params", {}).get("backbone_resolution") == "512"
      and ws_payload.get("extra_params", {}).get("image_path") == m0["image_path"]
      and ws_payload.get("extra_params", {}).get("audio_path") == m0["audio_path"],
      ws_payload)

sys.exit(fail)
