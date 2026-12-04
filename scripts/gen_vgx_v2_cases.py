#!/usr/bin/env python3
"""Write the InferenceX VideoGenX v2 case files from its two workload specs.

    for f in h3-v2.yaml wan22-v2.yaml; do
      gh api "repos/SemiAnalysisAI/InferenceX/contents/video-generation/specs/$f?ref=a4f3824426522bba34abf45c2d175ce2d8908005" \
        -H 'Accept: application/vnd.github.raw' > "<dir>/$f"
    done
    python3 scripts/gen_vgx_v2_cases.py <dir>
    python3 scripts/build_benchmark_config.py

Writes configs/benchmark/cases/video/{minimax_h3,wan22}_vgx_v2_{1,2,4,8}gpu.json and appends them to
_order.json. Each case carries the set's warmup and 20 measured (prompt, seed) pairs as `prompt_set`;
only sglang and vLLM-Omni run. Profiles this script does not name (candidate arms added by hand) are
kept from the existing file.
"""
import argparse
import hashlib
import json
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CASES = REPO / "configs" / "benchmark" / "cases"
INFX_REPO = "SemiAnalysisAI/InferenceX"
INFX_COMMIT = "a4f3824426522bba34abf45c2d175ce2d8908005"  # PR #5309, merged 2026-12-02
RECIPES = "inferencex-e2e/benchmarks/single_node/srt-slurm-recipes"
GPU_COUNTS = (1, 2, 4, 8)
HARDWARE = ("h200", "b200")
RUN = ("sglang", "vllm-omni")
NOT_RUN = {"status": "not_run", "reason": "VGX v2 comparison: sglang vs vLLM-Omni only"}
# sglang has no CRF field: CRF = int((1 - output_compression / 100) * 51), as VideoGenX maps it.
SGLANG_OUTPUT_COMPRESSION = {18: 63}
# VGX's environment: no allocator override, so PyTorch's default; the harness runner exports expandable_segments:True.
ALLOC = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"}
OMNI_ENV = {
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "OMNI_DIFFUSION_PROMPT_EMBED_CACHE": "0",
    "VLLM_OMNI_VIDEO_SYNC_TIMEOUT": "14400",
    **ALLOC,
}
SGLANG_REF = "per arm: a source tree (DBF_SGLANG_PYTHONPATH) or a pip release (DBF_SGLANG_VENV); VGX ran v0.5.23 (297e54fd)"
OMNI_REF = "per arm venv root (DBF_VENV_ROOT): vLLM-Omni 0.34.0 or 0.32.0; VGX ran v0.32.0 (5917730a)"
# Last commit to each model's recipe files at INFX_COMMIT (gh api commits?path=...&sha=INFX_COMMIT).
RECIPE_COMMIT = {
    "h3": ("a7961887d88460d94baa1d0a3adbad2ad238d9af", "2026-11-25"),
    "wan22": (INFX_COMMIT, "2026-12-02"),
}


def plan_sha256(spec: dict, set_id: str) -> str:
    """VideoGenX's plan_sha256 (specs/video_spec.py plan_for + canonical_json_bytes), for a schema 2 set."""
    prompts, chosen = spec["prompts"], spec["sets"][set_id]

    def resolved(case):
        prompt = prompts[case["prompt"]]
        return {
            "case_id": case["case_id"],
            "prompt": prompt["text"],
            "seed": case["seed"],
            "requires_motion": prompt["requires_motion"],
            "requires_sound": prompt["requires_sound"],
        }

    plan = {
        "model_id": spec["model"]["id"],
        "model_revision": spec["model"]["revision"],
        "generation": spec["generation"],
        "plan_id": chosen["plan_id"],
        "cases": [resolved(case) for case in chosen["cases"]],
        "repetitions": chosen["repetitions"],
        "warmup_runs": chosen["warmup_runs"],
        "warmup_case": resolved(chosen["warmup_case"]),
        "schema_version": 2,
        "fairness": spec["fairness"],
    }
    data = json.dumps(plan, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def prompt_set(spec: dict, spec_file: str, set_id: str) -> dict:
    chosen = spec["sets"][set_id]
    if (chosen["repetitions"], chosen["warmup_runs"]) != (1, 1):
        raise SystemExit(f"{spec_file} {set_id}: the harness runs one warmup and one pass over the cases")

    def entry(case):
        return {"id": case["case_id"], "prompt": spec["prompts"][case["prompt"]]["text"], "seed": case["seed"]}

    return {
        "provenance": {
            "source": "InferenceX VideoGenX v2",
            "repo": INFX_REPO,
            "commit": INFX_COMMIT,
            "pr": 5309,
            "spec": f"video-generation/specs/{spec_file}",
            "set": set_id,
            "plan_id": chosen["plan_id"],
            "plan_sha256": plan_sha256(spec, set_id),
        },
        "warmup": entry(chosen["warmup_case"]),
        "cases": [entry(case) for case in chosen["cases"]],
    }


def recipe(model: str, engine: str, hw: str, name: str, n: int, note: str = "") -> dict:
    commit, date = RECIPE_COMMIT[model]
    return {
        "repo": INFX_REPO,
        "path": f"{RECIPES}/{model}/{engine}/{hw}-bf16/video/{name}.yaml",
        "commit": commit,
        "commit_date": date,
        "section": f"services.video-server.args, gpus_per_node={n}" + (f"; {note}" if note else ""),
    }


def encoding(spec: dict) -> tuple[dict, dict]:
    """(sglang request fields, vLLM-Omni video_codec_options) for the spec's libx264 contract."""
    enc = spec["fairness"]["encoding"]
    sglang = {"x264_preset": enc["preset"], "output_compression": SGLANG_OUTPUT_COMPRESSION[enc["crf"]]}
    return sglang, {"preset": enc["preset"], "crf": str(enc["crf"])}


def frameworks(sglang: dict, omni: dict) -> dict:
    scope = json.loads((REPO / "configs" / "benchmark" / "frameworks.json").read_text())["frameworks"]
    out = {fw: dict(NOT_RUN) for fw in scope}
    out["sglang"] = {"status": "supported", "command_profiles": sglang}
    out["vllm-omni"] = {"status": "supported", "command_profiles": omni}
    return out


def h3_case(spec: dict, n: int) -> dict:
    gen, rev = spec["generation"], spec["model"]["revision"]
    target = {
        "duration_seconds": gen["duration_seconds"],
        "aspect_ratio": gen["aspect_ratio"],
        "short_edge": min(gen["width"], gen["height"]),
    }
    sglang_enc, omni_codec = encoding(spec)
    steps = gen["num_inference_steps"]
    workload = prompt_set(spec, "h3-v2.yaml", "release-v2")
    sglang, omni = {}, {}
    for hw in HARDWARE:
        sglang[f"vgx-{hw}-{n}gpu"] = {
            "description": f"VGX v2 sglang recipe h3-sglang-agg-ulysses on {n}x{hw.upper()}: Ulysses {n}, conditioning cache off.",
            "hardware": [hw],
            "sglang_ref": SGLANG_REF,
            "num_gpus": n,
            "serve_args": (
                f"--model-type diffusion --model-variant fl2va --ulysses-degree {n} --tp-size 1 "
                f"--encoder-parallel auto --warmup-resolutions {gen['width']}x{gen['height']} "
                "--disable-conditioning-cache --performance-mode speed --enable-torch-compile false "
                f"--dit-cpu-offload false --revision {rev}"
            ),
            "extra_env": dict(ALLOC),
            "upstream_recipe": recipe("h3", "sglang", hw, "agg-ulysses", n),
            "notes": "The recipe's flags minus host/port/model path; --revision pins the spec's checkpoint "
            "(VGX serves that snapshot). The harness adds --num-gpus and --backend sglang.",
        }
        omni[f"vgx-{hw}-{n}gpu"] = {
            "description": f"VGX v2 vLLM-Omni recipe h3-vllm-omni-agg-ulysses on {n}x{hw.upper()}: USP {n}, "
            "text encoder TP and tiled VAE patch parallel across all GPUs, AdaLN cache off.",
            "hardware": [hw],
            "framework_ref": OMNI_REF,
            "num_gpus": n,
            "serve_args": (
                f"--trust-remote-code --task-type fl2va --num-gpus {n} --tensor-parallel-size 1 --usp {n} "
                f"--ring 1 --text-encoder-tp-size {n} --vae-patch-parallel-size {n} --vae-parallel-mode tile "
                '--vae-use-tiling --cache-config {"minimax_h3_adaln_cache":false} '
                f"--revision {rev}"
            ),
            "extra_env": dict(OMNI_ENV),
            "upstream_recipe": recipe("h3", "vllm-omni", hw, "agg-ulysses", n),
            "notes": "The recipe as written, env included (VLLM_OMNI_SERVER_STORAGE__PATH aside: the harness "
            "uses /v1/videos/sync). VGX serves an FL2VA-only view of the snapshot; --revision pins the same "
            "checkpoint here.",
        }
    return {
        "id": f"minimax_h3_vgx_v2_{n}gpu",
        "model": spec["model"]["id"],
        "model_revision": rev,
        "task": "text-to-video",
        "label": "MiniMax-H3 T2V+A (VGX v2)",
        "throughput": False,
        "prompt": workload["warmup"]["prompt"],
        "width": gen["width"],
        "height": gen["height"],
        "num_frames": gen["frame_count"],
        "seed": workload["warmup"]["seed"],
        "num_gpus": n,
        "fps": gen["fps"],
        "num_inference_steps": spec["fairness"]["schedule"]["sigma_points"],
        "framework_request_extra": {
            "sglang": {
                "task": "t2va",
                "conditions": [],
                "target": target,
                "flow_shift": gen["flow_shift"],
                "audio_flow_shift": gen["audio_flow_shift"],
                "num_frames": None,
                "fps": None,
                "num_inference_steps": steps,
                **sglang_enc,
                "_note": "VideoGenX's sglang request (evaluator/runner.py _payload): the target resolves frames "
                "and fps, which H3's sglang admission rejects from a caller. Encode libx264 "
                f"{omni_codec['preset']}/CRF {omni_codec['crf']} per the spec's fairness.encoding.",
            },
            "vllm-omni": {
                "flow_shift": gen["flow_shift"],
                "num_inference_steps": steps,
                "num_outputs_per_prompt": 1,
                "extra_params": {
                    "task": "t2va",
                    "target": target,
                    "audio_flow_shift": gen["audio_flow_shift"],
                    "video_codec_options": omni_codec,
                },
                "_note": "VideoGenX's vLLM-Omni request as sent: its video_codec_options replace Omni's "
                "default {preset: ultrafast, threads: 0}, so threads is not set.",
            },
        },
        "prompt_set": workload,
        "_note": f"InferenceX VideoGenX v2 H3 workload (h3-v2.yaml release-v2): {steps} denoising updates on the "
        f"spec's {spec['fairness']['schedule']['sigma_points']}-point grid (num_inference_steps counts grid "
        "points here, as in the other H3 cases), video/audio shift "
        f"{gen['flow_shift']}/{gen['audio_flow_shift']}, conditioning caches off server-side. One warmup on the "
        "set's warmup prompt, then one request per set entry; latency_s is the p50 of the 20, submit to the "
        "last MP4 byte. prompt and seed come from prompt_set per request.",
        "frameworks": frameworks(sglang, omni),
    }


# GPU count -> (CFG groups, Ulysses degree, recipe file); one GPU runs both branches in turn.
WAN_LAYOUT = {1: (1, 1, "agg-tp1"), 2: (2, 1, "agg-cfg2"), 4: (2, 2, "agg-cfg2-ulysses2"), 8: (2, 4, "agg-cfg2-ulysses4")}


def wan_case(spec: dict, n: int) -> dict:
    gen, rev = spec["generation"], spec["model"]["revision"]
    cfg, ulysses, name = WAN_LAYOUT[n]
    sglang_enc, omni_codec = encoding(spec)
    workload = prompt_set(spec, "wan22-v2.yaml", "release-v1")
    sglang, omni = {}, {}
    for hw in HARDWARE:
        if n == 1:
            sglang_recipe = recipe("wan22", "sglang", "h200", "agg-cfg2", n, "no 1-GPU sglang recipe: CFG parallel removed")
        else:
            sglang_recipe = recipe("wan22", "sglang", "h200", name, n, "" if hw == "h200" else "no b200 sglang recipe: the h200 one")
        sglang[f"vgx-{hw}-{n}gpu"] = {
            "description": f"VGX v2 sglang Wan2.2 layout on {n}x{hw.upper()}: CFG groups {cfg}, Ulysses {ulysses}, "
            "flow shift 12 at launch, conditioning cache off.",
            "hardware": [hw],
            "sglang_ref": SGLANG_REF,
            "num_gpus": n,
            "serve_args": (
                f"--model-type diffusion --cfg-parallel-size {cfg} --ulysses-degree {ulysses} --tp-size 1 "
                f"--encoder-parallel auto --flow-shift {gen['flow_shift']} "
                f"--warmup-resolutions {gen['width']}x{gen['height']} --disable-conditioning-cache "
                "--performance-mode speed --enable-torch-compile false --dit-cpu-offload false "
                f"--revision {rev}"
            ),
            "extra_env": dict(ALLOC),
            "upstream_recipe": sglang_recipe,
            "notes": "sglang reads the UniPC shift from --flow-shift and the expert boundary from the "
            "checkpoint's model_index.json (0.875), not from the request. The harness adds --num-gpus and "
            "--backend sglang.",
        }
        omni_hw = "b200" if n == 1 else hw
        omni[f"vgx-{hw}-{n}gpu"] = {
            "description": f"VGX v2 vLLM-Omni Wan2.2 recipe {name} on {n}x{hw.upper()}: CFG groups {cfg}, USP {ulysses}.",
            "hardware": [hw],
            "framework_ref": OMNI_REF,
            "num_gpus": n,
            "serve_args": (
                f"--num-gpus {n} --tensor-parallel-size 1 --cfg-parallel-size {cfg} --usp {ulysses} --ring 1 "
                + (f"--vae-patch-parallel-size {n} " if n > 1 else "")
                + "--vae-use-tiling --init-timeout 3600 --stage-init-timeout 3600 "
                f"--revision {rev}"
            ),
            "extra_env": dict(OMNI_ENV),
            "upstream_recipe": recipe(
                "wan22", "vllm-omni", omni_hw, name, n, "" if omni_hw == hw else f"no {hw} agg-tp1 recipe: the b200 one"
            ),
            "notes": "The recipe as written, env included (VLLM_OMNI_SERVER_STORAGE__PATH aside: the harness "
            "uses /v1/videos/sync).",
        }
    return {
        "id": f"wan22_vgx_v2_{n}gpu",
        "model": spec["model"]["id"],
        "model_revision": rev,
        "task": "text-to-video",
        "label": "Wan2.2 T2V A14B 720p (VGX v2)",
        "throughput": False,
        "prompt": workload["warmup"]["prompt"],
        "width": gen["width"],
        "height": gen["height"],
        "num_frames": gen["frame_count"],
        "seed": workload["warmup"]["seed"],
        "num_gpus": n,
        "fps": gen["fps"],
        "num_inference_steps": gen["num_inference_steps"],
        "guidance_scale": gen["guidance_scale"],
        "guidance_scale_2": gen["guidance_scale_2"],
        "negative_prompt": gen["negative_prompt"],
        "framework_request_extra": {
            "sglang": {
                "num_outputs_per_prompt": 1,
                **sglang_enc,
                "_note": "VideoGenX's sglang request (evaluator/runner.py _wan22_payload) minus flow_shift and "
                "boundary_ratio, which sglang takes at launch. Encode libx264 "
                f"{omni_codec['preset']}/CRF {omni_codec['crf']} per the spec's fairness.encoding.",
            },
            "vllm-omni": {
                "boundary_ratio": gen["boundary_ratio"],
                "flow_shift": gen["flow_shift"],
                "num_outputs_per_prompt": 1,
                "extra_params": {"video_codec_options": omni_codec},
                "_note": "VideoGenX's vLLM-Omni request as sent: its video_codec_options replace Omni's "
                "default {preset: ultrafast, threads: 0}, so threads is not set.",
            },
        },
        "prompt_set": workload,
        "_note": "InferenceX VideoGenX v2 Wan2.2 workload (wan22-v2.yaml release-v1, the prompts and seeds of "
        "h3-v2.yaml release-v2): 720p, 81 frames at 16 fps, 40 steps, guidance 4.0/3.0, boundary 0.875, "
        "flow shift 12, empty negative prompt, conditioning caches off server-side. One warmup on the set's "
        "warmup prompt, then one request per set entry; latency_s is the p50 of the 20, submit to the last "
        "MP4 byte. prompt and seed come from prompt_set per request.",
        "frameworks": frameworks(sglang, omni),
    }


def with_kept_profiles(case: dict, path: Path) -> dict:
    """`case` plus the profiles of the existing file that this script does not write."""
    if not path.exists():
        return case
    old = json.loads(path.read_text())["frameworks"]
    for fw in RUN:
        profiles = case["frameworks"][fw]["command_profiles"]
        for name, profile in (old[fw].get("command_profiles") or {}).items():
            profiles.setdefault(name, profile)
    return case


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec_dir", type=Path, help="directory holding h3-v2.yaml and wan22-v2.yaml")
    args = ap.parse_args()
    h3 = yaml.safe_load((args.spec_dir / "h3-v2.yaml").read_text())
    wan = yaml.safe_load((args.spec_dir / "wan22-v2.yaml").read_text())
    cases = [h3_case(h3, n) for n in GPU_COUNTS] + [wan_case(wan, n) for n in GPU_COUNTS]
    order_path = CASES / "_order.json"
    order = json.loads(order_path.read_text())
    for case in cases:
        path = CASES / "video" / f"{case['id']}.json"
        path.write_text(json.dumps(with_kept_profiles(case, path), indent=2, ensure_ascii=False) + "\n")
        print("wrote", path.relative_to(REPO))
        if case["id"] not in order["order"]:
            order["order"].append(case["id"])
    order_path.write_text(json.dumps(order, indent=2) + "\n")


if __name__ == "__main__":
    main()
