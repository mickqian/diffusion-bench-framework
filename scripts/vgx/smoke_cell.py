#!/usr/bin/env python3
"""Pre-PR smoke test of one InferenceX VideoGenX deployment: does the image still serve and attest?

Run it as root inside the image under test, on a GPU box with an InferenceX
checkout of the PR branch and the model already in an HF hub cache:

  python3 scripts/vgx/smoke_cell.py --inferencex /scratch/InferenceX \
      --config-key h3-bf16-h200-sglang-video --gpus 4 \
      --hf-cache /scratch/hf-cache --out /scratch/smoke/h3-g4

It binds the deployment with InferenceX's recipe binder and starts the server
with the bound `infx.bench video serve` command, unchanged. The client is
InferenceX's own `run_matrix`, called in-process with the bound plan cut to its
warmup and first --requests cases: the spec loader only accepts the full
20-prompt set, and nothing else in the client depends on the case count.
InferenceX's engine work attestation is then applied to the server log.

It passes when every request is valid and, for an attested engine, the
attestation (server checks and per-request checks) is valid. It catches format
breaks such as a server log that no longer carries the request parameters; it
is not a performance measurement.

The bound commands use the job paths /logs, /video-package, /infmax-workspace
and /hf-cache; this script links them to --out/logs, the checkout's
video-generation and inferencex-e2e, and --hf-cache. Run one at a time per box.
Exit status: 0 pass, 1 fail.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

UNATTESTED = frozenset({"vllm-omni"})
# rx devboxes point these at a read-only mount; the server writes remote-code modules there.
HF_CACHE_VARS = ("HF_HOME", "TRANSFORMERS_CACHE", "HUGGINGFACE_HUB_CACHE")


def master_entry(e2e: Path, key: str) -> dict:
    for path in sorted((e2e / "configs").glob("*-master.yaml")):
        master = yaml.safe_load(path.read_text())
        if key in master:
            return master[key]
    raise SystemExit(f"{key} is in no inferencex-e2e/configs/*-master.yaml")


def link_job_paths(targets: dict[str, Path]) -> None:
    for link, target in targets.items():
        path = Path(link)
        if path.is_symlink():
            path.unlink()
        elif path.exists():
            raise SystemExit(f"{link} exists and is not a symlink; refusing to replace it")
        path.symlink_to(target)


def wait_ready(server: subprocess.Popen, port: str, timeout: float) -> float | None:
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if server.poll() is not None:
            return None
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
                if response.status == 200:
                    return round(time.monotonic() - start, 1)
        except OSError:
            pass
        time.sleep(5)
    return None


def stop(server: subprocess.Popen) -> None:
    try:
        os.killpg(server.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        server.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
        server.wait()


def failed_checks(record: dict) -> list[str]:
    failed = [c["name"] for c in record["server"]["checks"] if c["status"] == "failed"]
    return failed + sorted({
        c["name"] for request in record["requests"] for c in request["checks"] if c["status"] == "failed"
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inferencex", type=Path, required=True, help="InferenceX checkout (the PR branch)")
    parser.add_argument("--config-key", required=True)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--hf-cache", type=Path, required=True, help="HF hub cache holding the model")
    parser.add_argument("--out", type=Path, required=True, help="new directory for logs and results")
    parser.add_argument("--requests", type=int, default=2, help="measured requests after the warmup")
    parser.add_argument("--cuda-visible-devices", help="default: the first --gpus devices")
    parser.add_argument("--ready-timeout", type=float, default=3600)
    args = parser.parse_args()

    checkout = args.inferencex.resolve()
    e2e, package = checkout / "inferencex-e2e", checkout / "video-generation"
    entry = master_entry(e2e, args.config_key)
    [scenario] = entry["scenarios"]["video-generation"]
    points = [p for p in scenario["search-space"] if p["gpus"] == args.gpus]
    if not points:
        raise SystemExit(f"{args.config_key} has no {args.gpus}-GPU point")
    point = points[0]
    sys.path[:0] = [str(e2e), str(package)]
    from evaluator import srt_selected  # noqa: E402 - from the checkout
    from evaluator.attestation import attest  # noqa: E402
    from infx.srt_slurm import video  # noqa: E402

    recipe = e2e / "benchmarks/single_node/srt-slurm-recipes" / entry["srt-recipe-dir"] / point["srt-recipe"]
    bound = video.prepare(recipe, {
        "IMAGE": entry["image"],
        "MODEL": entry["model"],
        "GPU_COUNT": str(point["gpus"]),
        "CONC_LIST": "1",
        "VIDEO_SPEC": scenario["spec"],
        "VIDEO_SET": scenario["set"],
        "HF_HUB_CACHE": "/hf-cache",
        "PRECISION": entry["precision"],
        "FRAMEWORK": entry["framework"],
        "RESULT_FILENAME": f"{args.config_key}-{point['gpus']}-smoke",
    }, root=e2e)
    [service] = bound["services"]
    workload = {k: str(v) for k, v in bound["benchmark"]["env"].items()}
    client_argv = bound["benchmark"]["command"].split()
    request_seconds = float(client_argv[client_argv.index("--request-seconds") + 1])
    model_path = Path(service["env"]["VIDEO_MODEL_PATH"].replace("/hf-cache", str(args.hf_cache.resolve()), 1))
    if not model_path.is_dir():
        raise SystemExit(f"model snapshot missing: {model_path} (the server runs with HF_HUB_OFFLINE=1)")
    plan = srt_selected.selected_plan(
        package / "specs" / scenario["spec"], scenario["set"], workload["VIDEO_PLAN_SHA256"]
    )
    smoke_plan = {**plan, "cases": plan["cases"][: args.requests]}

    out = args.out.resolve()
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=False)
    link_job_paths({"/logs": logs, "/video-package": package, "/infmax-workspace": e2e,
                    "/hf-cache": args.hf_cache.resolve()})
    base = {k: v for k, v in os.environ.items() if k not in HF_CACHE_VARS}
    base["HF_HOME"] = str(out / "hf-home")
    base["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices or ",".join(map(str, range(args.gpus)))

    result = {"config_key": args.config_key, "gpus": args.gpus, "image": entry["image"],
              "runtime_revision": service["env"].get("VIDEO_RUNTIME_REVISION"),
              "warmup_runs": plan["warmup_runs"], "requests": len(smoke_plan["cases"])}
    failures = []
    run = None
    with (logs / "server.log").open("wb") as log:
        server = subprocess.Popen(
            [*service["command"], *service["args"]], env={**base, **service["env"]}, cwd=logs,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            result["ready_seconds"] = wait_ready(server, workload["VIDEO_SERVER_PORT"], args.ready_timeout)
            if result["ready_seconds"] is None:
                failures.append(f"server not ready (exit {server.poll()})")
            else:
                os.environ.update(workload)
                srt_selected.run_matrix(
                    smoke_plan,
                    runtime=workload["VIDEO_RUNTIME"],
                    runtime_revision=workload["VIDEO_RUNTIME_REVISION"],
                    endpoint=f"http://127.0.0.1:{workload['VIDEO_SERVER_PORT']}",
                    output=logs / "video",
                    concurrencies=[1],
                    gpus=point["gpus"],
                    window_dir=logs / "windows",
                    request_seconds=request_seconds,
                )
                run = json.loads((logs / "video/gpu/c1/baseline/run.json").read_text())
        except Exception as error:  # noqa: BLE001 - any client failure is a smoke failure
            failures.append(f"client: {type(error).__name__}: {error}")
        finally:
            stop(server)

    if run is not None:
        summary = run["summary"]
        result.update({k: summary.get(k) for k in ("scheduled", "valid", "failed", "latency_median_seconds")})
        if not summary.get("scheduled") or summary.get("valid") != summary.get("scheduled"):
            failures.append(f"{summary.get('valid')}/{summary.get('scheduled')} requests valid")
        if entry["framework"] not in UNATTESTED:
            record = attest(entry["framework"], logs / "server.log", smoke_plan,
                            run.get("records") or [], entry["precision"])
            (out / "attestation.json").write_text(json.dumps(record, indent=1))
            result["attestation_valid"] = record["valid"]
            result["server_checks"] = {c["name"]: c["status"] for c in record["server"]["checks"]}
            if not record["valid"]:
                failures.append("attestation failed: " + ", ".join(failed_checks(record)))
    result["failures"] = failures
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(("PASS " if not failures else "FAIL ") + json.dumps(result))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
