#!/usr/bin/env python3
"""Check one InferenceX VideoGenX sweep run against the published cells. Needs no GPU.

For every deployment in the run's `video-sweep-manifest`, read the newest
`h3-results-<run>-<attempt>-<fingerprint>` bundle (JSON members only, no media),
and compare its client-ready P50 with the cell published on
inferencex.semianalysis.com for the same model, resolution, steps, precision,
hardware, engine, GPU count and concurrency (lossless cells only: the site's
default view). A cell is flagged when it is slower than the
published one by more than --threshold-pct, when any request was not valid,
when an attested engine's work attestation is missing or invalid, when the
cell failed, or when its bundle is missing.

  python3 scripts/vgx/check_sweep.py 48685622540
  python3 scripts/vgx/check_sweep.py 48685622540 --threshold-pct 1 --json out.json

Exit status: 0 no flagged cell, 1 at least one flagged cell, 2 run not finished
(unless --allow-incomplete). Needs an authenticated `gh` CLI.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

REPO = "SemiAnalysisAI/InferenceX"
VIEW_API = "https://inferencex.semianalysis.com/api/v1/views/video"
BUNDLE = re.compile(r"h3-results-([0-9]+)-([0-9]+)-([0-9a-f]{64})")
# InferenceX attests only these engines' server logs (video_artifacts.UNATTESTED).
UNATTESTED = frozenset({"vllm-omni"})
BUNDLE_MEMBERS = ("manifest.json", "serving-smoke.json")


def gh_api(path: str, *extra: str) -> str:
    return subprocess.run(
        ["gh", "api", *extra, path], check=True, capture_output=True, text=True
    ).stdout


def run_artifacts(repo: str, run_id: str) -> list[dict]:
    out = gh_api(
        f"repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100",
        "--paginate",
        "-q",
        ".artifacts[]",
    )
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def fetch_members(repo: str, artifact: dict, cache: Path, members: tuple[str, ...]) -> Path:
    """Extract ``members`` (and anything they need later) of one artifact into ``cache``."""
    dest = cache / artifact["name"]
    if (dest / ".complete").exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    archive = cache / f"{artifact['id']}.zip"
    with archive.open("wb") as stream:
        subprocess.run(
            ["gh", "api", f"repos/{repo}/actions/artifacts/{artifact['id']}/zip"],
            check=True,
            stdout=stream,
        )
    with zipfile.ZipFile(archive) as bundle:
        names = set(bundle.namelist())
        wanted = [m for m in members if m in names]
        if "serving-smoke.json" in wanted:
            smoke = json.loads(bundle.read("serving-smoke.json"))
            wanted += [
                cell["attestation"]["path"]
                for cell in smoke.get("cells", [])
                if isinstance(cell.get("attestation"), dict)
                and cell["attestation"].get("path") in names
            ]
        for name in wanted:
            parts = PurePosixPath(name).parts
            if PurePosixPath(name).is_absolute() or ".." in parts:
                raise ValueError(f"{artifact['name']}: refusing member path {name!r}")
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bundle.read(name))
    archive.unlink()
    (dest / ".complete").touch()
    return dest


def hardware_key(runner: str) -> str:
    """`cluster:h200-dgxc` -> `h200`: the site's hardware key is the runner's SKU."""
    return runner.rpartition(":")[2].split("-")[0]


def view(params: dict[str, str]) -> dict:
    url = f"{VIEW_API}?{urllib.parse.urlencode({'view': 'overview', **params})}"
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310 - fixed https host
        return json.loads(response.read())


def cell_key(model: str, width: int, height: int, steps: int, precision: str, hw: str, engine: str,
             gpus: int, conc: int) -> tuple:
    return (model, f"{width}×{height}", int(steps), precision, hw, engine, int(gpus), int(conc))


def published_cells() -> dict[tuple, dict]:
    """Every published lossless cell of every workload and precision, keyed like ``cell_key``.

    The view returns one workload and precision at a time; the newest publication wins.
    """
    index: dict[tuple, dict] = {}
    options = view({})["options"]
    for workload in options["workloads"]:
        for precision in options["precisions"]:
            payload = view({"r_workload": workload["key"], "r_prec": precision, "r_optimal": "0"})
            for cell in payload["cells"]:
                point, meta = cell["point"], cell["metadata"]
                width, _, height = meta["resolution"].partition("×")
                key = cell_key(
                    meta["model"], int(width), int(height), meta["steps"], meta["precision"],
                    point["hardwareKey"], meta["engine"], point["participating"], point["concurrency"],
                )
                if key not in index or point["publishedAt"] > index[key]["publishedAt"]:
                    index[key] = point
    return index


def read_bundle(bundle: Path) -> list[dict]:
    """One entry per concurrency: status, P50, completion and attestation outcome."""
    smoke = json.loads((bundle / "serving-smoke.json").read_text())
    plan = smoke.get("plan") or {}
    generation = plan.get("generation") or {}
    image = json.loads((bundle / "manifest.json").read_text()).get("runtime", {}).get("image")
    cells = []
    for cell in smoke["cells"]:
        attestation = None
        reference = cell.get("attestation")
        if isinstance(reference, dict):
            path = bundle / reference["path"]
            record = json.loads(path.read_text()) if path.exists() else {}
            failed = [
                check["name"] for check in record.get("server", {}).get("checks", [])
                if check.get("status") == "failed"
            ] + sorted({
                check["name"] for request in record.get("requests", [])
                for check in request.get("checks", []) if check.get("status") == "failed"
            })
            attestation = {
                "valid": reference.get("valid") is True and record.get("valid") is True,
                "failed_checks": failed,
            }
        serving = (cell.get("metrics") or {}).get("serving") or {}
        cells.append({
            "concurrency": cell["concurrency"],
            "status": cell.get("status"),
            "failures": smoke.get("failures") or [],
            "p50": (serving.get("client_ready_latency_seconds") or {}).get("p50"),
            "completion": cell["completion"],
            "attestation": attestation,
            "model": plan.get("model_id"),
            "width": generation.get("width"),
            "height": generation.get("height"),
            "steps": generation.get("num_inference_steps"),
            "engine": smoke.get("engine") or {},
            "image": image,
        })
    return cells


def judge(row: dict, measured: dict | None, published: dict | None, threshold_pct: float,
          missing: str = "missing bundle") -> dict:
    """The table line for one deployment and concurrency, with the reasons it is flagged."""
    line = {
        "deployment": f"{row['model-prefix']} {hardware_key(row['runner'])} {row['framework']} "
        f"{row['precision']} {row['gpus']} GPU",
        "recipe": row["srt-recipe"],
        "concurrency": measured["concurrency"] if measured else None,
        "p50": measured["p50"] if measured else None,
        "published_p50": published["p50"] if published else None,
        "published_runtime": published["runtime"][:8] if published else None,
        "published_run": published["runId"] if published else None,
        "delta_pct": None,
        "valid": None,
        "attestation": None,
        "flags": [],
    }
    if measured is None:
        line["flags"].append(missing)
        return line
    if measured["status"] != "complete" or measured["p50"] is None:
        line["flags"].append(f"cell {measured['status']}: " + "; ".join(measured["failures"][:3]))
        return line
    done = measured["completion"]
    line["valid"] = f"{done['valid']}/{done['scheduled']}"
    if done["valid"] != done["scheduled"] or done.get("failed"):
        line["flags"].append("invalid requests")
    attestation = measured["attestation"]
    if row["framework"] in UNATTESTED:
        line["attestation"] = "n/a"
    elif attestation is None:
        line["attestation"] = "missing"
        line["flags"].append("attestation missing")
    else:
        line["attestation"] = "valid" if attestation["valid"] else "INVALID"
        if not attestation["valid"]:
            line["flags"].append("attestation failed: " + ", ".join(attestation["failed_checks"][:6]))
    if published is None:
        line["note"] = "no published cell"
    else:
        line["delta_pct"] = round(100 * (measured["p50"] / published["p50"] - 1), 2)
        if line["delta_pct"] > threshold_pct:
            line["flags"].append(f"slower by {line['delta_pct']}%")
    return line


def check(run_id: str, repo: str, cache: Path, threshold_pct: float, published: dict | None = None,
          jobs: int = 4) -> dict:
    run = json.loads(gh_api(f"repos/{repo}/actions/runs/{run_id}"))
    artifacts = [a for a in run_artifacts(repo, run_id) if not a.get("expired")]
    by_name = {a["name"]: a for a in artifacts}
    if "video-sweep-manifest" not in by_name:
        raise SystemExit(f"run {run_id} has no video-sweep-manifest artifact (not a full video sweep?)")
    sweep = json.loads(
        (fetch_members(repo, by_name["video-sweep-manifest"], cache, ("sweep_manifest.json",))
         / "sweep_manifest.json").read_text()
    )
    rows = sweep["matrix"].get("single_node", {}).get("video", [])
    attempt = int(sweep["run-attempt"])
    newest: dict[str, dict] = {}
    for artifact in artifacts:
        match = BUNDLE.fullmatch(artifact["name"])
        if match and match[1] == str(run_id) and int(match[2]) <= attempt:
            if match[3] not in newest or int(match[2]) > int(BUNDLE.fullmatch(newest[match[3]]["name"])[2]):
                newest[match[3]] = artifact
    if published is None:
        published = published_cells()
    present = [newest[row["recipe-fingerprint"]] for row in rows if row["recipe-fingerprint"] in newest]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        bundles = dict(zip(
            (a["name"] for a in present),
            pool.map(lambda a: fetch_members(repo, a, cache, BUNDLE_MEMBERS), present),
        ))
    missing = "missing bundle" if run["status"] == "completed" else "no bundle yet (run in progress)"
    lines = []
    for row in rows:
        artifact = newest.get(row["recipe-fingerprint"])
        if artifact is None:
            lines.append(judge(row, None, None, threshold_pct, missing=missing))
            continue
        bundle = bundles[artifact["name"]]
        if not (bundle / "serving-smoke.json").exists():
            lines.append(judge(row, None, None, threshold_pct, missing="bundle has no serving-smoke.json"))
            continue
        for measured in read_bundle(bundle):
            key = cell_key(
                measured["model"], measured["width"], measured["height"], measured["steps"],
                row["precision"], hardware_key(row["runner"]), row["framework"], row["gpus"],
                measured["concurrency"],
            )
            line = judge(row, measured, published.get(key), threshold_pct)
            line["image"] = measured["image"]
            line["engine_revision"] = (measured["engine"].get("revision") or "")[:8]
            lines.append(line)
    return {
        "run_id": str(run_id),
        "run_url": run["html_url"],
        "title": run["display_title"],
        "status": run["status"],
        "conclusion": run["conclusion"],
        "sweep_head": sweep["head"],
        "sweep_attempt": attempt,
        "threshold_pct": threshold_pct,
        "cells": lines,
        "flagged": sum(bool(line["flags"]) for line in lines),
    }


def render(report: dict) -> str:
    def seconds(value):
        return "—" if value is None else f"{value:.2f}"

    out = [
        f"Run {report['run_id']} ({report['title']}): {report['status']}/{report['conclusion']}, "
        f"head {report['sweep_head'][:8]}, attempt {report['sweep_attempt']}",
        f"{report['run_url']}",
        "",
        "| Deployment | Engine rev | P50 (s) | Published P50 (s) | Published rev | Change | Valid | Attestation | Flag |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for line in report["cells"]:
        change = "—" if line["delta_pct"] is None else f"{line['delta_pct']:+.2f}%"
        flag = "🔴 " + "; ".join(line["flags"]) if line["flags"] else line.get("note", "")
        out.append(
            f"| {line['deployment']} | {line.get('engine_revision') or '—'} | {seconds(line['p50'])} | "
            f"{seconds(line['published_p50'])} | {line['published_runtime'] or '—'} | {change} | "
            f"{line['valid'] or '—'} | {line['attestation'] or '—'} | {flag} |"
        )
    out += ["", f"{report['flagged']} of {len(report['cells'])} cells flagged "
            f"(slower than published by more than {report['threshold_pct']}%, invalid requests, "
            "attestation, failed cell, or missing bundle)."]
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_id")
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--threshold-pct", type=float, default=1.0)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/dbf-vgx-sweeps")
    parser.add_argument("--json", type=Path, help="also write the report as JSON")
    parser.add_argument("--jobs", type=int, default=4, help="bundles downloaded at once")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="check a run that has not finished; missing bundles are reported")
    args = parser.parse_args()
    run = json.loads(gh_api(f"repos/{args.repo}/actions/runs/{args.run_id}"))
    if run["status"] != "completed" and not args.allow_incomplete:
        print(f"run {args.run_id} is {run['status']}; rerun when it completes or pass --allow-incomplete")
        return 2
    report = check(args.run_id, args.repo, args.cache / str(args.run_id), args.threshold_pct, jobs=args.jobs)
    print(render(report))
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
    return 1 if report["flagged"] else 0


if __name__ == "__main__":
    sys.exit(main())
