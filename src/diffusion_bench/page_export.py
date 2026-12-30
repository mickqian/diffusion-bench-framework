"""Turn a merged benchmark result into the sections the Pages site reads.

The dated `scripts/export_pages_data_*.py` exporters each hardcode one run's
paths, labels, and hardware; they stay as the record of how a historical run was
published. This module is the parameterized version the recurring job uses: it
takes a merged artifact plus run metadata and produces the same section shape,
reading case labels from the config instead of a per-script dict.
"""

from __future__ import annotations

from typing import Any

from diffusion_bench.config_guard import apply_hardware_statuses, hardware_candidates
from diffusion_bench.tco import (
    case_modality_and_duration,
    compute_cell_tco,
    resolve_gpu_hourly_usd,
)

REPO_URL = "https://github.com/mickqian/diffusion-bench-framework"

FRAMEWORK_ORDER = ("sglang", "vllm-omni", "lightx2v", "trtllm-visual", "comfyui", "fastvideo")
FRAMEWORK_LABELS = {
    "sglang": "SGLang-Diffusion",
    "vllm-omni": "vLLM-Omni",
    "lightx2v": "LightX2V",
    "trtllm-visual": "TensorRT-LLM VisualGen",
    "comfyui": "ComfyUI",
    "fastvideo": "FastVideo",
}


def reproduce_link(path: str, commit: str | None) -> dict:
    """A run's script, pinned to the commit that ran it.

    Linking to main would drift: the script keeps changing, so a reader
    following the link months later would not see what produced these numbers.
    Falls back to main only when the run recorded no commit.
    """
    ref = commit if commit and commit != "unknown" else "main"
    return {
        "path": path,
        "ref": ref[:9] if ref != "main" else "main",
        "url": f"{REPO_URL}/blob/{ref}/{path}",
    }


def case_details(case: dict) -> str:
    shape = f"{case['width']}x{case['height']}"
    if case.get("num_frames"):
        shape += f"x{case['num_frames']}f"
    parts = [shape, f"{case['num_inference_steps']} steps"]
    if case.get("true_cfg_scale"):
        parts.append(f"true-cfg {case['true_cfg_scale']}")
    else:
        gs = case.get("guidance_scale")
        parts.append(f"cfg {gs:g}" if isinstance(gs, (int, float)) else "cfg ?")
    return " · ".join(parts)


def case_label(case: dict) -> str:
    """Display name with the case's GPU count, which a title must state (the
    same model runs as a 1-, 2- and 4-GPU case). Cases carry `label`; fall back
    to the id so a newly added case still publishes in an unattended run."""
    label = case.get("label") or case["id"]
    gpus = case.get("num_gpus")
    if not gpus:
        return label
    return f"{label} · {gpus} GPU{'' if gpus == 1 else 's'}"


def _rows_by_mode(merged: dict, mode: str) -> tuple[dict, dict]:
    key_field = "results" if mode == "single_e2e" else "throughput_results"
    ok_rows: dict[tuple[str, str], dict] = {}
    failed_rows: dict[tuple[str, str], str] = {}
    for row in merged.get(key_field, []):
        key = (row["case_id"], row["framework"])
        has_latency = isinstance(row.get("latency_s"), (int, float))
        has_qps = isinstance((row.get("metrics") or {}).get("throughput_rps"), (int, float))
        if row.get("error") or not (has_latency or has_qps):
            failed_rows[key] = row.get("error") or "no data recorded"
        else:
            ok_rows[key] = row
    return ok_rows, failed_rows


def _classify_cell(case_id: str, fw: str, ok_rows, failed_rows, config_cases) -> dict | None:
    """Non-OK cell dict, or None when the cell has a real measurement."""
    key = (case_id, fw)
    if key in failed_rows:
        return {"status": "failed", "reason": failed_rows[key]}
    if key in ok_rows:
        return None
    case_cfg = config_cases[case_id]
    statuses = case_cfg.get("report_framework_statuses") or {}
    reasons = case_cfg.get("report_framework_reasons") or {}
    cell = {"status": statuses.get(fw, "not_run")}
    if reasons.get(fw):
        cell["reason"] = reasons[fw]
    return cell


def _profile_of(row: dict) -> str:
    return (row.get("framework_metadata") or {}).get("profile") or "default"


def build_single_e2e_rows(
    merged: dict,
    config_cases: dict,
    case_order,
    *,
    gpu_hourly_usd: float | None = None,
) -> tuple[list, int, int]:
    ok_rows, failed_rows = _rows_by_mode(merged, "single_e2e")
    # A case that ran only in throughput mode has no single-request row to show.
    measured = {cid for (cid, _fw) in list(ok_rows) + list(failed_rows)}
    rows, wins, comparable = [], 0, 0
    for case_id in case_order:
        if case_id not in measured:
            continue
        cfg = config_cases[case_id]
        modality, video_duration_s = case_modality_and_duration(cfg)
        cells: dict[str, Any] = {}
        competitor_lat: dict[str, float] = {}
        for fw in FRAMEWORK_ORDER:
            override = _classify_cell(case_id, fw, ok_rows, failed_rows, config_cases)
            if override is not None:
                cells[fw] = override
                continue
            row = ok_rows[(case_id, fw)]
            gpus = row.get("num_gpus", cfg["num_gpus"])
            # `status: "ok"` is load-bearing, not decoration: the live renderer
            # (bnxVal in docs/index.html) treats any cell without it as missing,
            # so omitting it publishes a whole run as "n/a".
            cell = {
                "gpus": gpus,
                "profile": _profile_of(row),
                "status": "ok",
                "latency_s": round(row["latency_s"], 3),
            }
            cell.update(
                compute_cell_tco(
                    modality=modality,
                    video_duration_s=video_duration_s,
                    gpus=gpus,
                    gpu_hourly_usd=gpu_hourly_usd,
                    latency_s=row["latency_s"],
                )
            )
            cells[fw] = cell
            if fw != "sglang":
                competitor_lat[fw] = row["latency_s"]
        sgl = ok_rows.get((case_id, "sglang"))
        # latency ratios are competitor/sglang, so >1 means slower than sglang.
        # (Throughput uses the opposite orientation -- see build_throughput_rows.)
        if sgl:
            for fw, cell in cells.items():
                if cell.get("status") == "ok":
                    cell["ratio_to_sglang"] = round(cell["latency_s"] / sgl["latency_s"], 3)
        entry = {
            "case_id": case_id,
            "case": case_label(cfg),
            "details": case_details(cfg),
            "gpus": f"{cfg['num_gpus']} GPU",
            "mode": "single_e2e",
            "modality": modality,
            "tco_unit": "$/video-min" if modality == "video" else "$/1K images",
            "cells": cells,
        }
        if video_duration_s is not None:
            entry["video_duration_s"] = video_duration_s
        if sgl is None:
            entry["winner"] = (
                min(competitor_lat, key=competitor_lat.get) if competitor_lat else "n/a"
            )
            if competitor_lat:
                comparable += 1
        else:
            # "winner" only means something against a competitor that ran; with
            # none, saying sglang won is a win over an empty field.
            entry["winner"] = "sglang" if competitor_lat else "n/a"
            if competitor_lat:
                comparable += 1
                best = min(competitor_lat.values())
                if sgl["latency_s"] <= best:
                    wins += 1
                    entry["winner_speedup"] = f"{best / sgl['latency_s']:.2f}x"
                else:
                    # honesty guard: never report a loss as a win
                    entry["winner"] = min(competitor_lat, key=competitor_lat.get)
                    entry["winner_speedup"] = f"{sgl['latency_s'] / best:.2f}x"
        rows.append(entry)
    return rows, wins, comparable


def build_throughput_rows(
    merged: dict,
    config_cases: dict,
    case_order,
    *,
    gpu_hourly_usd: float | None = None,
) -> tuple[list, int, int]:
    """Throughput is opt-in per case, so only the cases that actually produced
    throughput rows appear — an absent case is out of scope, not a failure."""
    ok_rows, failed_rows = _rows_by_mode(merged, "throughput")
    measured = {cid for (cid, _fw) in list(ok_rows) + list(failed_rows)}
    rows, wins, comparable = [], 0, 0
    for case_id in case_order:
        if case_id not in measured:
            continue
        cfg = config_cases[case_id]
        modality, video_duration_s = case_modality_and_duration(cfg)
        cells: dict[str, Any] = {}
        competitor_qps: dict[str, float] = {}
        for fw in FRAMEWORK_ORDER:
            override = _classify_cell(case_id, fw, ok_rows, failed_rows, config_cases)
            if override is not None:
                cells[fw] = override
                continue
            row = ok_rows[(case_id, fw)]
            metrics = row.get("metrics") or {}
            gpus = row.get("num_gpus", cfg["num_gpus"])
            cell = {
                "gpus": gpus,
                "profile": _profile_of(row),
                "status": "ok",
            }
            for src, dst in (
                ("throughput_rps", "qps"),
                ("p50_s", "p50_s"),
                ("p95_s", "p95_s"),
                ("p99_s", "p99_s"),
                ("num_requests", "num_requests"),
                ("max_concurrency", "concurrency"),
            ):
                if isinstance(metrics.get(src), (int, float)):
                    cell[dst] = round(metrics[src], 4)
            cell.update(
                compute_cell_tco(
                    modality=modality,
                    video_duration_s=video_duration_s,
                    gpus=gpus,
                    gpu_hourly_usd=gpu_hourly_usd,
                    qps=metrics.get("throughput_rps"),
                )
            )
            cells[fw] = cell
            if fw != "sglang" and isinstance(metrics.get("throughput_rps"), (int, float)):
                competitor_qps[fw] = metrics["throughput_rps"]
        sgl = ok_rows.get((case_id, "sglang"))
        sgl_qps = ((sgl or {}).get("metrics") or {}).get("throughput_rps")
        # throughput ratios are sglang/competitor, so <1 again means slower than
        # sglang -- the same reading as the latency ratio despite the flip.
        if isinstance(sgl_qps, (int, float)) and sgl_qps:
            for cell in cells.values():
                if cell.get("status") == "ok" and isinstance(cell.get("qps"), (int, float)):
                    cell["ratio_to_sglang"] = round(cell["qps"] / sgl_qps, 3)
        entry = {
            "case_id": case_id,
            "case": case_label(cfg),
            "details": case_details(cfg),
            "gpus": f"{cfg['num_gpus']} GPU",
            "mode": "throughput",
            "modality": modality,
            "tco_unit": "$/video-min" if modality == "video" else "$/1K images",
            "cells": cells,
        }
        if video_duration_s is not None:
            entry["video_duration_s"] = video_duration_s
        if not isinstance(sgl_qps, (int, float)):
            entry["winner"] = (
                max(competitor_qps, key=competitor_qps.get) if competitor_qps else "n/a"
            )
            if competitor_qps:
                comparable += 1
        else:
            entry["winner"] = "sglang" if competitor_qps else "n/a"
            if competitor_qps:
                comparable += 1
                best = max(competitor_qps.values())
                if sgl_qps >= best:
                    wins += 1
                    entry["winner_speedup"] = f"{sgl_qps / best:.2f}x"
                else:
                    entry["winner"] = max(competitor_qps, key=competitor_qps.get)
                    entry["winner_speedup"] = f"{best / sgl_qps:.2f}x"
        rows.append(entry)
    return rows, wins, comparable


THINNEST_LEAD_CASES = 3
# The cell value each mode compares; throughput's larger value is the better one.
MODE_METRIC = {"single_e2e": "latency_s", "throughput": "qps"}
# sglang single_e2e metrics measured on its diagnostic request, carried as-is.
SGLANG_TAIL_FIELDS = (
    "diagnostic_client_latency_s",
    "diagnostic_stage_sum_s",
    "unattributed_tail_s",
    "unattributed_tail_frac",
    "poll_interval_s",
)


def measured_frameworks(row: dict, metric: str = "latency_s") -> list[str]:
    """Frameworks with a value in a page row; a row is comparable with two or more."""
    return [
        fw
        for fw, cell in (row.get("cells") or {}).items()
        if cell.get("status") == "ok" and cell.get(metric) is not None
    ]


def thinnest_lead(
    section: dict, merged: dict, hardware: str, n: int = THINNEST_LEAD_CASES
) -> list[dict]:
    """The n comparable rows where sglang leads the fastest competitor by least.

    Ranked on the page's own ratio_to_sglang. A comparable row sglang did not
    measure has no lead at all and ranks first; ties keep case order.
    """
    mode = section["mode"]
    metric = MODE_METRIC[mode]
    tails = (
        {
            r["case_id"]: r.get("metrics") or {}
            for r in merged.get("results") or []
            if r.get("framework") == "sglang"
        }
        if mode == "single_e2e"
        else {}
    )
    ranked = []
    for row in section.get("rows") or []:
        measured = measured_frameworks(row, metric)
        if len(measured) < 2:
            continue
        cells = row["cells"]
        pick = max if metric == "qps" else min
        best = pick((fw for fw in measured if fw != "sglang"), key=lambda fw: cells[fw][metric])
        ratio = cells[best].get("ratio_to_sglang") if "sglang" in measured else None
        if "sglang" in measured:
            tail = tails.get(row["case_id"]) or {}
            sglang = {"gpus": cells["sglang"]["gpus"], metric: cells["sglang"][metric]}
            sglang.update({k: tail[k] for k in SGLANG_TAIL_FIELDS if k in tail})
        else:
            sglang = {"status": cells["sglang"]["status"]}
        entry = {
            "mode": mode,
            "metric": metric,
            "case_id": row["case_id"],
            "case": row["case"],
            "hardware": hardware,
            "sglang": sglang,
            "fastest_competitor": {
                "framework": best,
                "gpus": cells[best]["gpus"],
                metric: cells[best][metric],
            },
        }
        if ratio is not None:
            entry["ratio_to_sglang"] = ratio
        # competitor/sglang: a thinner latency lead is a smaller ratio, a
        # thinner throughput lead a larger one.
        key = (0, 0.0) if ratio is None else (1, ratio if metric == "latency_s" else -ratio)
        ranked.append((key, entry))
    ranked.sort(key=lambda item: item[0])
    return [entry for _, entry in ranked[:n]]


def framework_versions(merged: dict) -> dict:
    """Resolved versions per framework, from what was ACTUALLY installed.

    `framework_runtime.install_specs` records the versions that were *asked*
    for; a source install can silently upgrade its deps, so the published
    denominator has to come from each framework's `packages` block instead.
    The top level of framework_runtime also holds non-framework keys
    (venv_root, install_specs, launchers) -- iterating it blindly once
    published "venv_root" as a framework.
    """
    # the package whose version identifies each framework, in display order
    IDENTITY = {
        "vllm-omni": ("vllm-omni", "vllm"),
        "lightx2v": ("lightx2v",),
        "trtllm-visual": ("tensorrt_llm", "tensorrt-llm"),
    }
    out: dict[str, str] = {}

    sgl = merged.get("sglang_runtime") or {}
    ver, commit = sgl.get("package_version"), sgl.get("git_commit")
    if ver or commit:
        # commit_sha at the top level is the BENCH repo's HEAD, not sglang's
        out["sglang"] = " @ ".join(x for x in (ver, (commit or "")[:9]) if x)

    runtime = merged.get("framework_runtime") or {}
    for fw, names in IDENTITY.items():
        block = runtime.get(fw) or {}
        pkgs = block.get("packages") or {}
        parts = []
        for n in names:
            entry = pkgs.get(n)
            if isinstance(entry, dict) and entry.get("Version"):
                commit = _vcs_commit(block, n)
                version = entry["Version"]
                parts.append(
                    f"{n} {version} @ {commit[:9]}" if commit else f"{n} {version}"
                )
        if parts:
            out[fw] = " + ".join(parts)
    # ComfyUI is a checkout, not a package: its identity is the commit.
    comfy = runtime.get("comfyui") or {}
    if comfy.get("source_commit"):
        torch_entry = (comfy.get("packages") or {}).get("torch") or {}
        torch_ver = torch_entry.get("Version") if isinstance(torch_entry, dict) else None
        out["comfyui"] = f"ComfyUI @ {comfy['source_commit'][:9]}" + (f" + torch {torch_ver}" if torch_ver else "")
    # FastVideo's editable install reports a static version, so its identity is
    # the checkout commit, plus the kernel package built from it.
    fastvideo = runtime.get("fastvideo") or {}
    if fastvideo.get("source_commit"):
        kernel = (fastvideo.get("packages") or {}).get("fastvideo-kernel") or {}
        kernel_ver = kernel.get("Version") if isinstance(kernel, dict) else None
        out["fastvideo"] = f"FastVideo @ {fastvideo['source_commit'][:9]}" + (
            f" + fastvideo-kernel {kernel_ver}" if kernel_ver else ""
        )
    return out


def _vcs_commit(framework_block: dict, package: str) -> str | None:
    """The commit a package was installed from, if it came from git.

    A version alone does not identify a source install: LightX2V publishes
    0.5.0 for every main-HEAD build, so "lightx2v 0.5.0" says nothing about
    which HEAD, and a latest-vs-latest claim is unverifiable without it.
    pip records the truth in the distribution's direct_url.json, which the
    harness already collects -- unlike `install_specs`, which stores what was
    *asked* for and reads as the stale default whenever the run process did not
    carry the *_INSTALL_SPEC env vars (it usually does not: the installer has
    them, the runner does not).
    """
    normalised = package.replace("_", "-").lower()
    for dist_name, info in (framework_block.get("direct_urls") or {}).items():
        # dist-info directory names look like `lightx2v-0.5.0.dist-info`
        stem = dist_name.split(".dist-info")[0].rsplit("-", 1)[0]
        if stem.replace("_", "-").lower() != normalised:
            continue
        commit = ((info or {}).get("vcs_info") or {}).get("commit_id")
        if commit:
            return str(commit)
    return None


def build_sections(
    merged: dict,
    config: dict,
    *,
    run_id: str,
    run_label: str,
    gpu: str,
    date: str,
    reproduce: str | None = None,
    retired_cases: list[dict] | None = None,
) -> list[dict]:
    # Only the cases this run attempted: a one-GPU desktop run listed every
    # datacenter case as a row of n/a.
    attempted = {r["case_id"] for r in merged.get("results", []) + merged.get("throughput_results", [])}
    # A case retired after this run measured it publishes from its frozen
    # definition (configs/benchmark/retired_cases.json), after the live cases;
    # rows are built only for config cases, so without it the row would vanish.
    current = {c["id"] for c in config["cases"]}
    revived = [c for c in retired_cases or [] if c["id"] in attempted and c["id"] not in current]
    config = {**config, "cases": list(config["cases"]) + revived}
    # Resolve per-hardware classifications against the run's own hardware, so a
    # cell the runner skipped by classification publishes as that status with its
    # reason rather than a bare `not_run`.
    resolved_config, _ = apply_hardware_statuses(
        config, hardware_candidates(merged.get("hardware"))
    )
    config_cases = {c["id"]: c for c in resolved_config["cases"]}
    case_order = [c["id"] for c in config["cases"] if c["id"] in attempted]
    versions = framework_versions(merged)
    gpu_family, gpu_hourly_usd = resolve_gpu_hourly_usd(
        gpu, hardware=merged.get("hardware")
    )
    tco_pricing = (
        {
            "gpu_family": gpu_family,
            "gpu_hourly_usd": gpu_hourly_usd,
            "currency": "USD",
            "video_metric": "$/video-min",
            "image_metric": "$/1K images",
        }
        if gpu_hourly_usd is not None
        else None
    )
    sections = []

    single_rows, s_wins, s_cmp = build_single_e2e_rows(
        merged, config_cases, case_order, gpu_hourly_usd=gpu_hourly_usd
    )
    if single_rows:
        sections.append(
            {
                "id": f"{run_id}_single_e2e",
                "run": run_id,
                "run_label": run_label,
                "date": date,
                "gpu": gpu,
                "title": run_label,
                "subtitle": (
                    f"Steady-state single-request latency, best lossless config per framework "
                    f"(compile on, no caches, no quantization). SGLang-Diffusion fastest in "
                    f"{s_wins}/{s_cmp} comparable cases."
                ),
                "mode": "single_e2e",
                "framework_versions": versions,
                "summary": {"sglang_wins": s_wins, "comparable": s_cmp},
                "rows": single_rows,
            }
        )
        if tco_pricing:
            sections[-1]["tco_pricing"] = tco_pricing
        if reproduce:
            sections[-1]["reproduce"] = reproduce
            sections[-1]["reproduce_link"] = reproduce_link(
                reproduce, merged.get("commit_sha")
            )

    tput_rows, t_wins, t_cmp = build_throughput_rows(
        merged, config_cases, case_order, gpu_hourly_usd=gpu_hourly_usd
    )
    if tput_rows:
        sections.append(
            {
                "id": f"{run_id}_throughput",
                "run": run_id,
                "run_label": run_label,
                "date": date,
                "gpu": gpu,
                "title": f"{run_label} — throughput",
                "subtitle": (
                    "High-pressure throughput on a representative pair (one popular image model, "
                    "one video+audio case) — the matrix is deliberately not swept, see "
                    "configs/benchmark/workloads.json. "
                    f"SGLang-Diffusion highest QPS in {t_wins}/{t_cmp} comparable cases."
                ),
                "mode": "throughput",
                "framework_versions": versions,
                "summary": {"sglang_wins": t_wins, "comparable": t_cmp},
                "rows": tput_rows,
            }
        )
        if tco_pricing:
            sections[-1]["tco_pricing"] = tco_pricing
        if reproduce:
            sections[-1]["reproduce"] = reproduce
            sections[-1]["reproduce_link"] = reproduce_link(
                reproduce, merged.get("commit_sha")
            )
    return sections
