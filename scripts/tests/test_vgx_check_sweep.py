#!/usr/bin/env python3
"""scripts/vgx/check_sweep.py flags exactly the cells a refresh must re-measure.

The GitHub API and the site are faked offline. The failures it must not have are
the quiet ones: an attestation that failed but reads as fine, a deployment whose
bundle never arrived but drops out of the table, or a rerun's bundle losing to
the attempt it replaced.
"""
import json
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "vgx"))
import check_sweep as cs  # noqa: E402

RUN = "900"
MODEL = "MiniMaxAI/MiniMax-H3"


def fingerprint(n: int) -> str:
    return f"{n:064x}"


def row(gpus: int, framework: str = "sglang") -> dict:
    return {
        "model-prefix": "h3", "runner": "cluster:h200-dgxc", "framework": framework,
        "gpus": gpus, "srt-recipe": f"h3/{framework}/h200-bf16/video/agg-ulysses.yaml",
        "recipe-fingerprint": fingerprint(gpus + (100 if framework != "sglang" else 0)),
        "precision": "bf16",
        "conc-list": [1],
    }


def write_bundle(root: pathlib.Path, name: str, p50: float | None, *, valid: int = 20,
                 attestation: bool | None = True, framework: str = "sglang") -> pathlib.Path:
    bundle = root / name
    (bundle / "gpu/c1").mkdir(parents=True)
    cell = {
        "concurrency": 1,
        "status": "complete" if p50 is not None else "failed",
        "completion": {"scheduled": 20, "valid": valid, "failed": 20 - valid},
        "metrics": {"serving": {"client_ready_latency_seconds": {"p50": p50}}} if p50 is not None else None,
    }
    if attestation is not None:
        cell["attestation"] = {"path": "gpu/c1/attestation.json", "valid": attestation}
        (bundle / "gpu/c1/attestation.json").write_text(json.dumps({
            "valid": attestation,
            "server": {"checks": [{"name": "server.args", "status": "passed"}]},
            "requests": [{"checks": [{"name": "request.seed",
                                      "status": "passed" if attestation else "failed"}]}],
        }))
    (bundle / "serving-smoke.json").write_text(json.dumps({
        "engine": {"name": framework, "revision": "1" * 40},
        "plan": {"model_id": MODEL,
                 "generation": {"width": 1344, "height": 768, "num_inference_steps": 49}},
        "failures": [] if p50 is not None else ["c1: run.json missing"],
        "cells": [cell],
    }))
    (bundle / "manifest.json").write_text(json.dumps({"runtime": {"image": "img@sha256:x"}}))
    (bundle / ".complete").touch()
    return bundle


def published(gpus: int, p50: float, engine: str = "sglang") -> tuple:
    key = cs.cell_key(MODEL, 1344, 768, 49, "bf16", "h200", engine, gpus, 1)
    return key, {"p50": p50, "runtime": "2" * 40, "runId": "800", "publishedAt": "2026-12-01"}


def main() -> None:
    assert cs.hardware_key("cluster:h200-dgxc") == "h200"
    assert cs.hardware_key("cluster:mi355x-amds") == "mi355x"
    assert cs.hardware_key("b300-dsxe") == "b300"

    with tempfile.TemporaryDirectory() as tmp:
        cache = pathlib.Path(tmp)
        rows = [row(1), row(2), row(4), row(8), row(16), row(4, "vllm-omni"), row(32), row(64), row(3)]
        (cache / "video-sweep-manifest").mkdir()
        (cache / "video-sweep-manifest/sweep_manifest.json").write_text(json.dumps({
            "head": "a" * 40, "run-attempt": 2,
            "matrix": {"single_node": {"video": rows}},
        }))
        name = lambda gpus, attempt, offset=0: f"h3-results-{RUN}-{attempt}-{fingerprint(gpus + offset)}"  # noqa: E731
        bundles = {
            name(1, 1): write_bundle(cache, name(1, 1), 99.0, attestation=False),
            name(2, 1): write_bundle(cache, name(2, 1), 102.0),            # 2% slower
            name(4, 1): write_bundle(cache, name(4, 1), 200.0),            # superseded by attempt 2
            name(4, 2): write_bundle(cache, name(4, 2), 99.5),             # 0.5% faster
            name(4, 3): write_bundle(cache, name(4, 3), 500.0),            # after the manifest: ignored
            name(16, 1): write_bundle(cache, name(16, 1), 100.0, valid=19),
            name(4, 1, 100): write_bundle(cache, name(4, 1, 100), 100.0, attestation=None,
                                          framework="vllm-omni"),
            name(32, 1): write_bundle(cache, name(32, 1), 100.0),          # nothing published
            name(64, 1): write_bundle(cache, name(64, 1), None, attestation=None),  # server never came up
            name(3, 1): cache / name(3, 1),                                # bundle without serving-smoke.json
        }
        (cache / name(3, 1)).mkdir()
        # row(8) has no bundle at all.
        artifacts = [{"name": "video-sweep-manifest", "id": 1}] + [
            {"name": n, "id": i + 2} for i, n in enumerate(bundles)
        ]
        cs.gh_api = lambda path, *extra: json.dumps({
            "html_url": "u", "display_title": "t", "status": "completed", "conclusion": "success",
        })
        cs.run_artifacts = lambda repo, run_id: artifacts
        cs.fetch_members = lambda repo, artifact, cache_dir, members: cache / artifact["name"]
        index = dict([published(1, 100.0), published(2, 100.0), published(4, 100.0),
                      published(8, 100.0), published(16, 100.0),
                      published(4, 100.0, "vllm-omni")])

        report = cs.check(RUN, "o/r", cache, 1.0, published=index)
        lines = {line["deployment"]: line for line in report["cells"]}
        sgl = lambda g: lines[f"h3 h200 sglang bf16 {g} GPU"]  # noqa: E731

        assert sgl(1)["attestation"] == "INVALID", sgl(1)
        assert any("request.seed" in f for f in sgl(1)["flags"]), sgl(1)
        assert sgl(2)["delta_pct"] == 2.0 and sgl(2)["flags"] == ["slower by 2.0%"], sgl(2)
        assert sgl(4)["p50"] == 99.5 and sgl(4)["flags"] == [], sgl(4)
        assert sgl(8)["flags"] == ["missing bundle"], sgl(8)
        assert sgl(16)["flags"] == ["invalid requests"] and sgl(16)["valid"] == "19/20", sgl(16)
        assert sgl(32)["flags"] == [] and sgl(32)["note"] == "no published cell", sgl(32)
        omni = lines["h3 h200 vllm-omni bf16 4 GPU"]
        assert omni["attestation"] == "n/a" and omni["flags"] == [], omni
        assert sgl(64)["flags"] == ["cell failed: c1: run.json missing"], sgl(64)
        assert sgl(3)["flags"] == ["bundle has no serving-smoke.json"], sgl(3)
        assert report["flagged"] == 6, report["flagged"]
        assert "🔴" in cs.render(report)

        # An attested engine whose bundle carries no attestation is flagged, not passed.
        bare = write_bundle(cache, "bare", 100.0, attestation=None)
        [measured] = cs.read_bundle(bare)
        line = cs.judge(row(4), measured, index[published(4, 0)[0]], 1.0)
        assert line["flags"] == ["attestation missing"], line
    print("ok")


if __name__ == "__main__":
    main()
