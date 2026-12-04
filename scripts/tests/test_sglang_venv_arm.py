#!/usr/bin/env python3
"""A version arm serves from the venv it names and records that venv's versions.

sglang: DIFFUSION_BENCH_SGLANG_VENV (DBF_SGLANG_VENV in devbox_run_cases.sh) starts `<venv>/bin/sglang` with
no PYTHONPATH, where a source tree would shadow the release, and the result records the venv's sglang as a pip
install, not a git sha. The v1.0.0 venv of the 2026-12-04 round is a uv venv, which has no pip, so the record
comes from importlib.metadata in the venv's own interpreter. vLLM-Omni: SGLANG_DIFFUSION_FRAMEWORK_VENV_ROOT
(DBF_VENV_ROOT) picks both the venv that serves and the one whose versions are recorded.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from diffusion_bench import run_comparison as rc  # noqa: E402

fail = 0


def check(name, cond, detail=""):
    global fail
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{(' -- ' + str(detail)) if detail and not cond else ''}")
    if not cond:
        fail = 1


def fake_dist(site: Path, name: str, version: str) -> None:
    info = site / f"{name}-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")


case = {"id": "c", "model": "org/model", "num_gpus": 2}
host_env = {"PATH": "/usr/bin", "PYTHONPATH": "/work/sgl/python:src"}
saved = {key: os.environ.get(key) for key in (rc.SGLANG_VENV_ENV, "PYTHONPATH", "SGLANG_DIFFUSION_FRAMEWORK_VENV_ROOT")}
try:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp).resolve()
        os.environ.pop(rc.SGLANG_VENV_ENV, None)
        check("no venv: the harness's own `sglang serve`", rc._build_sglang_cmd(case, {}, 30000)[:2] == ["sglang", "serve"])
        check("no venv: the server environment is the harness's", rc._framework_env("sglang", dict(host_env)) == host_env)

        # a real venv holding a pip-style sglang 1.0.0, and a source tree on PYTHONPATH that must not win
        venv = tmp / "venv-sglang-1.0.0"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
        site = Path(subprocess.run(
            [str(venv / "bin" / "python3"), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
            capture_output=True, text=True, check=True,
        ).stdout.strip())
        (site / "sglang").mkdir(parents=True)
        (site / "sglang" / "__init__.py").write_text("")
        fake_dist(site, "sglang", "1.0.0")
        fake_dist(site, "torch", "2.9.1")
        tree = tmp / "sgl" / "python"
        (tree / "sglang").mkdir(parents=True)
        (tree / "sglang" / "__init__.py").write_text("")
        os.environ[rc.SGLANG_VENV_ENV] = str(venv)
        os.environ["PYTHONPATH"] = str(tree)

        cmd = rc._build_sglang_cmd(case, {}, 30000)
        check("venv: serves `<venv>/bin/sglang serve`", cmd[:2] == [str(venv / "bin" / "sglang"), "serve"], cmd[:2])
        env = rc._framework_env("sglang", dict(host_env))
        check("venv: no PYTHONPATH reaches the server", "PYTHONPATH" not in env, env.get("PYTHONPATH"))
        check("venv: its bin leads PATH", env["PATH"] == f"{venv / 'bin'}:/usr/bin" and env["VIRTUAL_ENV"] == str(venv))

        meta = rc._collect_sglang_runtime_metadata()
        check("venv: recorded as a pip install of the venv's version, with no git sha",
              (meta["install"], meta["package_version"], "git_commit" in meta) == ("pip", "1.0.0", False), meta)
        check("venv: the recorded module is the venv's, not the tree on PYTHONPATH",
              meta["module_path"].startswith(str(site)), meta["module_path"])
        check("venv: libraries come from the venv", meta["packages"] == {"torch": "2.9.1"}, meta["packages"])
        check("venv: an index install has no direct_url", meta["direct_url"] is None, meta["direct_url"])

        # two vLLM-Omni roots: the root an arm names serves, and its versions are the ones recorded
        os.environ.pop(rc.SGLANG_VENV_ENV)
        for version in ("0.34.0", "0.32.0"):
            root = tmp / f"fw-venvs-{version}"
            python = root / "vllm-omni" / "bin" / "python3"
            python.parent.mkdir(parents=True)
            python.write_text(f"#!/bin/sh\nprintf 'Name: vllm-omni\\nVersion: {version}\\n'\n")  # stands in for `pip show`
            python.chmod(0o755)
            os.environ["SGLANG_DIFFUSION_FRAMEWORK_VENV_ROOT"] = str(root)
            served = rc._framework_env("vllm-omni", {"PATH": "/usr/bin"})["PATH"]
            recorded = rc._collect_framework_runtime_metadata()["vllm-omni"]
            check(f"vLLM-Omni {version}: served and recorded from the same venv",
                  served.startswith(f"{root / 'vllm-omni' / 'bin'}:")
                  and recorded["venv_path"] == str(root / "vllm-omni")
                  and recorded["packages"]["vllm-omni"]["Version"] == version, recorded)
finally:
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value

sys.exit(fail)
