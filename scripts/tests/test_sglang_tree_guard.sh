#!/usr/bin/env bash
# devbox_run_cases.sh refuses a DBF_SGLANG_PYTHONPATH that does not provide sglang,
# before touching a GPU: a missing tree silently ran the installed sglang instead.
# The same holds for a DBF_SGLANG_VENV, and a venv that does provide sglang reaches the
# harness with no source tree on its PYTHONPATH, even when DBF_SGLANG_PYTHONPATH is set.
set -uo pipefail
cd "$(dirname "$0")/../.."

fail=0
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/empty-tree" "$tmp/empty-venv/bin"

for tree in "$tmp/no-such-tree" "$tmp/empty-tree"; do
    out="$(DBF_STATE_DIR="$tmp" DBF_SGLANG_PYTHONPATH="$tree" bash scripts/devbox_run_cases.sh t 0 40000 single_e2e case 2>&1)"
    rc=$?
    if [[ $rc -eq 2 && "$out" == *"does not provide sglang"* ]]; then
        echo "ok    refuses $(basename "$tree")"
    else
        echo "FAIL  $(basename "$tree"): rc=$rc out=${out:0:200}"
        fail=1
    fi
done
for venv in "$tmp/no-such-venv" "$tmp/empty-venv"; do
    out="$(DBF_STATE_DIR="$tmp" DBF_SGLANG_VENV="$venv" bash scripts/devbox_run_cases.sh t 0 40000 single_e2e case 2>&1)"
    rc=$?
    if [[ $rc -eq 2 && "$out" == *"DBF_SGLANG_VENV="*"does not provide sglang"* ]]; then
        echo "ok    refuses venv $(basename "$venv")"
    else
        echo "FAIL  venv $(basename "$venv"): rc=$rc out=${out:0:200}"
        fail=1
    fi
done
[[ -d "$tmp/logs" ]] && { echo "FAIL  created a log dir before refusing"; fail=1; } || echo "ok    nothing written before refusing"

# A venv with sglang, a tree on DBF_SGLANG_PYTHONPATH, and stubs for the GPU tools and the harness call.
venv="$tmp/venv-sglang"
python3 -m venv --without-pip "$venv"
site="$("$venv/bin/python3" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
mkdir -p "$site/sglang" "$tmp/sgl/python/sglang" "$tmp/bin" "$tmp/ok"
: > "$site/sglang/__init__.py"
: > "$tmp/sgl/python/sglang/__init__.py"
printf '#!/bin/sh\n' > "$venv/bin/sglang"
printf '#!/usr/bin/env bash\nexit 0\n' > "$tmp/bin/nvidia-smi"
printf '#!/usr/bin/env bash\necho "HARNESS PYTHONPATH=${PYTHONPATH:-} venv=${DIFFUSION_BENCH_SGLANG_VENV:-}"\n' > "$tmp/bin/timeout"
chmod +x "$venv/bin/sglang" "$tmp/bin/"*
PATH="$tmp/bin:$PATH" DBF_STATE_DIR="$tmp/ok" DBF_REPO_DIR="$PWD" DBF_SGLANG_PYTHONPATH="$tmp/sgl/python" \
    DBF_SGLANG_VENV="$venv" bash scripts/devbox_run_cases.sh t 0 40000 single_e2e case >/dev/null 2>&1
got="$(cat "$tmp/ok/logs/run_t_case.runlog" 2>/dev/null)"
want="HARNESS PYTHONPATH=src venv=$(realpath "$venv")"
if [[ "$got" == "$want" ]]; then
    echo "ok    a venv arm reaches the harness as DIFFUSION_BENCH_SGLANG_VENV, with no tree on PYTHONPATH"
else
    echo "FAIL  venv arm: got [$got], want [$want]"
    fail=1
fi
exit $fail
