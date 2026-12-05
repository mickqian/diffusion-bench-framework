#!/usr/bin/env bash
# Prepare one box for the 2026-12-04 round: harness and sglang main at the round's pins, sglang v1.0.0
# from PyPI in its own venv (the release's own dependency pins, as in lmsysorg/sglang:v1.0.0), vLLM-Omni
# at its latest release and at the release InferenceX VGX pins, each in its own venv root, the VGX v2
# checkpoints at their pinned revisions, an HF token for gated weights, then the GPU health probe.
#
#   SGLANG_PIN=<sha> DBF_PIN=<sha> [FRAMEWORKS="lightx2v trtllm-visual comfyui fastvideo"] \
#     setsid -f bash setup_round_20261204.sh > /scratch/r1204/setup.log 2>&1 < /dev/null
#
# FRAMEWORKS names the other competitors, for the box that also runs the standing matrix.
# Versions resolved 2026-12-04:
#   sglang v1.0.0 = PyPI sglang 1.0.0 (tag 168f85b3a1d8, 2026-11-30; images pushed 2026-12-01)
#   vllm-omni 0.34.0 + vllm 0.34.0 (latest release, 2026-11-22; docker/Dockerfile.ci VLLM_VERSION)
#   vllm-omni 0.32.0 + vllm 0.32.0 (VGX's NVIDIA pin, image 5917730a)
set -u
STATE="${DBF_STATE_DIR:-/scratch/r1204}"
: "${SGLANG_PIN:?SGLANG_PIN}" "${DBF_PIN:?DBF_PIN}"
FRAMEWORKS="${FRAMEWORKS:-}"
export HF_HOME="${STATE}/hf" HF_HUB_CACHE="${STATE}/hf/hub" HUGGINGFACE_HUB_CACHE="${STATE}/hf/hub"
mkdir -p "${STATE}"/{logs,logs-ab,fw-venvs,fw-venvs-omni032,hf,comfy-ws,extra,queue}
echo "S start $(date -Is) frameworks=[vllm-omni ${FRAMEWORKS}]"
fetch_pin() {  # <url> <dir> <sha>: a shallow checkout of one commit
  local url=$1 dir=$2 sha=$3
  if [[ ! -d "${dir}/.git" ]]; then
    git init -q "${dir}" && git -C "${dir}" remote add origin "${url}"
  fi
  git -C "${dir}" -c http.https://github.com/.extraheader= fetch -q --depth 1 origin "${sha}" \
    && git -C "${dir}" checkout -q FETCH_HEAD
}
fetch_pin https://github.com/mickqian/diffusion-bench-framework.git "${STATE}/dbf" "${DBF_PIN}" \
  || { echo "S FATAL harness fetch"; exit 1; }
fetch_pin https://github.com/sgl-project/sglang.git "${STATE}/sgl" "${SGLANG_PIN}" \
  || { echo "S FATAL sglang fetch"; exit 1; }
echo "S harness $(git -C "${STATE}/dbf" log --oneline -1)"
echo "S sglang $(git -C "${STATE}/sgl" log --oneline -1) imports $(PYTHONPATH="${STATE}/sgl/python" python3 -c 'import sglang; print(sglang.__file__)')"
# Only HF_TOKEN, from the env file `rx devbox secrets push` wrote; never echoed.
( umask 077; set -a; . ~/.config/radixark/secrets.env; set +a
  [[ -n "${HF_TOKEN:-}" ]] && printf '%s' "${HF_TOKEN}" > "${STATE}/.hftoken" ) \
  && [[ -s "${STATE}/.hftoken" ]] && echo "S hf token ok" || echo "S WARN no HF token"

# sglang v1.0.0: the PyPI release in a venv of its own, so torch, sglang-kernel, flashinfer, transformers
# and diffusers are the release's pins rather than the dev image's.
V1="${STATE}/venv-sglang-1.0.0"
if [[ ! -x "${V1}/bin/sglang" ]]; then
  uv venv -q -p 3.12 "${V1}" && uv pip install -q -p "${V1}/bin/python" "sglang[diffusion]==1.0.0" \
    && echo "S sglang-1.0.0 venv ok" || echo "S FAIL sglang-1.0.0 venv"
fi
"${V1}/bin/python" -c 'import sglang, torch; print("S sglang-1.0.0", sglang.__version__, "torch", torch.__version__)'

# vLLM-Omni twice: the latest release in fw-venvs, VGX's pin in fw-venvs-omni032.
install_omni() {  # <venv root> <vllm spec> <vllm-omni spec>
  SGLANG_DIFFUSION_FRAMEWORK_VENV_ROOT="$1" DBF_VENV_ROOT="$1" VLLM_INSTALL_SPEC="$2" VLLM_OMNI_INSTALL_SPEC="$3" \
    bash "${STATE}/dbf/scripts/install_comparison_frameworks.sh" vllm-omni > "${STATE}/logs/install_omni_$(basename "$1").log" 2>&1 \
    && echo "S vllm-omni $3 ok ($1)" || echo "S FAIL vllm-omni $3 ($1); see logs/install_omni_$(basename "$1").log"
  "$1/vllm-omni/bin/python" -c 'from importlib.metadata import version; print("S vllm", version("vllm"), "vllm-omni", version("vllm-omni"))' 2>&1 | tail -1
}
install_omni "${STATE}/fw-venvs" "vllm==0.34.0" "vllm-omni==0.34.0"
install_omni "${STATE}/fw-venvs-omni032" "vllm==0.32.0" "vllm-omni==0.32.0"
# Both again with fa3-fwd (their [dev] extra): without it Wan2.2 FLASH_ATTN + compile dies at warmup on
# Hopper, and VGX's image carries it.
for v in 34 32; do
  install_omni "${STATE}/fw-venvs-o${v}fa3" "vllm==0.${v}.0" "vllm-omni==0.${v}.0"
  uv pip install -q -p "${STATE}/fw-venvs-o${v}fa3/vllm-omni/bin/python" fa3-fwd==0.0.3 \
    && echo "S fa3-fwd ok (fw-venvs-o${v}fa3)" || echo "S FAIL fa3-fwd (fw-venvs-o${v}fa3)"
done

# sglang main with the H3 AdaLN memo off under --disable-conditioning-cache (VGX: no cross-request reuse);
# the result JSONs list the patched file in sglang_runtime.git_modified.
NOMEMO="${STATE}/sgl-nomemo"
if [[ ! -d "${NOMEMO}" ]]; then
  git -C "${STATE}/sgl" worktree add -q --detach "${NOMEMO}" HEAD \
    && git -C "${NOMEMO}" apply "${STATE}/dbf/scripts/patches/sglang_h3_adaln_memo_off.patch" \
    && echo "S sgl-nomemo ok" || echo "S FAIL sgl-nomemo"
fi

for fw in ${FRAMEWORKS}; do
  SGLANG_DIFFUSION_FRAMEWORK_VENV_ROOT="${STATE}/fw-venvs" DBF_VENV_ROOT="${STATE}/fw-venvs" \
    bash "${STATE}/dbf/scripts/install_comparison_frameworks.sh" "${fw}" > "${STATE}/logs/install_${fw}.log" 2>&1 \
    && echo "S ${fw} ok" || echo "S FAIL ${fw}; see logs/install_${fw}.log"
done

# The VGX v2 checkpoints at the revisions the specs pin.
dl() {  # <repo> <revision>
  HF_TOKEN="$(cat "${STATE}/.hftoken" 2>/dev/null)" python3 -c "
import sys
from huggingface_hub import snapshot_download
print('S model', snapshot_download(sys.argv[1], revision=sys.argv[2]))" "$1" "$2" 2>&1 | tail -1
}
dl MiniMaxAI/MiniMax-H3 42ed227ee7df40d41602854ae760620d6eb651fe
dl Wan-AI/Wan2.2-T2V-A14B-Diffusers 5be7df9619b54f4e2667b2755bc6a756675b5cd7

python3 "${STATE}/dbf/scripts/gpu_health_probe.py" 2>&1 | tail -6
echo "=== S_DONE $(date -Is)"
