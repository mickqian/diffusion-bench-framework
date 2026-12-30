#!/usr/bin/env bash
# Prepare the 2026-12-19 round box (4xB300 on b300-oci-osaka-k8s; /scratch is 14 TB local NVMe)
# for scripts/run_b300_full_20261219.sh: harness and sglang at the round's pins, every competitor
# installed at its resolved latest, then the one-minute GPU health probe.
#
#   SGLANG_PIN=e0a9f8f71412a8f282153da2e3914bbb978eeadb DBF_PIN=<sha> \
#     setsid -f bash setup_round_20261219.sh > /scratch/r1219/setup.log 2>&1 < /dev/null
#
# Competitor versions resolved 2026-12-19 ~18:30 UTC (override to re-resolve):
#   sglang main e0a9f8f71412a8f282153da2e3914bbb978eeadb
#   vllm 0.35.0 (vllm-omni main's docker/Dockerfile.ci + PyPI latest) + vllm-omni main b839226cdc4ac480124551552978cebe446741f1
#   LightX2V main a013679eae617b47e5db207b253d8f018297e172 (torch 2.11.0 constraint for flash-attn 2.8.3 C++17 build)
#   tensorrt-llm 1.4.0rc7 (requires torch==2.15.0 from cu132 index; adds FLUX.3 VisualGen)
#   ComfyUI master 3345662d7ab15b79fad722a618152b8d3d4dc7a7
#   FastVideo main 4c41c999980f4597d768342d5be3dd7dcd5d25b9
# Frameworks install sequentially to avoid concurrent build contention.
set -u

STATE="${DBF_STATE_DIR:-/scratch/r1219}"
SGLANG_PIN="${SGLANG_PIN:-e0a9f8f71412a8f282153da2e3914bbb978eeadb}"
DBF_PIN="${DBF_PIN:-c64cb3eec1e174b60ba5a07f87f71fadb0d02b35}"
FRAMEWORKS="${FRAMEWORKS:-vllm-omni trtllm-visual comfyui lightx2v fastvideo}"

export VLLM_INSTALL_SPEC="${VLLM_INSTALL_SPEC:-vllm==0.35.0}"
export VLLM_OMNI_INSTALL_SPEC="${VLLM_OMNI_INSTALL_SPEC:-git+https://github.com/vllm-project/vllm-omni.git@b839226cdc4ac480124551552978cebe446741f1}"
export LIGHTX2V_INSTALL_SPEC="${LIGHTX2V_INSTALL_SPEC:-git+https://github.com/ModelTC/LightX2V.git@a013679eae617b47e5db207b253d8f018297e172}"
export LIGHTX2V_INSTALL_FA3="${LIGHTX2V_INSTALL_FA3:-0}"
export TRTLLM_INSTALL_SPEC="${TRTLLM_INSTALL_SPEC:-tensorrt-llm==1.4.0rc7}"
export TRTLLM_TORCH_INSTALL_SPEC="${TRTLLM_TORCH_INSTALL_SPEC:-torch==2.15.0}"
export TRTLLM_TORCH_INDEX_URL="${TRTLLM_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu132}"
export COMFYUI_INSTALL_SPEC="${COMFYUI_INSTALL_SPEC:-https://github.com/comfyanonymous/ComfyUI.git@3345662d7ab15b79fad722a618152b8d3d4dc7a7}"
export FASTVIDEO_INSTALL_SPEC="${FASTVIDEO_INSTALL_SPEC:-https://github.com/hao-ai-lab/FastVideo.git@4c41c999980f4597d768342d5be3dd7dcd5d25b9}"
export FASTVIDEO_INSTALL_FA3="${FASTVIDEO_INSTALL_FA3:-0}"
export SGLANG_DIFFUSION_FRAMEWORK_VENV_ROOT="${STATE}/fw-venvs"
export HF_HOME="${STATE}/hf"
export HF_HUB_CACHE="${STATE}/hf/hub"
export HUGGINGFACE_HUB_CACHE="${STATE}/hf/hub"

mkdir -p "${STATE}"/{logs,fw-venvs,hf,comfy-ws}
echo "S start $(date -Is) host=$(hostname) frameworks=[${FRAMEWORKS}]"

fetch_pin() {
  local url=$1 dir=$2 sha=$3
  if [[ ! -d "${dir}/.git" ]]; then
    git init -q "${dir}" && git -C "${dir}" remote add origin "${url}"
  fi
  git -C "${dir}" -c http.https://github.com/.extraheader= fetch -q --depth 1 origin "${sha}" \
    && git -C "${dir}" checkout -q FETCH_HEAD
}

if [[ "${SKIP_DBF_FETCH:-0}" != "1" ]]; then
  fetch_pin https://github.com/mickqian/diffusion-bench-framework.git "${STATE}/dbf" "${DBF_PIN}" \
    || { echo "S FATAL harness fetch"; exit 1; }
fi
fetch_pin https://github.com/sgl-project/sglang.git "${STATE}/sgl" "${SGLANG_PIN}" \
  || { echo "S FATAL sglang fetch"; exit 1; }
echo "S harness $(git -C "${STATE}/dbf" log --oneline -1)"
echo "S sglang $(git -C "${STATE}/sgl" log --oneline -1) imports $(PYTHONPATH="${STATE}/sgl/python" python3 -c 'import sglang; print(sglang.__file__)')"

# Ensure harness package is importable in base python env too.
python3 -m pip install -q --no-deps -e "${STATE}/dbf" || true

# Run 1-minute GPU health probe before spending install time.
python3 "${STATE}/dbf/scripts/gpu_health_probe.py" 2>&1 | sed 's/^/S probe /'
probe_rc="${PIPESTATUS[0]}"
echo "S probe_rc=${probe_rc}"
if [[ "${probe_rc}" != "0" ]]; then
  echo "S FATAL gpu health probe failed"
  exit 1
fi

# LightX2V runs at its own image's torch (pytorch:2.11.0-cuda13.0, dockerfiles/Dockerfile_cu130)
# because flash-attn 2.8.3 pins -std=c++17 while torch 2.14+ headers require C++20.
printf 'torch==2.11.0\ntorchvision==0.26.0\ntorchaudio==2.11.0\n' > "${STATE}/lightx2v_torch_constraints.txt"

cd "${STATE}/dbf" || exit 1
for fw in ${FRAMEWORKS}; do
  t0=$(date +%s)
  if [[ "${fw}" == lightx2v ]]; then
    GIT_LFS_SKIP_SMUDGE=1 PIP_CONSTRAINT="${STATE}/lightx2v_torch_constraints.txt" \
      bash scripts/install_comparison_frameworks.sh "${fw}" > "${STATE}/logs/install_${fw}.log" 2>&1
  else
    bash scripts/install_comparison_frameworks.sh "${fw}" > "${STATE}/logs/install_${fw}.log" 2>&1
  fi
  rc=$?
  stamp="${STATE}/fw-venvs/${fw}/.diffusion-bench-install-stamp"
  echo "S install ${fw} rc=${rc} stamp=$([[ -f ${stamp} ]] && echo yes || echo NO) $(( $(date +%s) - t0 ))s"
  [[ -f "${stamp}" ]] && grep -E "version|commit|_spec=" "${stamp}" | head -6 | sed 's/^/S   /'
done

echo "=== S_DONE $(date -Is)"
