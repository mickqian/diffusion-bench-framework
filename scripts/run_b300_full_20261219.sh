#!/usr/bin/env bash
# The 2026-12-19 round on one 4xB300 devbox (b300-oci-osaka-k8s, Blackwell Ultra 288 GB each):
# refreshed 13-case lossless matrix (4 low-value/redundant cases retired; Vidu-S3 avatar-mini
# and Krea-2-Turbo added; TRT-LLM VisualGen 1.4.0rc7 added on FLUX.3-Klein-Base), one harness
# revision, latest-vs-latest across all six frameworks.
#
# Wraps scripts/run_b200_cross_framework_20260912.sh. One box, halves in turn (never at once:
# shared host and PCIe), serialized by scripts/gpu_job_lock.sh:
#   ROLE=image        : 7 image + short-video cases (qwen_image_21 x3, zimage, krea2, flux3, ltx2.5).
#   ROLE=video        : 6 video cases (minimax_h3 x3, cosmos3_nano t2v, wan22, vidu_s3_avatar_mini_1gpu).
#   ROLE=public_image : 4 ungated image cases (runs without HF token while gated access is staged).
#   ROLE=public_video : 5 ungated video cases (runs without HF token).
#   ROLE=gated        : 4 gated cases (flux3, krea2, ltx2.5, vidu_s3_avatar_mini_1gpu).
# minimax_h3_t2va_480p_1gpu is the single-32 GB consumer case and is not run here.
#
# Image lmsysorg/sglang:dev; sglang runs from a checkout of the round's pin through
# DBF_SGLANG_PYTHONPATH (the result records that sha); framework venvs, HF cache,
# logs and the harness live on /scratch/r1219 (14 TB local NVMe; copy results off per half).
# Competitors installed by scripts/setup_round_20261219.sh (vllm 0.35.0, vllm-omni/LightX2V/
# ComfyUI/FastVideo at main, tensorrt-llm 1.4.0rc7 + torch 2.15.0).
#
#   SGLANG_PIN=e0a9f8f71412a8f282153da2e3914bbb978eeadb ROLE=image bash scripts/run_b300_full_20261219.sh
#   SGLANG_PIN=e0a9f8f71412a8f282153da2e3914bbb978eeadb ROLE=video bash scripts/run_b300_full_20261219.sh
#
# Then merge all results and publish -- dry run first:
#   scripts/merge_and_publish_run.sh "<logs>/run_b300*1219_*.json" \
#       b300x4-full-20261219 "4xB300 cross-framework (latest-vs-latest)" \
#       "4x NVIDIA B300 288GB" scripts/run_b300_full_20261219.sh
set -u

ROLE="${ROLE:?ROLE=image, video, public_image, public_video, or gated}"
export DBF_STATE_DIR="${DBF_STATE_DIR:-/scratch/r1219}"
export DBF_REPO_DIR="${DBF_REPO_DIR:-${DBF_STATE_DIR}/dbf}"
export DBF_LOG_DIR="${DBF_LOG_DIR:-${DBF_STATE_DIR}/logs}"
export DBF_VENV_ROOT="${DBF_VENV_ROOT:-${DBF_STATE_DIR}/fw-venvs}"
export DBF_HF_HOME="${DBF_HF_HOME:-${DBF_STATE_DIR}/hf}"
export HF_HOME="${DBF_HF_HOME}"
export HF_HUB_CACHE="${DBF_HF_HOME}/hub"
export HUGGINGFACE_HUB_CACHE="${DBF_HF_HOME}/hub"
export DBF_HF_TOKEN_FILE="${DBF_HF_TOKEN_FILE:-${DBF_STATE_DIR}/.hftoken}"
export DBF_SGLANG_PYTHONPATH="${DBF_SGLANG_PYTHONPATH:-${DBF_STATE_DIR}/sgl/python}"
export DBF_FRAMEWORKS="${DBF_FRAMEWORKS:-sglang vllm-omni lightx2v trtllm-visual comfyui fastvideo}"
export DBF_HARDWARE_PROFILE="${DBF_HARDWARE_PROFILE:-b300}"
export DBF_CASE_TIMEOUT="${DBF_CASE_TIMEOUT:-21600}"
export DIFFUSION_BENCH_COMFYUI_WORKSPACE="${DIFFUSION_BENCH_COMFYUI_WORKSPACE:-${DBF_STATE_DIR}/comfy-ws}"

case "${ROLE}" in
  image)
    export GPUS="${GPUS:-0,1,2,3}" TAG="${TAG:-b300img1219}" BASE_PORT="${BASE_PORT:-61000}"
    export CASES="${CASES:-
qwen_image_21_t2i_1024
qwen_image_21_t2i_1024_2gpu
qwen_image_21_edit_1024
zimage_turbo_t2i_1024
krea2_turbo_t2i_1024
flux3_klein_base_t2i_1024
ltx2.5_twostage_t2v_2gpus
}" ;;
  video)
    export GPUS="${GPUS:-0,1,2,3}" TAG="${TAG:-b300vid1219}" BASE_PORT="${BASE_PORT:-62000}"
    export CASES="${CASES:-
minimax_h3_t2va_5s
minimax_h3_ref2va_5s
minimax_h3_t2va_5s_4gpu
cosmos3_nano_t2v_720p_189f
wan22_t2v_a14b_720p
vidu_s3_avatar_mini_1gpu
}" ;;
  public_image)
    export GPUS="${GPUS:-0,1,2,3}" TAG="${TAG:-b300img1219}" BASE_PORT="${BASE_PORT:-61000}"
    export CASES="${CASES:-
qwen_image_21_t2i_1024
qwen_image_21_t2i_1024_2gpu
qwen_image_21_edit_1024
zimage_turbo_t2i_1024
}" ;;
  public_video)
    export GPUS="${GPUS:-0,1,2,3}" TAG="${TAG:-b300vid1219}" BASE_PORT="${BASE_PORT:-62000}"
    export CASES="${CASES:-
minimax_h3_t2va_5s
minimax_h3_ref2va_5s
minimax_h3_t2va_5s_4gpu
cosmos3_nano_t2v_720p_189f
wan22_t2v_a14b_720p
}" ;;
  gated)
    export GPUS="${GPUS:-0,1,2,3}" TAG="${TAG:-b300gat1219}" BASE_PORT="${BASE_PORT:-63000}"
    export CASES="${CASES:-
krea2_turbo_t2i_1024
flux3_klein_base_t2i_1024
ltx2.5_twostage_t2v_2gpus
vidu_s3_avatar_mini_1gpu
}" ;;
  *) echo "ROLE must be image, video, public_image, public_video, or gated" >&2; exit 1 ;;
esac

cd "${DBF_REPO_DIR}" || exit 1
sglang_tree="${DBF_SGLANG_PYTHONPATH%/python}"
if [[ "$(git -C "${sglang_tree}" rev-parse HEAD)" != "${SGLANG_PIN:?set SGLANG_PIN to the round sglang sha}"* ]]; then
  echo "sglang tree is at $(git -C "${sglang_tree}" rev-parse --short HEAD), not the round pin ${SGLANG_PIN:0:12}" >&2
  exit 1
fi
# shellcheck source=scripts/gpu_job_lock.sh
source "${DBF_REPO_DIR}/scripts/gpu_job_lock.sh"
gpu_lock_acquire
echo "=== ${ROLE} | $(git log --oneline -1) | sglang $(git -C "${sglang_tree}" log --oneline -1) ==="
bash "${DBF_REPO_DIR}/scripts/run_b200_cross_framework_20260912.sh"   # not exec: the EXIT trap must release the lock
