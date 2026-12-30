## Diffusion Benchmark Data - 2026-12-30T16:12:24.551125+00:00

| item | value |
| --- | --- |
| run_id | b300x4-full-20261219 |
| data | single_e2e, throughput |
| bench_commit | 395ad80eea6d58cc38af96613bb6ce7b76144108 |
| gpu | 4 x NVIDIA B300 SXM6 AC, 275040 MiB, 580.196.07 |
| reproduce | scripts/generate_h200_report_artifacts.sh; inputs: run_b300img1219_flux3_klein_base_t2i_1024_flux3_klein_base_t2i_1024.json, run_b300img1219_krea2_turbo_t2i_1024_krea2_turbo_t2i_1024.json, run_b300img1219_ltx2.5_twostage_t2v_2gpus_ltx2.5_twostage_t2v_2gpus.json, run_b300img1219_qwen_image_21_edit_1024_qwen_image_21_edit_1024.json, run_b300img1219_qwen_image_21_t2i_1024_2gpu_qwen_image_21_t2i_1024_2gpu.json, run_b300img1219_qwen_image_21_t2i_1024_qwen_image_21_t2i_1024.json, run_b300img1219_zimage_turbo_t2i_1024_zimage_turbo_t2i_1024.json, run_b300lx1219_qwen_image_21_t2i_1024_qwen_image_21_t2i_1024.json, run_b300lx1219_zimage_turbo_t2i_1024_zimage_turbo_t2i_1024.json, run_b300vid1219_cosmos3_nano_t2v_720p_189f_cosmos3_nano_t2v_720p_189f.json, run_b300vid1219_minimax_h3_ref2va_5s_minimax_h3_ref2va_5s.json, run_b300vid1219_minimax_h3_t2va_5s_4gpu_minimax_h3_t2va_5s_4gpu.json, run_b300vid1219_minimax_h3_t2va_5s_minimax_h3_t2va_5s.json, run_b300vid1219_vidu_s3_avatar_mini_1gpu_vidu_s3_avatar_mini_1gpu.json, run_b300vid1219_wan22_t2v_a14b_720p_wan22_t2v_a14b_720p.json |

| framework | version/ref |
| --- | --- |
| SGLang-Diffusion | 0.0.0.dev1+g2e64d25d1 (e0a9f8f) |
| vLLM-Omni | vllm-omni 0.35.0rc2.dev233+gb839226cd; vllm 0.35.0 |
| LightX2V | 0.5.0 (a013679) |
| trtllm-visual | 1.4.0rc7 |
| ComfyUI | master @ 3345662 |
| FastVideo | main @ 4c41c99 |

Ratio columns are framework value divided by SGLang-Diffusion value for the same case.
Statuses: `not_run` means configured but absent from this artifact; `unsupported` means unsupported by the tracked framework/version; `no_profile` means no validated aligned serving profile is tracked.

### Thinnest lead - single_e2e

| case | hardware | sglang_gpus | sglang_single_e2e_s | fastest_competitor | competitor_gpus | competitor_single_e2e_s | competitor/SGLang-Diffusion | diagnostic_client_s | stage_sum_s | unattributed_tail_s |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| flux3_klein_base_t2i_1024 | 4 x NVIDIA B300 SXM6 AC, 275040 MiB, 580.196.07 | 2 | 1.909 | vLLM-Omni | 2 | 1.867 | 0.978x | 1.895 | 1.829 | 0.066 |
| minimax_h3_t2va_5s | 4 x NVIDIA B300 SXM6 AC, 275040 MiB, 580.196.07 | 2 | 62.286 | vLLM-Omni | 2 | 64.017 | 1.028x | 62.298 | 61.175 | 1.123 |
| minimax_h3_ref2va_5s | 4 x NVIDIA B300 SXM6 AC, 275040 MiB, 580.196.07 | 2 | 95.599 | vLLM-Omni | 2 | 98.649 | 1.032x | 95.669 | 93.707 | 1.963 |

### Thinnest lead - throughput

| case | hardware | sglang_gpus | sglang_qps | fastest_competitor | competitor_gpus | competitor_qps | competitor/SGLang-Diffusion |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| minimax_h3_t2va_5s | 4 x NVIDIA B300 SXM6 AC, 275040 MiB, 580.196.07 | 2 | 0.0160 | vLLM-Omni | 2 | 0.0157 | 0.981x |
| qwen_image_21_t2i_1024 | 4 x NVIDIA B300 SXM6 AC, 275040 MiB, 580.196.07 | 1 | 0.4646 | vLLM-Omni | 1 | 0.4231 | 0.911x |

### flux3_klein_base_t2i_1024

| model | task | dims | steps | cfg |
| --- | --- | --- | ---: | --- |
| black-forest-labs/flux-3-image-klein-base | text-to-image | 1024x1024 | 50 | gs=3.5 |

| framework | profile | gpus | single_e2e_s | single/SGLang-Diffusion | single_status | done/reqs | concurrency | p50_s | p50/SGLang-Diffusion | p95_s | p99_s | qps | qps/SGLang-Diffusion | throughput_status | reason |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| SGLang-Diffusion | default | 2 | 1.909 | 1.000x | ok | - | - | - | - | - | - | - | - | not_run | - |
| vLLM-Omni | b300-cfg2-static-flashinfer | 2 | 1.867 | 0.978x | ok | - | - | - | - | - | - | - | - | not_run | - |
| LightX2V | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | LightX2V main has no FLUX.3 serving path (2026-10-15): no flux3 / flux-3-image code or PR in ModelTC/LightX2V; its FLUX coverage ends at FLUX.2. |
| trtllm-visual | default | 2 | 2.063 | 1.081x | ok | - | - | - | - | - | - | - | - | not_run | - |
| ComfyUI | default | 2 | 3.096 | 1.622x | ok | - | - | - | - | - | - | - | - | not_run | - |
| FastVideo | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | FastVideo main has no FLUX.3 pipeline (2026-10-15): no flux3 code in hao-ai-lab/FastVideo. |

### qwen_image_21_t2i_1024

| model | task | dims | steps | cfg |
| --- | --- | --- | ---: | --- |
| Qwen/Qwen-Image-2.1 | text-to-image | 1024x1024 | 40 | gs=1.0 |

| framework | profile | gpus | single_e2e_s | single/SGLang-Diffusion | single_status | done/reqs | concurrency | p50_s | p50/SGLang-Diffusion | p95_s | p99_s | qps | qps/SGLang-Diffusion | throughput_status | reason |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| SGLang-Diffusion | b300-1gpu-resident-fa-async-save | 1 | 2.164 | 1.000x | ok | 4/4 | 2 | 4.288 | 1.000x | 4.324 | 4.328 | 0.4646 | 1.000x | ok | - |
| vLLM-Omni | blackwell-cudnn-static | 1 | 2.373 | 1.097x | ok | 4/4 | 2 | 4.727 | 1.102x | 4.741 | 4.742 | 0.4231 | 0.911x | ok | - |
| LightX2V | b300-sdpa-noprof | 1 | 2.452 | 1.133x | ok | 4/4 | 2 | 5.015 | 1.170x | 5.019 | 5.019 | 0.3987 | 0.858x | ok | - |
| trtllm-visual | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | TensorRT-LLM VisualGen carries a Qwen-Image pipeline (tensorrt_llm/_torch/visual_gen/models/qwen_image/) but nothing for the 2.1 architecture: a code search for QwenImage21 / Qwen-Image-2.1 over NVIDIA/TensorRT-LLM returns no hits, and the model is absent from pipeline_registry.py. Qwen-Image-2.1 is a distinct architecture (QwenImage21Pipeline / QwenImage21Transformer2DModel / AutoencoderKLQwenImage21 / Qwen3-VL encoder), so the existing Qwen-Image pipeline does not cover it. |
| ComfyUI | blackwell-gpuonly-compile | 1 | 2.999 | 1.386x | ok | 4/4 | 2 | 6.004 | 1.400x | 6.333 | 6.379 | 0.3227 | 0.695x | ok | - |
| FastVideo | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | No Qwen-Image pipeline in FastVideo main (2b164405c3d1, 2026-10-07). |

### qwen_image_21_t2i_1024_2gpu

| model | task | dims | steps | cfg |
| --- | --- | --- | ---: | --- |
| Qwen/Qwen-Image-2.1 | text-to-image | 1024x1024 | 40 | gs=1.0 |

| framework | profile | gpus | single_e2e_s | single/SGLang-Diffusion | single_status | done/reqs | concurrency | p50_s | p50/SGLang-Diffusion | p95_s | p99_s | qps | qps/SGLang-Diffusion | throughput_status | reason |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| SGLang-Diffusion | gb300-2gpu-tp2 | 2 | 1.316 | 1.000x | ok | - | - | - | - | - | - | - | - | not_run | - |
| vLLM-Omni | b300-usp2-static-a2a | 2 | 1.604 | 1.219x | ok | - | - | - | - | - | - | - | - | not_run | - |
| LightX2V | - | - | - | - | no_profile | - | - | - | - | - | - | - | - | no_profile | No validated two-GPU LightX2V command for Qwen-Image-2.1 yet (its upstream configs for this model are single-GPU) (2026-10-10). |
| trtllm-visual | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | TensorRT-LLM VisualGen carries a Qwen-Image pipeline (tensorrt_llm/_torch/visual_gen/models/qwen_image/) but nothing for the 2.1 architecture: a code search for QwenImage21 / Qwen-Image-2.1 over NVIDIA/TensorRT-LLM returns no hits, and the model is absent from pipeline_registry.py. Qwen-Image-2.1 is a distinct architecture (QwenImage21Pipeline / QwenImage21Transformer2DModel / AutoencoderKLQwenImage21 / Qwen3-VL encoder), so the existing Qwen-Image pipeline does not cover it. |
| ComfyUI | - | - | - | - | not_run | - | - | - | - | - | - | - | - | not_run | ComfyUI's only multi-GPU path splits CFG branches, and this case runs without CFG, so a two-GPU cell would be its one-GPU cell. |
| FastVideo | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | No Qwen-Image pipeline in FastVideo main (2b164405c3d1, 2026-10-07). |

### qwen_image_21_edit_1024

| model | task | dims | steps | cfg |
| --- | --- | --- | ---: | --- |
| Qwen/Qwen-Image-2.1 | image-edit | 1024x1024 | 40 | gs=1.0 |

| framework | profile | gpus | single_e2e_s | single/SGLang-Diffusion | single_status | done/reqs | concurrency | p50_s | p50/SGLang-Diffusion | p95_s | p99_s | qps | qps/SGLang-Diffusion | throughput_status | reason |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| SGLang-Diffusion | b200-1gpu-resident-fa | 1 | 2.561 | 1.000x | ok | - | - | - | - | - | - | - | - | not_run | - |
| vLLM-Omni | blackwell-cudnn-static | 1 | 2.906 | 1.135x | ok | - | - | - | - | - | - | - | - | not_run | - |
| LightX2V | - | - | - | - | no_profile | - | - | - | - | - | - | - | - | no_profile | LightX2V's Qwen-Image-2.1 integration is validated in this harness for t2i only (lightx2v_task t2i); its image-conditioned path has no validated profile yet (2026-10-10). |
| trtllm-visual | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | TensorRT-LLM VisualGen carries a Qwen-Image pipeline (tensorrt_llm/_torch/visual_gen/models/qwen_image/) but nothing for the 2.1 architecture: a code search for QwenImage21 / Qwen-Image-2.1 over NVIDIA/TensorRT-LLM returns no hits, and the model is absent from pipeline_registry.py. Qwen-Image-2.1 is a distinct architecture (QwenImage21Pipeline / QwenImage21Transformer2DModel / AutoencoderKLQwenImage21 / Qwen3-VL encoder), so the existing Qwen-Image pipeline does not cover it. |
| ComfyUI | - | - | - | - | no_profile | - | - | - | - | - | - | - | - | no_profile | The harness's Qwen-Image-2.1 graph is the official t2i template; an edit graph wiring the reference into its images.image_1 input has not been built and validated yet (2026-10-10). |
| FastVideo | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | No Qwen-Image pipeline in FastVideo main (2b164405c3d1, 2026-10-07). |

### zimage_turbo_t2i_1024

| model | task | dims | steps | cfg |
| --- | --- | --- | ---: | --- |
| Tongyi-MAI/Z-Image-Turbo | text-to-image | 1024x1024 | 9 | gs=0.0 |

| framework | profile | gpus | single_e2e_s | single/SGLang-Diffusion | single_status | done/reqs | concurrency | p50_s | p50/SGLang-Diffusion | p95_s | p99_s | qps | qps/SGLang-Diffusion | throughput_status | reason |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| SGLang-Diffusion | b300-speed | 2 | 0.327 | 1.000x | ok | - | - | - | - | - | - | - | - | not_run | - |
| vLLM-Omni | blackwell-tp2-static | 2 | 0.472 | 1.443x | ok | - | - | - | - | - | - | - | - | not_run | - |
| LightX2V | blackwell-fa2-fusion | 2 | 0.871 | 2.664x | ok | - | - | - | - | - | - | - | - | not_run | - |
| trtllm-visual | - | - | - | - | not_run | - | - | - | - | - | - | - | - | not_run | Not yet classified. Confirm framework support and add a validated command profile, or mark unsupported. |
| ComfyUI | blackwell-gpuonly | 1 | 0.860 | 2.630x | ok | - | - | - | - | - | - | - | - | not_run | - |
| FastVideo | - | - | - | - | no_profile | - | - | - | - | - | - | - | - | no_profile | FastVideo main (2b164405c3d1, 2026-10-07) registers Z-Image-Turbo, but this harness integrates FastVideo for MiniMax-H3 only (2026-10-08); no command validated. |

### krea2_turbo_t2i_1024

| model | task | dims | steps | cfg |
| --- | --- | --- | ---: | --- |
| krea/Krea-2-Turbo | text-to-image | 1024x1024 | 8 | gs=1.0 |

| framework | profile | gpus | single_e2e_s | single/SGLang-Diffusion | single_status | done/reqs | concurrency | p50_s | p50/SGLang-Diffusion | p95_s | p99_s | qps | qps/SGLang-Diffusion | throughput_status | reason |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| SGLang-Diffusion | default | 1 | 0.833 | 1.000x | ok | - | - | - | - | - | - | - | - | not_run | - |
| vLLM-Omni | blackwell-cudnn-static | 1 | 0.941 | 1.130x | ok | - | - | - | - | - | - | - | - | not_run | - |
| LightX2V | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | Checked 2026-12-19 against ModelTC/LightX2V main (a013679eae61): no Krea-2 runner or config exists in LightX2V. |
| trtllm-visual | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | Checked 2026-12-19 against NVIDIA/TensorRT-LLM v1.4.0rc7 / main: no Krea-2 pipeline exists under tensorrt_llm/_torch/visual_gen/models/. |
| ComfyUI | default | 1 | 1.305 | 1.567x | ok | - | - | - | - | - | - | - | - | not_run | - |
| FastVideo | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | Checked 2026-12-19 against hao-ai-lab/FastVideo main (4c41c999980f): no Krea-2 pipeline exists in FastVideo. |

### wan22_t2v_a14b_720p

| model | task | dims | steps | cfg |
| --- | --- | --- | ---: | --- |
| Wan-AI/Wan2.2-T2V-A14B-Diffusers | text-to-video | 1280x720x81 | 40 | gs=4.0,gs2=3.0 |

| framework | profile | gpus | single_e2e_s | single/SGLang-Diffusion | single_status | done/reqs | concurrency | p50_s | p50/SGLang-Diffusion | p95_s | p99_s | qps | qps/SGLang-Diffusion | throughput_status | reason |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| SGLang-Diffusion | b300-noexp | 4 | 89.272 | 1.000x | ok | - | - | - | - | - | - | - | - | not_run | - |
| vLLM-Omni | b300-4gpu-cfg2-usp2-a2a-preencode | 4 | 93.762 | 1.050x | ok | - | - | - | - | - | - | - | - | not_run | - |
| LightX2V | b300-sdpa-vae-compile | 4 | 98.698 | 1.106x | ok | - | - | - | - | - | - | - | - | not_run | - |
| trtllm-visual | blackwell-cudnn | 4 | 93.517 | 1.048x | ok | - | - | - | - | - | - | - | - | not_run | - |
| ComfyUI | blackwell-gpuonly | 2 | 523.056 | 5.859x | ok | - | - | - | - | - | - | - | - | not_run | - |
| FastVideo | - | - | - | - | no_profile | - | - | - | - | - | - | - | - | no_profile | FastVideo main (2b164405c3d1, 2026-10-07) registers Wan2.2-T2V-A14B (examples/serving/openai_wan22_t2v_a14b.yaml), but this harness integrates FastVideo for MiniMax-H3 only (2026-10-08); no command validated. |

### ltx2.5_twostage_t2v_2gpus

| model | task | dims | steps | cfg |
| --- | --- | --- | ---: | --- |
| Lightricks/LTX-2.5-Diffusers | text-to-video | 1920x1088x121 | 8 | gs=1.0 |

| framework | profile | gpus | single_e2e_s | single/SGLang-Diffusion | single_status | done/reqs | concurrency | p50_s | p50/SGLang-Diffusion | p95_s | p99_s | qps | qps/SGLang-Diffusion | throughput_status | reason |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| SGLang-Diffusion | b300-auto-bcg | 2 | 5.090 | 1.000x | ok | - | - | - | - | - | - | - | - | not_run | - |
| vLLM-Omni | b300-2gpu-distilled-usp2-a2a | 2 | 5.541 | 1.089x | ok | - | - | - | - | - | - | - | - | not_run | - |
| LightX2V | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | LightX2V's LTX-2.5 runner (ltx2_5, main 19c19614 = HEAD on 2026-10-24) decodes only with the diffusion VAE: LTX25VideoVAE raises 'LTX25VideoVAE requires a CausalDiffusionVAE checkpoint' for anything else (lightx2v/models/video_encoders/hf/ltx2/model.py), and the runner class fixes video_vae_class, so this case's convolutional decode is not reachable from its config. Its distilled two-stage itself would match (one distilled DiT for both stages, the same 8 + 3 sigmas, CFG 1); a diffusion-VAE row would be different, heavier work. Checked 2026-10-24. |
| trtllm-visual | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | TensorRT-LLM 1.4.0rc1 (the newest release candidate, installed) has no LTX-2.5: its VisualGen ltx2 package serves Lightricks/LTX-2 (19B) only, and nothing under tensorrt_llm/_torch/visual_gen loads Gemma-4, LTX-2.5's text encoder. Checked 2026-10-24. |
| ComfyUI | - | - | - | - | no_profile | - | - | - | - | - | - | - | - | no_profile | ComfyUI master (1a82e6d0) ships an official LTX-2.5 T2V template (video_ltx2_5_t2v): the same distilled two-stage (8 sigmas, x2 latent upsampler, a 3-sigma tail, CFG 1), but on the int8-convrot DiT and text encoder, with the diffusion VAE (ltx-2.5-video-vae-bf16), a stage-2 schedule starting at 0.85, and a prompt-enhancer node. A bf16 graph with the conv VAE (vae/ltx-2.5-video-vae-conv-bf16) and the official stage-2 sigmas is not built or validated yet. 2026-10-24. |
| FastVideo | - | - | - | - | no_profile | - | - | - | - | - | - | - | - | no_profile | FastVideo main (fa2d1324) registers LTX-2.5 distilled (FastVideo/LTX-2.5-Distilled-Diffusers, preset ltx2_5_distilled_two_stage), but this harness integrates FastVideo for MiniMax-H3 only (2026-10-08); no command validated. |

### cosmos3_nano_t2v_720p_189f

| model | task | dims | steps | cfg |
| --- | --- | --- | ---: | --- |
| nvidia/Cosmos3-Nano | text-to-video | 1280x720x189 | 35 | gs=6.0,neg=1 |

| framework | profile | gpus | single_e2e_s | single/SGLang-Diffusion | single_status | done/reqs | concurrency | p50_s | p50/SGLang-Diffusion | p95_s | p99_s | qps | qps/SGLang-Diffusion | throughput_status | reason |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| SGLang-Diffusion | b300-noexp | 4 | 22.732 | 1.000x | ok | - | - | - | - | - | - | - | - | not_run | - |
| vLLM-Omni | b300-cudnn-vaepp-a2a | 4 | 25.410 | 1.118x | ok | - | - | - | - | - | - | - | - | not_run | - |
| LightX2V | blackwell-cfg2-sp2-sdpa | 4 | 42.375 | 1.864x | ok | - | - | - | - | - | - | - | - | not_run | - |
| trtllm-visual | default | 4 | 25.390 | 1.117x | ok | - | - | - | - | - | - | - | - | not_run | - |
| ComfyUI | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | ComfyUI core has no Cosmos3: comfy/ldm/cosmos covers Cosmos Predict1 and Predict2 only (CosmosT2V/I2V, CosmosT2IPredict2/I2VPredict2 in comfy/supported_models.py) at master 88ab4a06, 2026-09-25. |
| FastVideo | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | FastVideo main (2b164405c3d1, 2026-10-07) has Cosmos Predict2/2.5 and GEN3C pipelines but no Cosmos3. |

### minimax_h3_t2va_5s

| model | task | dims | steps | cfg |
| --- | --- | --- | ---: | --- |
| MiniMaxAI/MiniMax-H3 | text-to-video | 1344x768x124 | 50 | - |

| framework | profile | gpus | single_e2e_s | single/SGLang-Diffusion | single_status | done/reqs | concurrency | p50_s | p50/SGLang-Diffusion | p95_s | p99_s | qps | qps/SGLang-Diffusion | throughput_status | reason |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| SGLang-Diffusion | b300-noexp | 2 | 62.286 | 1.000x | ok | 4/4 | 2 | 124.263 | 1.000x | 125.134 | 125.255 | 0.0160 | 1.000x | ok | - |
| vLLM-Omni | b300-2gpu-usp2-static-a2a | 2 | 64.017 | 1.028x | ok | 4/4 | 2 | 127.249 | 1.024x | 128.123 | 128.245 | 0.0157 | 0.981x | ok | - |
| LightX2V | b300-sp2-sdpa-fusion-vaec | 2 | 68.727 | 1.103x | ok | 4/4 | 2 | 137.324 | 1.105x | 138.221 | 138.346 | 0.0145 | 0.906x | ok | - |
| trtllm-visual | b300-omp8-async | 2 | 65.687 | 1.055x | ok | 4/4 | 2 | 129.862 | 1.045x | 130.429 | 130.463 | 0.0153 | 0.956x | ok | - |
| ComfyUI | blackwell-gpuonly | 1 | 307.287 | 4.933x | ok | 4/4 | 2 | 609.827 | 4.908x | 610.397 | 610.459 | 0.0033 | 0.206x | ok | - |
| FastVideo | blackwell-2gpu | 2 | 73.269 | 1.176x | ok | 4/4 | 2 | 146.771 | 1.181x | 147.282 | 147.345 | 0.0136 | 0.850x | ok | - |

### minimax_h3_t2va_5s_4gpu

| model | task | dims | steps | cfg |
| --- | --- | --- | ---: | --- |
| MiniMaxAI/MiniMax-H3 | text-to-video | 1344x768x124 | 50 | - |

| framework | profile | gpus | single_e2e_s | single/SGLang-Diffusion | single_status | done/reqs | concurrency | p50_s | p50/SGLang-Diffusion | p95_s | p99_s | qps | qps/SGLang-Diffusion | throughput_status | reason |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| SGLang-Diffusion | b300-noexp | 4 | 31.657 | 1.000x | ok | - | - | - | - | - | - | - | - | not_run | - |
| vLLM-Omni | b300-4gpu-static-a2a | 4 | 33.182 | 1.048x | ok | - | - | - | - | - | - | - | - | not_run | - |
| LightX2V | b300-sp4-sdpa-fusion-vaec | 4 | 35.482 | 1.121x | ok | - | - | - | - | - | - | - | - | not_run | - |
| trtllm-visual | b300-fa4-omp8-async | 4 | 34.528 | 1.091x | ok | - | - | - | - | - | - | - | - | not_run | - |
| ComfyUI | - | - | - | - | not_run | - | - | - | - | - | - | - | - | not_run | ComfyUI has no sequence or tensor parallelism (its one multi-GPU path splits CFG branches, and H3 runs without CFG), so a four-GPU cell would be its one-GPU number; that number is in minimax_h3_t2va_5s. |
| FastVideo | blackwell-4gpu | 4 | 47.972 | 1.515x | ok | - | - | - | - | - | - | - | - | not_run | - |

### minimax_h3_ref2va_5s

| model | task | dims | steps | cfg |
| --- | --- | --- | ---: | --- |
| MiniMaxAI/MiniMax-H3 | text-to-video | 1344x768x124 | 50 | - |

| framework | profile | gpus | single_e2e_s | single/SGLang-Diffusion | single_status | done/reqs | concurrency | p50_s | p50/SGLang-Diffusion | p95_s | p99_s | qps | qps/SGLang-Diffusion | throughput_status | reason |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| SGLang-Diffusion | b300-noexp | 2 | 95.599 | 1.000x | ok | - | - | - | - | - | - | - | - | not_run | - |
| vLLM-Omni | b300-2gpu-usp2-static-a2a | 2 | 98.649 | 1.032x | ok | - | - | - | - | - | - | - | - | not_run | - |
| LightX2V | b300-sp2-sdpa-fusion-vaec | 2 | 105.330 | 1.102x | ok | - | - | - | - | - | - | - | - | not_run | - |
| trtllm-visual | blackwell-fa4-omp8 | 2 | 104.649 | 1.095x | ok | - | - | - | - | - | - | - | - | not_run | - |
| ComfyUI | blackwell-gpuonly | 1 | 517.627 | 5.415x | ok | - | - | - | - | - | - | - | - | not_run | - |
| FastVideo | blackwell-2gpu | 2 | 107.802 | 1.128x | ok | - | - | - | - | - | - | - | - | not_run | - |

### vidu_s3_avatar_mini_1gpu

| model | task | dims | steps | cfg |
| --- | --- | --- | ---: | --- |
| GensPI/Vidu-S3 | text-to-video | 768x1376x49 | 1 | - |

| framework | profile | gpus | single_e2e_s | single/SGLang-Diffusion | single_status | done/reqs | concurrency | p50_s | p50/SGLang-Diffusion | p95_s | p99_s | qps | qps/SGLang-Diffusion | throughput_status | reason |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| SGLang-Diffusion | default | 1 | 3.434 | 1.000x | ok | - | - | - | - | - | - | - | - | not_run | - |
| vLLM-Omni | default | 1 | 11.218 | 3.267x | ok | - | - | - | - | - | - | - | - | not_run | - |
| LightX2V | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | Checked 2026-12-19 against ModelTC/LightX2V main (a013679eae61): no Vidu S3 runner or config exists in LightX2V. |
| trtllm-visual | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | Checked 2026-12-19 against NVIDIA/TensorRT-LLM v1.4.0rc7 / main: no Vidu S3 pipeline exists under tensorrt_llm/_torch/visual_gen/models/. |
| ComfyUI | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | Checked 2026-12-19 against ComfyUI master (3345662d7ab1): no Vidu S3 local model loader or nodes exist in ComfyUI core (only closed-API partner nodes). |
| FastVideo | - | - | - | - | unsupported | - | - | - | - | - | - | - | - | unsupported | Checked 2026-12-19 against hao-ai-lab/FastVideo main (4c41c999980f): no Vidu S3 pipeline exists in FastVideo. |
