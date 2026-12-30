---
name: diffusion-framework-benchmarking
description: Use when planning, running, extending, or interpreting diffusion framework benchmarks across SGLang-Diffusion, vLLM-Omni, LightX2V, diffusers, or similar systems, especially when comparing single-request latency, throughput, command profiles, framework versions, model support, fairness, failure reasons, or report/image generation in diffusion-bench-framework.
---

# Diffusion Framework Benchmarking

## Goal

Produce reproducible, fair, and actionable performance data for open-source diffusion serving frameworks. The benchmark is a guardrail for SGLang-Diffusion, so invalid comparisons are worse than missing data.

### Permanent Target Bars (vs `next-best`, fastest non-SGLang competitor per cell)

1. **Zero losing cells**: every comparable cell must be `>= 1.00x` (`sglang <= next-best` in latency, `sglang >= next-best` in throughput).
2. **Non-hot models**: lead `next-best` by **≥ 5%** (`>= 1.05x`).
3. **Hot models + VideoBench (`inferencex.semianalysis.com/vgx` — MiniMax-H3, Wan2.2, etc.)**: lead `next-best` by **≥ 10%** (`>= 1.10x`).

### 2027 Strategic Priorities (aligned with `~/sglang-notes/multimodal_gen/strategy-2027.md`)

- **Primary North Star**: **`$/video-min`** (and `$/video-clip`), with `$/1K images` secondary; allocate 75–80% of optimization/benchmark effort to video models (Wan2.2, MiniMax-H3, LTX-2.5/2.3, Vidu-S3, Cosmos3).
- **Hardware coverage**: Tier-1A AMD MI355X / MI350X (plus RTX PRO 6000 96GB Tier-2) alongside Tier-1B NVIDIA B300/B200/H200/H100 non-regression.

## Default Run Configuration (Complete Cross-Framework Run)

The concrete run matrix — which frameworks, which models/cases, which workloads, and each framework's best-known command per case/hardware — is **explicit config, not prose**: it lives in `configs/benchmark/` (per-case files under `cases/`, plus `frameworks.json` and `workloads.json`). Regenerate `configs/comparison_configs.json` with `scripts/build_benchmark_config.py`, which **fails if any case leaves a framework unclassified**. See `configs/benchmark/README.md` and the auto-generated `configs/benchmark/MATRIX.md`. This section is the *policy* those files must satisfy.

Unless the user asks otherwise, a complete cross-framework run defaults to:

- **Version policy: latest-vs-latest.** SGLang runs `origin/main` HEAD; every competitor runs its newest line — `vllm` newest, `vllm-omni` main HEAD, `LightX2V` main HEAD, newest `trtllm` release candidate, ComfyUI master HEAD, FastVideo main HEAD. Override every competitor `*_INSTALL_SPEC` to latest and record each resolved version/commit in the result artifact. Pinned snapshots (the version sets in the Install reference and in `manifests/`) are **only** for reproducing a specific dated historical report — do not silently inherit an old pin for a fresh run.
- **Framework scope: all frameworks.** Include `sglang`, `vllm-omni`, `lightx2v`, `trtllm-visual` (image cases), `comfyui`, and `fastvideo` (MiniMax-H3 cases). `diffusers` is an optional correctness/baseline reference, labeled as such. A complete run includes every framework in scope; cells a framework can't run are classified (`unsupported` / `no_profile` / `failed` / `not_run` / `invalid`), never silently dropped.
- **Execution environment: a freshly-acquired `rx devbox` H200.** Acquire a fresh H200 via the `rx` CLI (see the `rx-devbox` / `remote-development` skills) as the default machine; 2-GPU is the standard profile budget. Keep conflicting competitor frameworks in isolated virtualenvs. The local MacBook cannot run these benchmarks.

When the user explicitly narrows any of these (a single framework, a pinned ref to reproduce, an existing machine), follow that instead — these are defaults, not overrides of an explicit request.

## Canonical Scripts For A Round

Start from these. They exist because the same work was improvised on a devbox
once, and the improvised version had bugs the checked-in one does not.

| Step | Script | Notes |
|---|---|---|
| Check competitor commands are current | `scripts/check_competitor_recipes.py` | Run before a round. Lists every profile whose `upstream_recipe` path has commits newer than the recorded one (exit 1): re-derive a stale competitor command from its current recipe before measuring. Exit 2 means GitHub could not be asked, which is not "fresh". |
| Install a competitor | `scripts/install_comparison_frameworks.sh <fw>` | **Pins nothing it does not have to.** It no longer forces `transformers<5` on LightX2V -- that pin capped `huggingface_hub<1.0`, broke every `diffusers.pipelines.*` import, and published FLUX.2 as a `failed` cell for weeks. Override an `*_INSTALL_SPEC` only to reproduce a dated report. |
| Check what the harness sends LightX2V | `scripts/validate_lightx2v_payloads.py` | Seconds, no GPU: `--dump` every LightX2V cell's startup config and payload in the harness env, `--check` them in the LightX2V venv against the request model it deploys (per model since #1673). Run after every LightX2V install. |
| Upgrade an EXISTING venv | `scripts/upgrade_framework_stack.sh <fw> [pkg ...]` | For a reused box, where reinstalling means another flash-attn source build. Aborts if torch moved (the compiled attention extensions are built against it) and health-checks before you measure. Re-measure every cell that framework appears in. |
| Run the matrix | `scripts/run_b200_cross_framework_20260912.sh` (case list) via a dated wrapper like `scripts/run_b200_final_20260913.sh` (settings) | Keep the wrapper in the repo -- `publish_bench_run.py --reproduce` is existence-checked, and pointing it at the case list alone documents half the run. |
| Compare serve-arg variants | `scripts/tune_sglang_serve_args.sh <case> <rounds> 'tag=args' ...` | Interleaved rounds, clears the cards between arms, echoes the FULL served command (extra args APPEND, so a repeated flag relies on last-wins). Found Cosmos3 T2I's 25%. |
| Ask what the tuning is worth | `scripts/run_profile_vs_default.sh` (`PVD_ONLY=residency` isolates residency) | Interleaves the pinned profile against a config with the sglang tuning flags stripped, so "how much does our tuning buy over the runtime's own choice" is measured rather than asserted. `scripts/compare_profile_vs_default.py` does the stripping and prints any flag it cannot classify -- that print is how six residency flags were found. |
| Check the box before a round | `scripts/gpu_health_probe.py` | One minute: bf16 GEMM per GPU, then a 2-GPU all-reduce. Run it on every fresh box and again whenever cells slow down. The 2026-10-10 MI355X node ran every card at ~1465 TFLOP/s alone while a 128 MB all-reduce took ~600 ms (0.2 GB/s over XGMI links reporting Up); H3 crawled at 100+ s/step for hours before the transport was looked at. |
| Run harness arms from a plan file | `scripts/run_plan_ab.sh` (`DBF_STATE_DIR=... PLAN=<file> PLAN_TAG=<tag>`) | Interleaved arms, a fresh server per arm, one GPU-lock hold, a host/GPU snapshot before and after every arm, a 1 Hz `nvidia-smi` trace, MP4 md5s and an encode probe. An arm's profile is selected by name through the framework's own variable (`SGLANG_BENCH_SGLANG_PROFILE`, `DIFFUSION_BENCH_<FRAMEWORK>_PROFILE`); `scripts/tests/test_plan_ab_passes_profile_env.sh` pins that, because a wrong or empty variable auto-selects and the arm measures the wrong command under the right name. Generalises `scripts/b300_supp_20261102/run_supp_ab.sh` (hard-wired to that box). Start it from outside the checkout (`/workspace/<round>/extra/`) so every row keeps the matrix's harness commit. |
| Serialise GPU jobs | `scripts/gpu_job_lock.sh` | `source` it, then `gpu_lock_acquire`. Mandatory for anything that clears the cards; see **Two jobs on one box**. |
| Ask what a measurement costs | `scripts/probe_perfdump_cost_20260913.sh` | One server, the variable toggled request-by-request. Template for "does X cost anything": hold everything else constant in one process rather than comparing runs. |
| Ask where a spread comes from | `scripts/probe_zimage_bimodality_20260913.sh` | Records client AND server time per request, splits at the midpoint between modes. |
| Ask how often it happens | `scripts/probe_zimage_across_instances_20260913.sh` | Restarts the server N times. Needed when the thing that varies is the instance, not the request -- more repeats inside one instance cannot see it. |
| Merge, gate and publish | `scripts/merge_and_publish_run.sh <glob> <run-id> <label> <gpu> <reproduce> [--live] [--note K=V]` | Dry run by default. Hard-fails on command drift, on merged mid-run checkpoints, and on any cell that loaded a native fallback. |
| Check the harness itself | `scripts/tests/run_all.sh` | Picks an interpreter that can import the harness, and says so when none can -- three tests import `requests`, and running them with the system python3 looks exactly like three failures. |

Remote mechanics: `scripts/rxrun.sh` (retries transport failures only) and
`scripts/rxpull.sh` (verified pull). Both have the gotchas that bit this round
recorded under **Running Benchmarks**.

## Non-Negotiables

- **Goal = best performance under no precision loss.** Split optimizations by whether they change the output:
  - **Lossy — keep OFF** (they change the output, so they are not part of a no-precision-loss comparison, unless a case explicitly compares those semantics): response cache, Cache-DiT / TeaCache / feature-caching (approximate step caching), precomputed outputs, quantized checkpoints/weights (int8/fp8), reduced steps, distilled weights, and int8/approximate attention (SageAttention, sparse/block-sparse).
  - **Lossless — turn ON for every framework** (same dtype + same algorithm → same output; disabling them undersells a framework's real capability): torch.compile / kernel fusion, TensorRT engines (same dtype, no quantization), the fastest exact-precision attention, TP / CFG / sequence parallelism, continuous batching. Run with `DIFFUSION_BENCH_DISABLE_TORCH_COMPILE=0` (the harness then drops vLLM's `--enforce-eager`, does not set `TORCH_COMPILE_DISABLE`, and defaults LightX2V `use_compile=true`).
- **CUDA graph is production-realistic only when captured at the served concurrency.** It needs extra VRAM, and a concurrency-1 capture can make a *single-request* number unrealistically perfect in a way that does not survive real traffic — so the headline metric is throughput under real concurrency (see below), never a single-request figure. If a framework/model's compile path breaks, OOMs, or would need a precision-changing setting (e.g. forced TF32), fall back to eager for that cell and note it — do not fold a broken or precision-changed cell into the main comparison silently.
- Keep external frameworks in isolated virtualenvs when dependencies conflict with SGLang.
- Never treat startup failure, import failure, OOM, timeout, compile stall, or NaN as latency data.
- **Before classifying an OOM as a real capacity wall, audit the OOM message itself for contamination.** PyTorch's OOM text lists every other process NVML sees on that GPU ("Process X has N GiB in use") — reconcile the numbers: if `own use + foreign use ≈ total capacity` and the allocation would have fit without the foreign share, the OOM is contamination, not capacity. Two published cells were wrong this way on the shared h100 devbox (2026-07-29): `wan22_i2v` "loader cross-rank conflict" was concurrent sessions colliding (clean rerun starts fine, peak 75.5/79.2GiB), and `wan22_t2v` throughput's conc2 decode OOM was an **orphan worker from the previous case** (PID 506412 holding 5.93GiB for 25 min; own use 72.98/79.18 → the 346MiB decode allocation had ~6GiB headroom when clean). Orphans leak *between cases inside one batch run*, not just between sessions — verify GPUs are empty at each case boundary, and check foreign PIDs' birth time against your own run's start before blaming the model or loader.
- Compare single-request latency with single-request latency, and throughput with throughput. Do not mix the two in one conclusion.
- A complete cross-framework run must include both single-request e2e AND a multi-request server throughput workload (several concurrent requests) — a single-request-only run is incomplete. Report the two sections separately. **Throughput is deliberately NOT full-matrix** (user directive, 2026-08-19): single_e2e covers every case, throughput covers a representative pair only — one popular image model and one H3 video case. It is opt-in per case via `"throughput": true` in the case file (currently `qwen_image_21_t2i_1024` + `minimax_h3_t2va_5s`; the image half moved off `flux1_dev_t2i_1024` when the FLUX.1/FLUX.2 rows were retired for FLUX.3 on 2026-10-15, because no other framework serves FLUX.3 yet and a sglang-only throughput row compares nothing); the runner prints which cases it ran and how many it skipped. Rationale: batching is default-off in every framework today, so a full throughput sweep costs hours and re-derives 1/latency for every cell.
- Track actual framework version/ref, selected command profile, hardware, GPU count, sampling params, dimensions, frames, concurrency, and actual server command in result artifacts.

## Fairness Checklist

Before accepting a number, verify:

- same model weights or an explicitly documented equivalent model path
- same task type, prompt, seed, resolution, `num_frames`, FPS, steps, guidance/CFG, scheduler semantics, dtype, and VAE path
- same output count and response format expectations
- intended GPU class and GPU count are recorded; H100/H200 may need different profiles
- warmup is comparable and not dominated by cold model download or compile
- framework-specific fast paths are fair: fast attention is fine; hidden caches or lower-quality models are not
- attention backend: give **each framework its fastest exact-precision kernel** for the hardware. They need NOT be identical across frameworks — sglang FA4, LightX2V FA3, vLLM FlashInfer are all fair against each other because they are the same *precision class* (exact softmax), and "best lossless perf" means each framework runs its fastest exact kernel, not a lowest-common-denominator shared one. Exact/full-precision attention (FlashAttention 2/3/4, FlashInfer, Torch SDPA) is that fair-swappable family — pick the fastest available member per framework. Quantized or approximate attention (SageAttention int8 QK, block-sparse/sparse attention, distilled attention) is a *different numeric class*. Do not silently substitute a quantized/approximate backend for a competitor when the reference (e.g. SGLang's backend for that case) runs full precision — that lets the competitor trade away accuracy the reference isn't trading away, which inflates its speed unfairly. If the only working backend on the target hardware is a different numeric class, either keep hunting for a same-class option, mark the cell `no_profile`/`failed` with the root cause, or run and report it as an explicitly labeled different-precision data point — never fold it into the main comparison unlabeled.
- latency metric is unified across frameworks on **client-side wall clock** — it is the only framework-agnostic, consistently-defined number. Server-side timers (e.g. SGLang's perf-dump `total_duration_ms`) are framework-specific and not emitted by every framework, so keep them only as per-framework diagnostic annotations, never as the cross-framework headline.
- single-request latency is a **steady-state median of several back-to-back requests after warmup**, not one isolated request. A single shot can absorb a cold/idle-path artifact. **The famous "vLLM-Omni stalls ~55s while its engine runs in ~1s" was never vLLM's stall — it was ours** (fixed 2026-09-12): `requests` reads a response body in 10 KiB pieces, each of which cost ~134ms against that server, so a 4.2MB image reply burned ~55s in the client while the harness's timer ran. Same request, same server: curl 3.28s, requests default 58.20s, requests at a 256 KiB read size 3.29s. Measured POSTs now drain their own body (`_post_drained`). The lesson generalises: when a framework's client latency dwarfs its own server-reported `e2e`/exec time, **suspect the harness before the framework** — compare against `curl -w '%{time_total}'` on the identical request, which takes the client out of the loop. Image cases repeat cheaply (≈5); video is expensive, so warm harder (≈3) and repeat fewer (≈2). If the repeats do not converge — or the single-request median exceeds the steady-state throughput p50 for the same case — the number is untrustworthy: mark the cell an anomaly and withhold the value (do not publish a stalled number as if it were latency). throughput records `num_requests`, concurrency, p50, p95, p99, and QPS; continuous load does not hit the isolated-request stall.
- **A 5-repeat median converging tightly (low variance) is NOT proof the number is representative — sglang H100 image cases showed a cross-process bimodal latency pattern that this check alone would miss.** Discovered 2026-07-29 (full 18-case rerun): `qwen_image_2512_t2i_1024` (no-CFG, Ulysses profile) measured 9.15s in the original run with a *tight* 9.0–9.19s spread across its 5 repeats (2% variance — looks perfectly converged by the rule above), but two independent re-runs of the exact same command landed at 5.78s and 5.74s (each also tightly converged, 1–2% variance). `flux1_dev_t2i_1024` (TP=2 profile) showed the same shape: 6.92s original vs 4.32s on independent re-run. The server process appears to lock into one of two stable performance regimes at startup/warmup and stay there for its whole lifetime — every request in that process's 5-repeat window agrees with each other, but a fresh process can land in the other regime entirely. Root cause unconfirmed (suspected torch.compile cache reuse or NCCL topology-selection non-determinism across process restarts on a devbox that's been running many hours of mixed cases); tracked as a standalone sglang investigation, not fixed here. **Practical implication: when a single_e2e number looks surprising (a framework that should be fast reads slow, or vice versa), re-run that one case as an independent fresh process 1–2 more times before trusting either number — don't just trust a tight within-run spread.** Not every case is affected (5 other sglang image cases re-checked independently in the same run were stable within 2%), so this isn't a blanket "always re-run everything," but a surprising result is a specific trigger to re-verify with a fresh process, not just a fresh set of repeats. Evidence: `reports/h100x4-full-20260728/bimodal-evidence-*.json` and `other-case-recheck/`. **A video "bimodal" that wasn't (2026-07-30 postmortem, keep for method value)**: `wan21_i2v` single vs throughput showed a rock-stable 26% per-request gap (52.8s vs 66.1s denoise) that was chased through machine-state, GPU-frequency, and concurrency-slowdown theories before turning out to be a **harness parameter bug** — bench_serving's multipart video branch dropped `num_inference_steps`, so throughput silently ran the model-default 50 steps against the 40-step case (66.1/52.8 = exactly 50/40; per-step identical at 1.32s). The tell that was available from minute one: **count the progress-bar steps in the runlog** (single 40/40 vs throughput 50/50). When two modes of the same case disagree, diff the *executed request parameters* (steps, guidance, frames, size from server logs) before theorizing about serving behavior. The chase did permanently establish two facts worth keeping: sustained full load on this H100 machine always settles at ~1455MHz under the 700W power cap (both frameworks, all windows — clock state is background, not a per-cell variable), and a controlled same-server serial→conc2→serial A-B-A with hand-pinned request params is the definitive discriminator for concurrency effects.
- framework version parity: when sglang runs `origin/main` (latest), competitors must also run latest (git main HEAD / newest release), not a stale pinned ref — latest-sglang vs an old competitor pin is not a fair comparison
- **Every request path (probe curl AND harness code path) must pin the case's FULL sampling params — a silently-defaulted param produces a clean-ratio phantom.** Two same-day cases (2026-07-30): (1) a rebase-verification curl omitted `guidance_scale: 1.0` → server default ran two forwards/step → every figure 2×, nearly misdiagnosing an on-target optimization stack as a regression; (2) bench_serving's multipart video branch dropped `num_inference_steps` → wan21_i2v throughput ran 50 steps against the 40-step case → a phantom "26% concurrency slowdown" that survived three days and an ABAB rerun (both published cells lost to LightX2V purely from this). The tell is always a clean ratio (2×, 50/40) against a trusted number. Rules: build probe requests from the case JSON's params; when adding a request-construction branch to the harness, diff its emitted fields against the sibling branch (the multipart branch lagged the JSON branch); when a number diverges across modes or from the published cell, verify the EXECUTED params from server logs (progress-bar step count, logged sizes) FIRST, before machines, clocks, or code.
- **Every video cell encodes the MP4 like its closest competitor (2026-10-24).** The encode is inside every video latency and the defaults differ: sglang x264 fast/CRF 25, vLLM-Omni ultrafast/CRF 18, TRT-LLM medium/CRF 23 (hard-coded), ComfyUI medium/CRF 18, FastVideo ultrafast/CRF 23. Every framework whose encoder is configurable gets the closest competitor's preset and CRF through the case (sglang `x264_preset` + `output_compression`, CRF = int((1 - c/100) * 51); vLLM-Omni `extra_params.video_codec_options`; LightX2V H3's launch `video_codec_options`; ComfyUI SaveVideo's crf), with a `_note` citing the source lines; a hard-coded one is recorded in the case. LTX-2.5 is why: vLLM-Omni's ultrafast/18 against sglang's fast/25 was ~0.28 s of a 6 s cell. Check a row with `scripts/probe_mp4_encode.py`, which reads x264's options string from the stream.
- **Every request carries its own conditioning inputs (2026-09-30).** sglang keeps an exact, content-hashed cross-request conditioning cache (text-encoder outputs, VAE/image encodings), so a repeated prompt or reference image skips its encoders from the second request on -- a cache no competitor has. ComfyUI's node cache was already defeated by `__bench_nonce`; sglang's was not, and the harness sent one identical request per case. Now each request a server sees (warmups, adaptive warmups, measured repeats, the diagnostic, bench_serving's warmup and requests) appends `(take NN)` to the prompt -- two digits, because across tags digits keep the token count on every tokenizer the cases use (T5 varies, but FLUX pads it to 512) while a letter tag costs one token less than a digit tag -- and carries the reference image with two 8x8 grey squares at its centre (sglang#41689's corner is center-cropped away by Cosmos3 I2V), as bytes on every path: MiniMax-H3 Ref2VA's sglang `conditions[].uri` is a `data:` URI now, not a URL the server downloaded inside the measured window. Seeds and sampling params stay the case's. **Negative prompts carry the same tag since 2026-10-23**: sglang's cache keeps negative encodings on purpose (`get_or_compute_negative_text_embedding` under `prefer_conditioning_cache`), so LTX-2's fixed 1078-character negative went through Gemma-12B once per server while TRT-LLM and vLLM-Omni re-encoded it per request. `_request_case` tags every non-blank `negative_prompt` at the case's top level, in `request_extra`/`framework_request_extra` (any depth) and in ComfyUI's workflow params (never the graph: its inputs are placeholders); a blank one stays blank, because a tag would add work. A negative the server supplies itself cannot be tagged, so where sglang would fall back to its own default under CFG (Wan2.2, LTX-2.3) the case sends that default explicitly through `framework_request_extra.sglang`, byte-identical. Rows carry `request_inputs: distinct-per-request`; **numbers published before it carry the cache's bias on encoder-heavy cases** (text encoding is ~10% of a Z-Image request; Qwen-Image-Edit's ~0.45 s image encode was skipped), so compare across the change only where encoding is negligible. `scripts/tests/test_distinct_request_inputs.py` drives every framework's request builders through every phase and checks what the server would receive.

## Command Profiles

Every framework entry should carry `command_profiles`, not just inline args.

- Use `sglang_ref` or `framework_ref` to pin the release, commit, package version, or meaningful upstream line.
- Split profiles by hardware when best commands differ, for example `h100-80gb-2gpu` vs `h200-2gpu`.
- Split profiles by framework version when the best command changes across releases.
- Temporary extra serve args are acceptable for probes, but formal report data must promote the command into `command_profiles` and rerun through the profile before updating raw results.
- For SGLang failures, fix the backend or add a stable hardware-specific profile before using the comparison.
- For non-SGLang frameworks, seek the fastest fair command too; do not leave a slow default if upstream has a documented faster path.
- **Competitor commands are re-derived every round from the competitor's current recipe for the target hardware, and carry `upstream_recipe` (`repo`, `path`, `commit`, `commit_date`, `section`) (2026-09-30).** MiniMax-H3 is why: vLLM-Omni's 2x24/32 GB consumer recipe (TP2 + distributed layerwise offload + eager) ran on 183 GB B200s in every round from 2026-08-07 to 2026-09-25, while the same recipe had documented a high-memory configuration (no offload, regional compile, "Do not add `--enforce-eager`"; written for 4 GPUs, so scale it to the case) since its first version (24741961e, 2026-08-03). `scripts/check_competitor_recipes.py` flags a recorded recipe that has moved; the build lints the competitor profile SELECTED on datacenter hardware for eager/offload as it does sglang's, and `SELECTED.md` lists every framework's command.
  - **Search the recipe's dimensions; one section is not the competitor's best (measured 2026-09-30, 50-step H3 T2V+A, same box and Omni build 56763cd per GPU).** 2xB200: consumer command 78.38 s; high-memory section at USP2 + TRTLLM_ATTN 79.4 s; TP2 resident + compile + cuDNN + `--text-encoder-tp-size 2` + VAE patch parallel 2 (the two-GPU section without its capacity switches) 73.55 s; sglang 72.3 s. 2xH200: 168.67 / 151.23 / 148.95 s for the same three, sglang 145.4 s. The published H3 leads (8% B200, 20% H200) were mostly the stale command. Two variants were not enough: the first pair made the consumer command look like Omni's best on B200.
  - **Ref2VA: hand every framework the reference at the official size.** The official pipeline (diffusers' MiniMax-H3 modular `reference_image_short_edge`, sglang's reference_encoding.py) resizes an image reference to a 2048px short edge, upscaling allowed. vLLM-Omni stopped upscaling on 2026-09-28 (#8253, "bugfix"), so a small test image reached it at ~8x fewer reference tokens: its Ref2VA went from +51% over its T2VA to +7% (84.6 s against sglang's 110.9 s on 2xB200) -- less work, not a faster engine. The case now declares `reference_short_edge`/`reference_multiple` and the harness resizes before the per-request mark, for all frameworks.
  - **FastH3 8-Step V2 on vLLM-Omni** needs revision 71a17d72 (the current 3da2ddfe removed `provenance.json`, which its loader reads -> FileNotFoundError) and fastvideo-kernel 0.3.5 installed `--no-deps`: the `vsa` extra's 0.3.4 dies on H200 with an illegal instruction, and 0.3.5's declared torch==2.12.0 downgrades vLLM's torch 2.13 (startup: `operator torchvision::nms does not exist`). On sglang, `MiniMaxH3SamplingParams` fixes `guidance_scale` (init=False), so a request carrying it gets a 400 whose reason is not in the server log. **sglang runs VSA-H3 only when it is selected** (`--component-attention-backends transformer=video_sparse_attn_h3`, since sglang#37662); without it the DiT runs dense FA and skips the trained compression gate. The profile omitted it from 10-08 to 10-11, so sglang measured dense attention against vLLM-Omni's VSA (4xH200: 12.64 s dense vs 10.0 s VSA). Grep the server log for `Using video_sparse_attn_h3 attention backend` before trusting a FastH3 row. vLLM-Omni's fastvideo-kernel 0.3.5 wheel has no sm_90 TK op on H200, so it runs FastVideo's Triton kernel (5.26 ms against sglang's 4.38 ms on one VSA call).
- When upstream support changes, update install specs and profiles before claiming unsupported. Example: latest LightX2V supports LTX-2/LTX-2.3 even if an older pinned commit did not.
- When a case's default attention backend fails only on specific hardware (e.g. a Hopper-only precompiled kernel on Blackwell), the hardware-specific profile should first try another backend from the *same precision class* (another full-precision kernel: FA2/FA3/FA4/FlashInfer/SDPA). Only reach for a cross-class substitution (full-precision -> quantized/approximate) as a last resort, and label it explicitly in the profile `description`/`notes` and in the report — it is not a drop-in "fastest working" pick.

## Framework-Specific Pitfalls

- SGLang-Diffusion should not have failed cells in the final matrix. Treat SGLang import errors, NaNs, wrong scheduler behavior, OOMs, or request failures as bugs or bad profiles to fix before publishing.
- A sglang cell that gains far less from Blackwell than its neighbours is a signature to profile, not a command to tune. Ideogram-4 was 3.42 s on B200 against 3.76 s on H200 while the other cells ran 1.7-2.6x faster: on sm100 the default attention backend is DYNAMIC_CUDNN_SDPA, USPAttention's masked fast path only served FA, so its all-valid mask became a dense SDPA mask and every call ran PyTorch's `fmha_cutlassF_*_sm80` (47-54% of each step). sgl-project/sglang#41309 routes all-valid masks to the backend kernel (TP2 3.42 -> 2.20 s). Look for `fmha_cutlassF` in a torch profile of the denoising loop.
- **Diffusion performance on multi-GPU Blackwell is not tracked by sglang CI.** `nightly-test-diffusion` is `runs-on: 4-gpu-h100`; the only Blackwell diffusion job anywhere in the workflows is `pr-test-multimodal-gen`'s **1-gpu-b200** correctness test. So a Blackwell perf gap can persist indefinitely without anyone seeing it -- which is what happened: wan22 measures **4.81 s/denoise-step and 2.19s VAE decode on 4xH100** (nightly, 2026-09-11) against **18.51 s/step and 25.16s decode on 4xB200** (2026-09-12, sglang two days newer). **It is not an sglang regression**: vLLM-Omni on the same B200 box measures 927-951s against its own 250.6s on H200 -- 3.7x, where sglang's gap is 3.2x -- so sglang is in fact 30% FASTER than vLLM-Omni there and both frameworks are hit about equally. That also rules out sglang-only knobs such as `--performance-mode speed`. Check the competitor before concluding a regression; one framework's number is a ratio without a denominator. Same `fa` backend on both sides, same cfg-parallel + ulysses-2 world_size 4, same 40 steps and dims, and both skip the Wan VAE fused fast path (it is gated off by `use_parallel_decode and world_size > 1`) -- so the gap is not the backend, the parallel config, or the fast-path gate. When a Blackwell video number looks wrong, get the nightly's own command and stage timings out of the Actions log (`gh run view --job <id> --log`, grep `average time per step` / `DecodingStage] finished`) and compare stage by stage; the nightly runs sglang's OWN CI case definitions, whose serve_args differ from this repo's, so hardware is never the only variable.
- **The poll interval is a quantum on every async (video) latency** -- the recorded number is the first tick AFTER the work finished. At the old 1s, every sglang video result in the nightly sat at N x (1s + ~4ms), readable straight off the data because the fractional part scales with the integer part. Harmless on a 200s case, ±7% on ltx2.3 (13-17s), where it made the nightly series look like alternating regressions and recoveries. Now `POLL_INTERVAL_S = 0.2`; `scripts/tests/test_poll_interval_shared.py` keeps every framework on the same ruler. **Video numbers after 2026-09-13 read up to one old quantum lower than earlier published ones.**
- **sglang on Blackwell: trust its measured auto-selection; do NOT pin `--attention-backend fa`.** Every case without an explicit backend resolves to an SDPA variant on B200 (`dynamic_cudnn_sdpa`, or `torch_sdpa` for minimax-h3) while cosmos3 pins `fa` -- which looks like a mis-selection, especially next to a video case running 3.3x slower than its H200 figure. It is not. Measured on 4xB200, forcing `fa`: wan22 751.6s vs 689s auto (9% worse), ltx2 7.52s vs 6.02s (25% worse), minimax-h3 74.16s vs 73.64s (equal). #38689's measured selection is doing its job on Blackwell, so leave it alone and look elsewhere for a slow video case. (Whether cosmos3's pinned `fa` still beats auto on B200 is untested.)
- **vLLM-Omni on Blackwell: use `CUDNN_ATTN`.** `DIFFUSION_ATTENTION_BACKEND=FLASH_ATTN` is a Hopper-only precompiled kernel and vLLM-Omni refuses it on sm_100 ("FLASH_ATTN was explicitly selected but is unsupported"), killing the server at worker init. `FLASHINFER_ATTN` starts and serves static image shapes fine (zimage, flux) but dies under torch.compile on dynamic shapes -- `AsPythonConstantNotImplementedError: SymNodeVariable() is not a constant` inside the FlashInfer backend's `_ensure_plan` -- seen on qwen-image and cosmos3 t2v. Measured on B200 for qwen-image: CUDNN_ATTN **2.741s**, TRTLLM_ATTN 3.274s, FLASH_ATTN_HUB and TORCH_SDPA would not start, FLASHINFER_ATTN 500s. The env value is `TORCH_SDPA`, not `SDPA` (the class's `get_name()` and the env vocabulary differ; a wrong value fails at worker init with the valid list in the message). **Audit the selection before a run rather than debugging cells afterwards**: resolve every case's vllm-omni profile for the target hardware and print its backend -- all six vLLM-Omni failures in the first B200 matrix were this one cause, and one pass over the config would have found them in seconds.
- **Round 2026-10-22 (RunPod 4xB300; dbf 320a118). What caught us:**
  - **A/B candidates: name them `cand-*`, and select them with `DIFFUSION_BENCH_FRAMEWORK_PROFILE=<name>`.** A profile matches a hardware class if the class token is a substring of its NAME, so `h200-cudnn-vsa-candidate` was auto-selected on H200 before any A/B had run. `--hardware-profile cand-x` doesn't work either: run_comparison keeps only known hardware tokens and silently falls back to the default. `scripts/run_competitor_arms.sh` does both correctly. After promoting a candidate (copy it, add the hardware, put it first), give it the base profile's `upstream_recipe`, or the build reports it as untracked.
  - **vLLM-Omni `--no-diffusion-compile-dynamic` (the docs' setting for fixed shapes) is worth up to 28%.** On B300: Qwen 2-GPU 1.56 vs 2.14 s, H3 69.40 vs 70.22 s, Qwen T2I about 1%, Cosmos3 T2I a tie. Every vLLM-Omni Blackwell profile carries it now.
  - **vLLM-Omni LTX-2 must be told to run two-stage.** `Lightricks/LTX-2` resolves to the one-stage `LTX2Pipeline` unless `--model-class-name LTX2TwoStagePipeline` is passed. Without it the row ran 40 full-resolution steps against sglang's half-resolution steps plus refine. Its recipes also default stage 1 to the LTX-2.3 guider (four passes a step), so the request pins plain CFG through `extra_params`.
  - **FastH3 V2 on vLLM-Omni needs `VLLM_OMNI_VSA_KERNEL_SPEC=fastvideo-kernel==0.3.5` exported at install time.** Without it the request fails: `VSA auto cannot use FlashInfer (SM120 only) and fastvideo-kernel is unavailable`. The setup script exports it now. The recipe's cuDNN-VSA provider at 4 GPUs hung on B300 in the first request (600 s collective timeout).
  - **TRT-LLM on RunPod: set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`.** The harness's `expandable_segments:True` makes rank 0's CUDA IPC handoff use `pidfd_getfd`, which RunPod containers deny. Every request then logged `pidfd_getfd: Operation not permitted` and hung until the read timeout. The trtllm entries carry the override and an `extra_env_reason`.
  - **LightX2V outside its image: torch 2.11 plus `sglang-kernel==0.4.4`.** The torch constraint (see "Installing a competitor when the box's torch has moved on") is half of it. The image also ships sglang-kernel, which LightX2V's RMSNorm uses; without it LightX2V silently falls back to a torch implementation. The installer adds it `--no-deps` (`LIGHTX2V_SGL_KERNEL_INSTALL_SPEC`).
  - **Three workload audits after the matrix found unequal work in the harness itself (2026-10-23).** (1) sglang counts MiniMax-H3 DiT forwards since sglang#38671 (2026-10-10; `time_request.py`: `linspace(1, 0, num_steps + 1)`), and the harness still sent it the case's 50: every base-H3 sglang row ran 50 forwards on a 51-point grid (`infer_steps: 50`, `50/50`) against everyone else's 49 on the official grid, ~2% more work and a different schedule. The H3 cases now send sglang `num_inference_steps: 49` (`scripts/tests/test_h3_step_semantics.py` translates every framework's count). (2) Fixed negative prompts were served from sglang's conditioning cache (see the Fairness Checklist). (3) sglang answered JPEG q75 for Z-Image, FLUX.3 and Ideogram-4 while every competitor encoded PNG; every image request now asks for PNG through its framework's field (`IMAGE_FORMAT_FIELD`: sglang/vLLM-Omni `output_format`, TRT-LLM `format`, which 422s on `output_format`; LightX2V's sync endpoint and ComfyUI's SaveImage are PNG already). When a cell's numbers do not add up, diff what each framework was actually asked to do before tuning anything.
  - **The harness's `expandable_segments:True` also disabled sglang's IPC all-to-all on RunPod.** Every sglang SP cell logged `IPC all-to-all (multi-rank) unavailable (pidfd_getfd: Operation not permitted); using NCCL` -- the same denied call that hung TRT-LLM. Grep sglang SP runlogs for that line on any container host; `cand-noexp` (wave 4) measures the override.
  - **OMP_NUM_THREADS is set by nobody in the harness, and only some frameworks cap themselves.** sglang caps each worker at min(16, cores / GPUs) (`gpu_worker._worker_cpu_intra_op_threads`), vLLM-Omni's workers take 1 (`set_multiprocessing_worker_envs`), LightX2V's torchrun sets 1; TRT-LLM and FastVideo keep one thread per core in every worker. TRT-LLM's H3 cells then spent 5-11 s on the CPU before denoising (`row_timestep_plan`), so its `cand-omp8` arms test a per-framework env, not a harness-wide one: setting it globally would override the caps the other three choose themselves.
  - **TRT-LLM attention backends are constrained per model.** H3 under Ulysses takes only VANILLA or FA4 (`pipeline_minimax_h3.py`), and VANILLA turns a sequence that Ulysses must pad (37,742 rows % 4 = 2; Ref2VA's 49,651 % 2 = 1) into masked SDPA every block; Cosmos3 cross-attention refuses CUTEDSL under Ulysses or Attention2D; the cuDNN backend raises on a key_padding_mask. Check `seq % ulysses` before reading a VANILLA-vs-FA4 result from another cell.
  - **Wave selection: `WAVE=<n>` in `scripts/run_b300_ab_20261022.sh`, `AB_DRY_RUN=1` to list the plan.** AB_CASES is a regex on "<case> <framework>" and cannot tell two waves' lines for one cell apart. FastH3's cuDNN-VSA provider needs `nvidia-cudnn-frontend==1.31.0` (vLLM-Omni's `[cudnn-bsa]` extra): fresh installs take `VLLM_OMNI_CUDNN_FRONTEND_SPEC`, an existing venv `DBF_VENV_ROOT=<root> scripts/upgrade_framework_stack.sh vllm-omni nvidia-cudnn-frontend==1.31.0`.
  - **LTX-2.5 replaced the LTX-2 and LTX-2.3 rows (2026-10-24, waves 8-9).** The case is the official distilled two-stage at 1920x1088 (8 + 3 forwards, unguided), and four things decided whether a row did the same work. (1) **The decoder.** vLLM-Omni, LightX2V and ltx-pipelines decode LTX-2.5 with the diffusion VAE by default; sglang and diffusers with the conv VAE. vLLM-Omni switches with `--stage-overrides {"0":{"extras":{"ltx2_use_conv_vae":true}}}` (no spaces: serve_args split on whitespace); LightX2V's `ltx2_5` runner has no conv path at all (`LTX25VideoVAE requires a CausalDiffusionVAE checkpoint`), so it is `unsupported` for this case. (2) **The distilled pipelines refuse the harness's 3-step warmup** (`LTX2DistilledTwoStagePipeline uses 8 fixed Stage 1 denoise steps; got 3`, a 500 per warmup, so vLLM-Omni went into the measured window with one real warmup only): the case pins `benchmark.warmup.num_inference_steps: 8`, as the FastH3 case does. They also reject a negative prompt, so the case sends none. (3) **The MP4 encode.** vLLM-Omni's video endpoints encode x264 `ultrafast` at CRF 18; sglang defaults to `fast` at CRF 25, about 0.28 s more encode on this clip. The case asks sglang for the same encode (`x264_preset`, `output_compression: 63` -> CRF 18). Check any video row by the options string x264 embeds in the stream: `strings out.mp4 | grep -m1 "x264 - core"`. Every video cell follows this now (the encode bullet in the Fairness Checklist). (4) **A pinned `--ulysses-degree 2` overrides sglang's own kv-gather choice**: 6.85 s pinned against 6.54 s for the runtime's choice on main, so sglang's LTX-2.5 candidates leave the degree unset. The cell itself: sglang main ties vLLM-Omni (6.08 against 6.00 s); the lead came from sglang's decode, where every rank decoded every VAE tile once a rank's share of the frame outgrew one tile (1920x1088 on 2 GPUs). With that split across the ranks plus BCG validated for LTX-2.5 (branches mick/ltx-vae-tile-parallel-decode, mick/ltx25-bcg-validated, mick/vae-blend-one-pass), 5.24 s, 12.7% ahead. A multi-GPU video decode that takes as long as one GPU's is that signature.
- **Round 2026-11-16 (RunPod 4xB300; dbf a540f14, sglang pin per `setup_round_20261116.sh`). What the pre-flight caught, before the first GPU minute:**
  - **Hardware was a fleet fact, not a preference.** `rx xpus` that day: H200 392 GPUs, 1 free (the rest foreign); RunPod B300 12 free, one whole node. The skill's H200 default cannot run a 4-GPU round, so the round went to RunPod B300 again (user: "h200 不行，blackwell 也可以"). Check `rx xpus` before promising a hardware class.
  - **`rx devbox extend` exists now.** `acquire --help` says the TTL maxes at 48h per acquire and `extend` pushes it, never past 72h from now; "There is no `rx devbox extend`" in *The box outliving the queue* is out of date. Still acquire with a TTL that covers the work.
  - **The newest TRT-LLM rc was resolved wrong.** `biweekly_fair_bench.sh` sorted on the text after `c`, so `1.3.0rc29` outranked `1.4.0rc3` and a round would have benchmarked a stale TRT-LLM as "latest". Sort the whole version (`sort -u -V`).
  - **A failed run could still be published.** 2026-11-01's H200 round (a rebuilt HF cache) had 0 comparable rows and replaced the last valid round as the headline; the zero count only printed a warning. `publish_bench_run.py` now returns 1 -- dry run included -- when no row has two measured frameworks or sglang failed on most rows (`scripts/tests/test_publish_refuses_failed_run.py`).
  - **`run_b300_ab_20261022.sh`'s `arms()` never passed its arguments.** A comment line sat between a `\` continuation and the command; that ends the assignment statement, so `ARMS_CASE/ARMS_FW/ARMS/ROUNDS` became plain shell variables and `run_competitor_arms.sh` started with an empty environment (61 arm lines, each dying on its first line). `scripts/tests/test_ab_scripts_pass_arm_env.sh` runs every `run_*_ab_*.sh` against a stub runner and fails on an empty field. Test a wrapper by what its callee receives, not by whether it exits.
  - **Read a recipe's diff before re-deriving a command from it.** `check_competitor_recipes.py` flagged five recipes; the real diffs showed three had added only opt-in or lossy sections (vLLM-Omni Qwen-Image-2.1, MiniMax-H3, Cosmos3's low-precision attention) and two had added options worth measuring (vLLM-Omni Cosmos3 `--pipeline-parallel-size 2`, TRT-LLM's H3 `tp_size: 2` yaml), which became arms in `scripts/run_b300_ab_20261116.sh`. Two traps in the records: `commits?path=` does not follow a rename (tensorrt-llm#20176 renamed `minimax-h3-bf16-8gpu.yaml` to `-2gpu.yaml`), and a recorded `commit` must be one that touched the path (the TRT-LLM Cosmos3 NVL72 yaml was recorded at the release-tag commit, which never did: `UNKNOWN`, rc 2).
  - **A candidate profile that changes the parallel layout must override the keys it inherits.** A profile's nested dicts (`visual_gen_args`, `lightx2v_config`, ...) are deep-merged onto the framework entry's, and a merge cannot delete a key. TRT-LLM's H3 `cand-tp2` arms set `parallel_config: {tp_size: 2}` and inherited the entry's `ulysses_size: 2, parallel_vae_size: 2`, so `n_workers` (= cfg x ulysses x ring x tp, `visual_gen/args.py`) came out 4 on 2 GPUs and every worker died with `Multiple Ranks are using the same GPU` -- which reads as "TRT-LLM cannot do H3 TP2" until the log's `DiffusionClient: Launching 4 workers` is set against the baseline's `Launching 2 workers`. Before a candidate run, print the resolved config the way the arm runner will select it (`DIFFUSION_BENCH_FRAMEWORK_PROFILE=<arm>`; the third argument of `_resolve_framework_config` only selects sglang profiles) and check the worker count against the arm's GPUs.
  - **LightX2V main HEAD that day was a 300-file refactor (#1673, merged the same day).** The HTTP routes the harness uses survived (`/v1/tasks/image/sync`, `/v1/tasks/video/`, `/v1/tasks/{id}/status`) and the launch flags are unchanged, but the request model is now BUILT PER DEPLOYED MODEL (`lightx2v.server.schema.build_task_request`) and forbids unknown fields, and the Cosmos3 loader now REQUIRES `model_variant` in the startup config (`Cosmos3 requires model_variant='omni', 't2i', 'i2v', or 'policy'`), so the three Cosmos3 profiles carry `model_variant: omni`. `scripts/validate_lightx2v_payloads.py` checks every LightX2V cell in seconds: `--dump` in the harness environment (startup config and payload through the harness's own helpers), `--check` in the LightX2V venv against `build_task_request`. Run it after every LightX2V install and before the first cell: on the round's box it rejected 5 of 9 cells (Z-Image and the three Cosmos3 cells are multi-task models, so every request must carry its `task` -- the startup `--task` no longer narrows the request model -- and MiniMax-H3 ref2av takes `image_path` as a LIST), all invisible until a request after a model load. The cases now declare `framework_request_extra.lightx2v.task`, and the H3 Ref2VA case `reference_image_as_list`. The same refactor made the server import `httpx` without declaring it (its own image gets it through vllm), so `install_comparison_frameworks.sh lightx2v` ended with no stamp after a 16-minute flash-attn build (`ModuleNotFoundError: No module named 'httpx'`); the installer adds it now. Its Cosmos3 T2I verdict (`failed`, HTTP 500 on the sync route at 19c19614) predates the rewritten sync route, so b300 was re-opened for a measurement.
  - **ClashX was off and direct GitHub worked, but the global git config pins `http.https://github.com.proxy` to 127.0.0.1:7891**, so every git command failed. Bypass for one command, not the config: `GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.https://github.com.proxy GIT_CONFIG_VALUE_0=`. `rx` itself needed no proxy that day.
- **Round 2026-11-16, what the measurements said (matrix 2026-11-17, one pass on one box, published as `b300x4-20261116`, `reports/round-20261116/manifest.json`).**
  - **Outcome.** 15 cases, 54 single-request and 10 throughput cells, sglang ahead in every one. Thinnest: Wan2.2 against TRT-LLM 94.09 s vs 89.55 s (1.051x), H3 Ref2VA against vLLM-Omni 103.24 vs 95.84 s (1.077x), H3 T2VA against vLLM-Omni 67.40 vs 62.34 s (1.081x). Against 2026-10-22 vLLM-Omni is faster in all 13 cells both rounds measured (1.4% to 23.2%; Z-Image 0.595 to 0.457 s) while sglang moved by at most 5.4%, so every lead narrowed. Not bisected. MiniMax-H3, Cosmos3-Nano and FLUX.3-klein-base were also new Hugging Face revisions between the rounds (inside one round every framework loads the same one), so absolute times for those three are not comparable across rounds.
  - **The A/B waves promoted nothing, and the numbers live in the candidates' notes so nobody re-measures them.** vLLM-Omni's Cosmos3 pipeline parallel (#4637) loses to its selected CFG 2 x Ulysses 2 on four GPUs: 44.41 s (PP2 x CFG2) and 36.86 s (PP2 x Ulysses2) against 26.29 s. TRT-LLM's H3 tensor parallel (#20176) ties Ulysses 2: 68.64 s, and 67.87 s with the VAE split, against 68.39 s. Those arms are competitors' own candidate commands, not sglang cells: "loses" there means the candidate lost to that framework's selected profile.
  - **The fair H3 throughput pair is its own invocation after the matrix.** `scripts/run_plan_ab.sh` with `scripts/plan_b300_h3_tput_20261116.txt` (sglang `dp2-throughput` against vLLM-Omni `replica2-throughput`, order D V | V D | D V, GPUs 0,1, a fresh server per arm): sglang 238.56 s for 4 requests at concurrency 2 (rounds 238.56 / 238.567 / 238.555), vLLM-Omni 244.52 s (244.501 / 244.53 / 244.52), 1.025x; 250.55 s on 2026-11-02, so its replicas got faster with vllm 0.33.0 / main 24e5472849. The matrix's own H3 throughput row is the auto-selected U2 against TP2 (0.0160 against 0.0148 req/s) and the merge replaces it with the median round of each framework (a throughput-only JSON replaces only `throughput_results`; `results` stay). Inside an arm the rounds differ by 0.01 s (sglang) and 0.03 s (vLLM-Omni), so three rounds settle a 2.5% lead. Both sides' MP4s measured x264 ultrafast/CRF 18 and are md5-identical across rounds.
  - **The matrix wrappers took no GPU lock, while the A/B and plan runners do.** `devbox_run_cases.sh` kills whatever is on its cards at every case start, and a lock-taking job started during an unlocked matrix finds no lock to wait for and kills the matrix's servers (it would read as "server exited before health check passed (exit -9)"). This round the halves, the A/B waves and the plan were kept apart by hand, in that order. `run_b300_full_20261116.sh` now takes the lock itself and runs the driver without `exec`, so the EXIT trap releases it; `run_b300_full_20261022.sh` and the older wrappers still do not (`run_b200_full_20260925.sh` does). Copy the 11-16 wrapper, not an older one, and check the log for `cross-framework run DONE` before launching anything else on the box.
  - **A result JSON's `install_specs` is the harness's default, not what the round installed.** Every row of this round says `vllm==0.18.0` / `tensorrt-llm==1.3.0rc18` there (2026-10-22's do too); the installed versions are under `framework_runtime.<fw>.packages`, which is what the published version table reads. Cite `packages`, never `install_specs`.
- **Round 2026-11-16 supplement (2026-11-18, a second 4xB300 box; results under `results/r1117-b300/`, untracked): what made vLLM-Omni and TRT-LLM faster, measured.**
  - **The cuDNN version, not torch, moved the vLLM-Omni CUDNN_ATTN video cells.** `scripts/bench_cudnn_sdpa.py` on one B300 (cuDNN SDPA forward at the per-rank shapes, bf16, two passes): torch 2.13 + cuDNN 9.20.0.48 13.46 ms (H3, 28 heads x 37742 rows) and 38.98 ms (Wan, 20 heads x 75600); torch 2.13 + cuDNN 9.24.0.43 12.71 / 37.32 ms; torch 2.14 + cuDNN 9.24.0.43 12.74 / 37.30 ms. The efficient-attention control did not move (115.63 vs 115.74 ms). torch 2.14 refuses cuDNN 9.20 at import (compiled against 9.24), so the 2x2 has three cells; the swap is `uv pip install --no-deps nvidia-cudnn-cu13==<v>` inside a scratch venv. SGLang's image was already on torch 2.14.1 / cuDNN 9.24.0.43 / NCCL 2.30.7 in both rounds, and on sm_103 it runs FA4 above 16K tokens, so there is nothing to adopt.
  - **vLLM-Omni's Z-Image -23% decomposes, same box, 3 rounds per commit** (`scripts/run_vllm_omni_bucket_20261118.sh`: a commit is switched by checking it out in the venv's editable `src/vllm-omni`; `fw-venvs-0da1` holds the 2026-10-22 stack): 0da1d831e 0.553 s; 7266b8bd2 (#4989, "fix flashinfer backend and torch.compile(fullgraph=True) incompatible") alone takes it 0.574 -> 0.493 s (-81 ms, from a 2-round bisect over 949907817, d12349a46, 637695435, 7266b8bd2, 670aa7ec6; it removes graph breaks around FlashInfer attention under regional compile, so it is compile-driven and out of scope for SGLang); #7597 (QK-norm + RoPE fusion) made it 18 ms slower; the move to vllm 0.33.0 / torch 2.14 made it 40 ms slower (670aa7ec6 0.478 -> 4b63581cf 0.518 s); #10120 alone cut the time outside the engine (client minus `[OmniTiming] total`) from 59 to 16 ms (eb8b991ff against its parent 702917be6: 0.503 -> 0.466 s). That outside time was 56-59 ms on every build before #10120, SGLang's is 10-20 ms (server log wall time against client), so the response path is not where SGLang loses time.
  - **SGLang's images API response path (pybase64 + `orjson_response` instead of FastAPI's response_model pass) is not worth a perf PR.** Host microbench on the B300 Xeon with the server image's real libraries (`scripts/bench_image_response_path.py`): 1024^2 base64 + serialization 8.15 -> 2.82 ms (-5.3 ms, 2048^2 -16.9 ms), same fields and bytes. End to end, same box and pin with and without the patch (`scripts/plan_b300_pr_img_20261118.txt`): Z-Image paired differences -8/+8/-9/+2 ms (arm noise +-10 ms), Qwen-Image-2.1 +1/-2 ms (arm noise +-2 ms). 5 ms is 1.7% of the shortest image cell; the A/B cannot see it. A performance PR needs measured end-to-end gain before it is ready, so the branch stayed local.
  - **`srv` in an ARM/summary line is the sum of asynchronous stage timers, not a wall time.** Qwen-Image-2.1: `srv` 1.957 s, server log "generated in 2.11 s", client 2.131 s: the tail outside the server is ~20 ms, not 174 ms.
  - **Competitor fairness arms (same box, interleaved; round 1 of every arm, round 2 of the ones with a signal):** TRT-LLM `parallel_config.async_ulysses` (tensorrt-llm #20333, in rc3, off in our H3 profiles; Wan2.2's profile already had it) is a real, reproduced gain: H3 T2VA 67.899 / 67.812 -> 66.729 / 66.691 s (-1.72% / -1.65%), H3 4-GPU 36.321 / 36.333 -> 35.744 / 35.789 s (-1.59% / -1.50%), H3 Ref2VA 103.540 -> 103.089 s (-0.44%, one round). SGLang's lead over TRT-LLM on H3 T2VA goes 1.104x -> 1.085x, on H3 4-GPU 1.153x -> 1.135x (same-box SGLang 61.462 s / 31.512 s); the published TRT-LLM H3 rows run the default and want `cand-async-u2` / `cand-async-u4` promoted and the cells rerun. Nothing else was a gap: vLLM-Omni `OMP_NUM_THREADS` 8 (and 1) moved H3 T2VA +0.02%, H3 4-GPU +0.02%, Wan -0.06%, Qwen 2-GPU -0.07%, Cosmos3 T2I -0.6% / -0.9% over two rounds, Z-Image -2.8% then +2.1% (noise); vLLM-Omni with FA4 (`vllm-omni[fa4]`, which vllm-omni's FLASH_ATTN needs on Blackwell; it installs in 19 s and changes no other package) was 2.5% slower on H3 T2VA and flat on Wan, so CUDNN_ATTN is right; FastH3 with `--no-diffusion-compile-dynamic` +0.13%. Box-to-box spread of the same cell is about 1-1.5% (SGLang H3 T2VA 62.34 s on the round's box, 61.46 s here).
  - **RunPod "no longer any instances available".** `rx xpus` shows the RunPod pool's Avail as an allowance, not a vendor reading; the first two `acquire --cloud runpod --gpu b300 --count 4` failed in seconds with that error, a retry loop (`scripts` has none; it was a throwaway loop varying `--disk` 3000/2048/8192/4096) got one at attempt 2 after ~5 min. On 2026-12-11 the cause was the container disk: `--count 4` with `--disk 1024` or `--disk 600` failed 25 times in an hour while `rx xpus` showed 6 B300 free, and `--disk 300` placed on the first try. Ask for the smallest disk the run needs, and size the weights first: the MiniMax-H3 revision 42ed227 is 464 GiB in full (FL2VA and Ref2VA are 134 GiB each), and `--model-variant fl2va` reads only `FL2VA/` plus the root files, about 135 GiB. The environment then took ~10 minutes (vllm-omni 204 s, TRT-LLM 332 s, fast network) because only the two frameworks the arms needed were installed (`FRAMEWORKS="vllm-omni trtllm-visual"`).
  - **A 30-minute Monitor is not a wait for a 5-hour chain.** Every Monitor expires silently after 30 minutes with no event if the filter matches nothing new, and this session lost ~1.4 h of box time that way (the chain finished at 05:17, the box was noticed idle at 06:41). Queue a chain behind the GPU lock, and also keep one background `Bash` loop with `timeout: 3600000` that exits on the chain's DONE line: its exit is the wake-up.
  - **Scripts added:** `scripts/run_plan_ab.sh` per-arm env (`DBF_SGLANG_PYTHONPATH` swaps the sglang tree per arm), `scripts/setup_attribution_20261118.sh` (fa4 / old stack / cudnn venvs), `scripts/chain_attribution_20261118.sh` and `scripts/chain2_20261118.sh`, `scripts/plan_b300_{pr_img,fair_r1,fair_r2}_20261118.txt`, `scripts/run_vllm_omni_bucket_20261118.sh` (`ONLY`, `ARMS_SPEC`), `scripts/bench_cudnn_sdpa.py`, `scripts/bench_image_response_path.py`.
- **Round 2026-12-19 (RunPod 4xB300, `b300r1219`; sglang `e0a9f8f7`, vLLM-Omni `0.35.0rc2.dev233+gb839226cd` + vLLM `0.35.0`, TRT-LLM `1.4.0rc7`, LightX2V `0.5.0`, FastVideo `0.2.1`): what moved.**
  - **vLLM-Omni recipe moves**: `#11109` renamed `--ulysses-a2a-permute` to `--ulysses-a2a-backend copy_engine`; `#12374` restored NCCL default on Qwen-Image-2.1 2-GPU where NCCL (`1.431 s` 4-round median) beat `copy_engine` (`1.648 / 1.720 s`) by **-15.0%** (promoted to `b300-usp2-static-nccl`; combining with `--cuda-graph-persistent-decode` tied within 3 ms); `#10266` `--cuda-graph-persistent-decode` cut Qwen-Image-2.1 1-GPU by **-6.7%** (`2.373 -> 2.219 s`, promoted to `b300-cudnn-static-persistent-decode`); `#11898` `minimax_h3_adaln_cache_mb=1024` trimmed H3 2-GPU by `-0.28%` (`63.827 -> 63.651 s`, 2 mirrored rounds).
  - **SGLang `--minimax-h3-adaln-online true`**: 2 mirrored rounds confirmed `-0.28%` faster (`62.249 -> 62.077 s`), **-23.9 GiB/GPU peak VRAM** (`110,598 -> 86,116 MiB/GPU`, making MiniMax-H3 fit resident on 96 GB RTX PRO 6000), and bit-identical MP4 MD5s (only `+6–8 s` cold startup).
  - **FLUX.3 `-2.2%` vs vLLM-Omni (`1.909 s` vs `1.867 s`)**: SGLang `default` (`dynamic_cudnn_sdpa`) already beats `--attention-backend fa` (`+14 ms`) and `cand-fa-bcg` (`+50 ms`, disables `StaticStreams`). Gap comes from vLLM-Omni casting FLUX.3 VAE to BF16 (~15 ms) vs SGLang's lossless FP32 VAE (~113 ms).
  - **Krea-2-Turbo publish gate**: SGLang currently logs `native_fallback_components` for `text_encoder` (HF native `Qwen3VLModel`), tripping `merge_and_publish_run.sh` until native Krea-2 text encoder lands or user explicitly waives it.
- **vLLM-Omni 0.29 removed `--stage-configs-path`** ("no longer supported; use `deploy_config` instead"), so a profile carrying it fails with `unrecognized arguments` before anything loads. For Cosmos3 T2I/video, upstream's own deploy file says those checkpoints must keep the **default single-stage diffusion fallback** -- do not write a deploy_config for them; `--num-gpus`, `--cfg-parallel-size`, `--ulysses-degree` and `--no-guardrails` are all first-class flags now. Watch for `enforce_eager` hiding inside an old stage-configs YAML: the harness strips `--enforce-eager` from neither a command line nor a YAML (compile-on mode only stops it adding one), so such a profile silently benchmarks the competitor compile-off, against the stated policy and to its own disadvantage. The build lint now reads the YAML a profile references.
- **Measuring a vLLM-Omni PR before it merges (FLUX.3, #9007, 2026-10-16).**
  - **Pick vLLM from the *current head's* `docker/Dockerfile.ci`** (`VLLM_VERSION` / `VLLM_BASE_TAG`), re-read on every push. The PR rebased from a v0.29.0 base (vllm-omni 0.29.0rc2) to v0.31.0 (0.31.0rc2) in one day. Reading the old head's file cost two installs:
    - 0.30.0 failed at worker init on an IR-op assertion (`rms_norm` priority `vllm_c` not registered);
    - 0.29.0 under the new head printed "mismatched major/minor versions";
    - 0.31.0 under the old head failed to import `RoutedExpertsLists`.
  - **The FLUX.3 loader reads only a local package directory.** `_read_flux3_package_config` checks `os.path.isdir`; a repo id falls through to the Diffusers path and fails with "Diffusers pipeline index not found". So set the cell's `model_path` to the snapshot dir.
  - **Add `--served-model-name <case model>`.** Requests carry the case's repo id, so without it every request is refused as "Model mismatch".
  - A PR head on an upstream branch installs through the full-clone fallback. The installer now fails, instead of installing main, when a ref is on no branch or tag.
- vLLM-Omni diffusion paths are usually single-GPU. Do not make SGLang multi-GPU only because another framework is slower; compare same-GPU-count data when possible and label intentional differences.
- LightX2V's task API is `extra="forbid"`, so a request carrying any field it has dropped fails whole with a 422 and no usable detail. Its main HEAD (2026-09) removed `infer_steps`, `height`, `width`, `target_shape`, `target_video_length`, `guidance_scale` and `fps` from the request: sizing is `size: [h, w]`, frames are `num_frames`, and **steps/guidance/fps now come only from the launch config** (`_write_lightx2v_config` already writes them). Endpoints split too — `POST /v1/tasks/` is deprecated and always routes to *video*; images go to `/v1/tasks/image/` or `/v1/tasks/image/sync`, video to `/v1/tasks/video/`. Prefer the **sync** image endpoint: submit+poll adds the poll interval to the measurement, and at the old 1s interval that more than doubled a sub-second image case. When the API moves again, validate the payloads offline against the installed `lightx2v.server.schema` models before spending GPU time — it is a 5-second check that catches the whole class.
- LightX2V often needs model-specific attention, parallelism, and offload settings. Check upstream cookbook/configs before marking a case unsupported. Prefer another full-precision attention type (FA2/FA3/FA4/SDPA) over SageAttention when a same-precision-class option works — SageAttention (`sage_attn2`/`sage_attn3`) is a legitimate LightX2V fast path but is int8 QK-quantized, a different numeric class from full-precision FA3/FA4; it is not an automatic "fair" swap and must be labeled as a distinct precision path if used (see the Fairness Checklist attention-backend rule).
- diffusers is useful as a correctness and baseline reference, but it is not always a serving-optimized framework. Label it clearly and still use its fastest fair path (compile included, lossy tricks excluded).
- trtllm-visual (TensorRT-LLM VisualGen): (1) diffusion runs **only** the `_torch` (PyTorch) backend — there is no TensorRT-engine build for diffusion, so `--backend tensorrt` is not the path; `--backend pytorch` is correct. (2) Eager warmup used to crash with a layer_norm dtype error (fp32 activations vs bf16 `self.weight`), which is why VisualGen has always been run compile-on. **Upstream fixed exactly that in 1.3.0rc24** (rc18–rc23 still need `scripts/patches/apply_trtllm_visual_patches.py`; rc24+ casts weight/bias to fp32 itself, and the patch reports itself as a no-op). So compile-off is no longer blocked *by that crash* on rc24+ — but nobody has run VisualGen eager end-to-end since, so treat compile-off as unverified rather than supported, and keep running it compile-on until someone measures it. (3) Attention backend is set via `--extra_visual_gen_options <yml>` (`attention_config.backend`: VANILLA/TRTLLM/FA4/CUTEDSL). Default VANILLA = torch SDPA, which **already dispatches to FlashAttention on Hopper (fast exact)**. Measured on FLUX.1 / H100: VANILLA 7.25s ≈ FA4 7.28s, both *faster* than the TRTLLM kernel 7.78s. FA4 is sm100/Blackwell-tuned. So do not assume the "TRTLLM/TensorRT" backend is fastest — measure per hardware: VANILLA (default) is the fastest exact on Hopper (no `--extra_visual_gen_options` needed). TRTLLM was slowest on Hopper here. **FA4 is not automatically the Blackwell pick either** (4xB300, 1.4.0rc1, 2026-10-22): VANILLA beat it on H3 (74.33 vs 76.63 s) and Wan2.2 (94.55 vs 97.42 s), and the two tied on LTX-2 (FA4 3.59 vs 3.61 s). `quant_attention_config`/`sparse_attention_config` are lossy — leave unset. (4) **1.4.0rc1 serves with `trtllm-serve serve <model> --visual_gen_args <yaml>`**; `--extra_visual_gen_options` no longer exists. The request schema rejects unknown fields with a 422, so model knobs go inside `extra_params` (case key `http_request.extra_params_keys`). Video comes back from `/v1/videos/sync` as the MP4 itself. H3 runs only pure Ulysses, needs `num_frames` = 17n+5, and counts 50 steps as 49 evaluations. (5) **Throughput replays single_e2e's request** (2026-10-22): bench_serving had no trtllm-visual backend, so every throughput request went out as sglang's multipart `/v1/videos` submit and got a 422 (H3 on 4xB300: 0/4) while single_e2e measured fine. run_throughput now prebuilds each request with `_generic_http_json_request` (endpoint, `http_request`-reshaped JSON, expected MP4 tracks) and bench_serving's generic backend posts it as is; a spec that is not one JSON POST answered by the output (multipart, polled) is refused as a throughput error. `scripts/tests/test_generic_http_throughput.py` pins the equivalence.
- SGLang Qwen-Image DiT bf16 was historically **not tensor-parallel-sharded** (`qwen_image.py` used `ReplicatedLinear` for all projections except under Nunchaku quant; RowParallel = 0), so `--tp-size >1` replicated the whole DiT and wasted the extra GPU (tp=1 ≈ tp=2). **PR #29774 (`Shard QwenImage DiT across TP ranks`) fixes this** — after it, qwen_image.py has ColumnParallel(12)/RowParallel(3). Measured effect on H100 (compile+resident, tp=2): no-CFG 6.35→5.66s, true-CFG 12.9→11.14s. BUT profiling the sharded run shows the bottleneck **shifts to communication**: RowParallel all-reduce becomes ~70% of kernel time (nccl AllReduce + sglang cross_device_reduce), because sharding every projection (incl. small ones and the small text-branch add_* on ~1024 tokens) adds ~3 all-reduces/block ×60 blocks. **Small layers are often better left ReplicatedLinear**: shard only the big Column→Row pairs (image QKV→attn-out, MLP-up→down) where GEMM-saved > all-reduce-cost; a Replicated middle layer would break the Column→Row chain (needs a gather), so keep small *standalone* projections (img_in/txt_in/proj_out, modulation) replicated rather than splitting a fused pair.
  - **For multi-branch (true-CFG), use CFG parallelism, NOT TP** — it sidesteps per-layer all-reduce entirely (each GPU runs one full CFG branch, DiT replicated, combine once/step). Measured true-CFG H100: `--enable-cfg-parallel` **6.49s** vs TP+#29774 11.14s vs vLLM 10.14s — CFG-parallel is **1.56× faster than vLLM** (the 2 branches run in parallel, so 2-pass CFG costs ~1 pass wall-clock). This matches the cookbook ("CFG parallelism is the most reliable multi-GPU Qwen/Wan speedup; TP is not the latency path").
  - no-CFG (single branch) can't use CFG-parallel, so selective sharding is the win: on top of #29774, keep the **text-branch MLP (txt_mlp) ReplicatedLinear** (its input is already full after the attention-out all-reduce; ~1024 tokens, so redundant compute < the all-reduce it saves ×60 blocks). Measured H100 no-CFG: full-shard #29774 5.65s → **txt_mlp-replicated 5.076s**, which now **beats vLLM 5.17s** (was losing). So the rule "shard big Column→Row pairs, replicate the small text branch" empirically closes AND flips the gap. flux/wan/ltx/cosmos DiTs were already Column/Row parallel.
  - **What actually survives e2e validation: only `txt_mlp` → `ReplicatedLinear`.** A big CLI sweep (per-step `denoise_steps_ms`) suggested a rich resolution crossover — also replicating `img_mlp` (small res) and the attention out-projs (`to_out`/`to_add_out` via all-gather+Replicated, "attn-out pair") — with apparent −18–23% wins. **Most of that did NOT hold on real-server e2e.** Verified on 2×H100 (1024², no-CFG, 50 steps, single_e2e): full-shard #29774 **5.58s** → +txt_mlp **~5.12s (−8%, robust, every batch agrees)** → +attn-out pair **~5.11s (+0.8%, mixed-sign interleaved paired diffs = within noise)**. So ship **txt_mlp-replicated only**; attn-out replication is a null e2e effect (not worth the code), and **`colgather` (ColumnParallel+all-gather for the out-proj) is measurably *worse* 5.25–5.33s** — the out-proj's contraction dim (heads) is sharded, so a Column formulation needs an input *and* output all-gather (≈ one all-reduce) plus an extra kernel, strictly dominated by RowParallel. All attn-out code is exact (MAE 0.65/255) but stays a research artifact behind `QWEN_REPL_ATTN`/`QWEN_ATTN_SCHEME` env flags. **Metric lesson (critical): the CLI `denoise_steps_ms` over-states comm-reduction wins** (server pipelines steps / captures graphs, hiding the all-reduce the CLI exposes), and cross-batch e2e noise (~4–5%) exceeds sub-5% effects — **resolve small latency claims only with e2e ABAB-interleaved paired repeats, never single runs, same-batch AABB, or CLI steps.** Full data + reference impl in `reports/h100x4-final-20260702/qwen_tp_selective_shard_analysis.md` + `qwen_image_selective_shard.py`.
  - **Validation matrix (e2e ABAB ×3, H100) — where txt_mlp replication applies and where it flips**: qwen 1024² tp=2 **−8%**; 512² tp=2 **−9%** (adding img_mlp → **−18%**, small-res-only, regresses ≥1024²); 1536² tp=2 +0.4% tiny cost; **tp=4 +1.1% consistent regression** (duplicated GEMM outgrows the 4-rank all-reduce → PR #29774 gates on `get_tp_world_size() <= 2`; qwen tp=4 e2e 6.04 is slower than tp=2 5.12 anyway — TP is not the latency path); **FLUX `ff_context` +0.8% = does NOT transfer** (19 dual-stream blocks vs qwen's 60 → 3× fewer all-reduces saved for the same duplicated-GEMM cost). Generalizing to another model / TP degree / resolution needs a per-layer cost comparison (blocks × all-reduce cost vs duplicated GEMM at the branch's token count) confirmed by e2e ABAB — never copy the qwen rule blindly. **Productized in sglang PR #30004**: `--dit-tp-plan {auto,full,aggressive,<plan.json>}` + `--dit-tp-plan-workload WxH` (per-layer planner, measured-rules registry, offline ABAB tuner `tools/tune_dit_tp_plan.py`) — prefer these flags over hand-patching qwen_image.py once merged.
- **sglang's short-video latency carries 1-3 s of mp4 (+audio) encode/save after the last stage, and that step is sensitive to host CPU.** LTX-2 on 2xB200 (2026-09-25): server compute ~4.3 s, client 5.4-5.7 s, decode -> `Output saved to …mp4` 0-1 s. In one window the SAME config read 8.77 s with identical per-stage times and a 4 s save; LTX-2.3 read 8.76 s there and 7.75 s once the box was quiet (idle >= 90% sampled). When a short sglang video cell jumps, compare the `[…Stage] finished in` lines and the decode -> saved gap first -- a compute theory built on the client number alone will be wrong -- and sample `top` alongside the rerun. The save cost itself is an sglang optimisation target: 20-40% of these clients' latency.
- **Auto-enabled CFG parallelism made a server refuse the very case it was launched for, and the guard doing the refusing was STALE.** `_enable_cfg_parallel_if_supported` decides from `_model_default_uses_cfg()`, i.e. the MODEL's default sampling params; `input_validation` then checked each REQUEST's actual `do_classifier_free_guidance`. A case that overrides guidance off (qwen_image_2512_t2i_1024 and qwen_image_edit_2511 both set `guidance_scale=1.0`) started fine and had **every request rejected**, citing `--enable-cfg-parallel` -- a flag nobody passed, because the runtime set it. I first recorded the rejection here as a correct guard, quoting its own comment about rank 1 returning `noise_pred=None` into a 30-minute gloo timeout. **That was wrong, and reading the comment instead of the code is how.** The guard landed 2026-04-23 for a warmup hang (#23198); the multi-branch refactor (#23736) landed 2026-05-07 and taught the dispatcher to serve one branch on a 2-rank group -- `dispatch_branches(1,2) == [[0], []]`, the rank owning nothing runs branch 0 anyway so the all-gather has shapes, and the reorder hands both ranks the owner's prediction. The warmup hang got its own fix too (the warmup builder forces CFG on under cfg-parallel). Removing the guard also exposed a TypeError it had been hiding: `cfg_parallel_utils` logs through `warning_once` with %-args on the ranks>branches branch only, and that helper took no args. **Carry two things: when a code comment explains why something must be refused, check whether the code still needs refusing -- a guard outlives its cause silently; and `--tp-size N` sets `_has_explicit_parallel_policy()`, which SUPPRESSES auto CFG-parallel entirely, so a TP pin is also a decision not to use CFG parallelism.**
- **ideogram4-fp8 is the counterexample that kills the tidy rule: a CFG model where CFG parallelism loses by 68%.** Profile (`--tp-size 2`) 3.423s against the runtime's own choice (`cfg_parallel_degree=2`) 5.764s, both stable, reproduced across rounds. **The whole gap is inside denoise, per step**: 0.1577 s/step vs 0.2700 s/step (1.71x) with denoise totals 3.161s vs 5.407s, while everything outside denoise differs by 0.10s. So it is not encode, decode, or the CFG combine. **Offload is not the confound either**, even though the profile pins `--dit-layerwise-offload false`: both arms resolve `dit_layerwise_offload: false` and `layerwise_offload_components: ["text_encoder", ...]`, and both log the same "Keeping default layerwise components resident" line -- the pin is redundant, so the only difference between the arms is `tp_size=2 / cfg off` versus `tp_size=1 / cfg_parallel_degree=2`. Also ruled out: single-branch degeneration (no guidance override, so both branches run) and the fp8 dequant path (identical lines in both). **Mechanism still unknown** -- the per-step number says where, not why, and a weight-bandwidth explanation does not survive arithmetic on B200. Read the stage lines out of the `.runlog`; the default arm produced no perf dump, so `server_latency_s` is missing there. The point to carry: whether CFG parallelism beats TP is NOT derivable from "is this a CFG model" -- qwen true-CFG goes the other way by 22% -- so a parallelism pin cannot be reasoned into place, only measured, and re-measured per hardware generation.
- **sglang's OWN default parallelism is not always the best one, and for FLUX.2 it does not run at all.** Measured by `scripts/run_profile_vs_default.sh`, which strips our tuning pins and lets the runtime choose. On 2 GPUs it picks **Ulysses/SP degree 2** for non-CFG-parallel image models where our profiles pin TP, and the verdict is model-dependent: flux1 profile 2.397 vs default 2.586 (**the pin is worth 7.9%**, and it lands on the +8% Ulysses penalty this SKILL already recorded for flux1/zimage); zimage default 0.535 against a profile ~0.474 (**~13%**); while cosmos3 T2I goes the other way, where our `--tp-size 2` SUPPRESSED the CFG parallelism the runtime would have chosen and cost 25%. **FLUX.2's default crashes**: `ValueError: Tensors must be contiguous` in `attention/layer.py::_gather_sharded_sequence` -> `sequence_model_parallel_all_gather` -> `group_coordinator.all_gather`. The slices `tensor[:, n:]` and `tensor[:, :-n]` are contiguous ONLY when the batch dim is 1 (PyTorch ignores strides for size-1 dims); FLUX.2 batches its two CFG branches (`enable_cfg_parallel=False` -> B=2), so both branches are non-contiguous and the collective refuses. Any SP/kv-gather path with a replicated prefix or suffix and batch > 1 hits it.
- **A shared model cache can be re-materialised UNDER a running job, and the failure blames sglang.** `/cluster-storage/models` is shared, and a Z-Image-Turbo snapshot was rebuilt at 09:12 while a run started at 09:11. The chain the log shows is three layers from the cause: `FileNotFoundError` on a transformer shard -> the native loader fails -> `Native Diffusers fallback for transformer component 'transformer' cannot honor requested distributed execution: tp_size=2` -> `sglang server exited before health check passed (exit 1)`. Read as "sglang has no native implementation for this model", which is wrong. Check `ls -la <snapshot>/` for a directory timestamp minutes old, `find <snapshot> -xtype l` for broken symlinks, and `*.incomplete` blobs. **`model_revisions` is what rules out the worse explanation**: same revision on disk, in `refs/main`, and in the published artifact means the model was NOT re-uploaded, so it is a cache event and not a comparability problem. Re-run the affected cell; the neighbouring ones are fine, and a cell that ran four minutes later on the rebuilt cache is valid (verify with the fallback markers rather than assuming it inherited the failure).
- **Never put a detached launch inside a retried remote command.** `scripts/rxrun.sh` retries TRANSPORT failures, and a retry re-runs the whole command — so `rxrun.sh box "... && setsid nohup bash job.sh &"` launches the job again on every retry. It produced THREE copies of one probe, all parked in the same `while pgrep` wait, which would have started simultaneously the moment the job they waited on exited and fought over the same GPUs and port. The launch is not idempotent, so keep it out of the retried command: upload the script in one call, launch it in a separate one, and confirm with `ps` that exactly one copy is parked. (Related to the orphaned-parent hazard: after any queue surgery, `ps -o pid,etime,cmd -e | grep bench.*\.sh` is the check, and `etime` is what reveals duplicates — three identical command lines look like one until you read their ages.) **Count with `ps -e -o cmd= | grep -cx "bash /path/to/job.sh"`, not `pgrep -fc`**: the launching `bash -c` wrapper's own command line contains the script path (it wrote the file), so `pgrep -fc` counted 3 where 1 was running -- and right after a real duplicate-launch incident, an inflated count reads exactly like the bug recurring.
- **An attention backend can silently swap out the implementation you are benchmarking.** sglang loads a component through a **native/Diffusers fallback** when it has no customized implementation for the requested configuration, and `transformer_loader.validate_native_fallback` REFUSES to do so only when `tp_size`/`sp_degree`/`ulysses_degree`/`ring_degree`/`kv_gather_degree` > 1 or FSDP is on. With **cfg-parallel alone, or one GPU, none of those is set** and the fallback proceeds behind one log line (`Component: <name> doesn't have a customized version yet, using native version` / `Error while loading customized <name>, falling back to native version`) — the row still says "sglang" while the number describes Diffusers. Caught on cosmos3 with `--attention-backend fa2`: it has no native transformer for that backend, and ONLY the `--tp-size 2` in the profile turned the swap into a startup error instead of a quiet measurement. Note the trap tightens exactly when you move a case to CFG parallelism. The harness now scans the server log for those markers, records `native_fallback_components` on the result and prints a warning; when auditing an older run, grep the runlogs for those exact strings (not for "diffusers" — the silent-path lines do not contain the word).
- **`server_latency_s` is one instrumented sample, not an A/B instrument.** It now comes from the single diagnostic request taken after the measured window, so it is fine for a stage breakdown and useless for comparing arms: the same cosmos3 CFG config reported 0.66s in one round and 0.498s in the next. Compare arms on the client-side samples.
- **Never ask ONE framework for a diagnostic inside the measured window.** The headline metric is client wall clock, so anything the harness adds to a request is charged to that framework alone. The harness did exactly this for years: `run_single_request` set `perf_dump_path` on every measured request iff the framework was sglang (no competitor's send path even accepts the argument), and warmups did not set it. Measured cost on 4xB200 zimage, 40 requests per arm interleaved against one server (`scripts/probe_perfdump_cost_20260913.sh`): **+233 ms on the first request that asks** (0.702s against a 0.474s p50, the only outlier in that arm and at position 0) and **+6.3 ms / +1.35% on every one after**. The one-time part is sglang's worker doing a replica-group `all_reduce` in `_record_replica_peak_memory` -- gated on `perf_dump_path or SGLANG_DIFFUSION_STAGE_LOGGING`, and on a communicator the request path does not otherwise touch, so the first call builds it. It runs *before* the response is returned but *after* sglang's own `total_duration_ms` is taken, which is why the client saw it and the server-side number did not. **This is what the "sglang is bimodal on short image cases" reading was**: zimage's 45% and qwen's 61% spreads were one instrumented first request plus the 10 KiB client read. With both fixed, sglang WINS both (zimage 0.474 vs 0.487, qwen 2.587 vs 2.721) where the medians previously read 3-7% slower. Collect such diagnostics in a separate unmeasured request, and budget it so an expensive case skips it rather than spend a whole video request on an annotation.
- **"The mode is locked per server instance" is NOT supported -- do not repeat it.** It was inferred from two harness measurements 45 minutes apart (0.474 then 0.678) plus the nightly run-to-run persistence, and tested directly by `probe_zimage_across_instances_20260913.sh`: **8 fresh servers, 8 requests each, every instance landed at the same median (0.4671-0.4714, a 0.9% span)** and none at ~0.678. What those 64 samples show instead is a fast baseline with **~9% sporadic slow requests** of varying size (0.502, 0.514, 0.514, 0.570, 0.595, 0.672). Note that probe also sent no `response_format`, so the difference may be the b64_json path rather than the instance -- the harness's clean 0.474/0.678 split has never been reproduced by a probe that skips the ~1.4MB encode. The nightly cross-RUN persistence is a separate observation and still stands; it is not evidence about requests inside one server.
- **A probe must match the request shape it is reasoning about, and must never assert a verdict its data does not support.** Both mistakes in one script, first run of `probe_zimage_bimodality_20260913.sh`: (1) it sent no `response_format`, so sglang returned a **406-byte path** while the harness asks for `b64_json` and receives ~1.4MB -- a completely different post-compute path, so the 0.110s gap it measured was not the gap the benchmark sees; (2) it printed "the bimodality is outside the region sglang times" unconditionally, even though that run landed entirely in the fast mode (52 samples, 0.467-0.489, no second mode at all) and its own numbers pointed the other way -- server differing 0.361/0.378 while the gap stayed flat at 0.110/0.111. Derive the verdict from the measured deltas, and make "the effect did not occur in this run" one of the outcomes it can print. **The same discipline covers the ENVIRONMENT, not just the command**: every probe this round ran at `CUDA_VISIBLE_DEVICES=0,1` while `devbox_run_cases.sh` passes its `GPU_IDS` through verbatim, so the real runs expose all four cards to a `--num-gpus 2 --tp-size 2` server. Copying the serve command is not enough -- copy the request shape and the visible devices, or the probe is measuring a different configuration than the benchmark and its conclusions do not transfer. `scripts/probe_visible_gpu_count_20260913.sh` is the check for that one. What that run DOES establish is narrow and worth keeping: inside a fast-mode instance the post-compute gap is constant at ~0.110s and the residual variation is server-side.
- **The nightly's discrete performance levels are the RUNNER, and the runner name is not in the artifact.** Several cases sit in two or more levels that persist for whole runs; I previously recorded that as an open mechanism and warned against reading a flip as a regression. The mechanism is now known: the job lands in one of several self-hosted pools, and `h100-novita-temp-*` is **20-25% slower** than `h100-novita10-*` / `h100-novita5-*`. Over twelve consecutive nightlies the correlation is **12/12 with no exceptions** -- ltx2.3 13.06-14.06 on the fast pools against 16.06-17.09 on temp; qwen 8.39-8.90 against 9.35-10.59. Split the total as steps x per-step to see it: the implied step count never moves (qwen 49.8 every single night, ltx2.3 ~30), so the machine does the same work more slowly -- `median_denoise_step_ms` carries the whole difference (qwen ~162 vs ~190 ms). Only the heavyweight models show it; ideogram4-fp8, flux1 and zimage hold to ~1% because fixed overhead dominates them. **Get the runner with `gh api repos/sgl-project/sglang/actions/runs/<run_id>/jobs --jq '.jobs[]|select(.name=="nightly-test-diffusion")|.runner_name'`** -- `run_id` is in every nightly record. Two hypotheses died on the way here and are worth not re-running: auto-residency (both a fast and a slow night logged the identical `Auto memory policy ... 78.7 GiB` for every pipeline) and GPU-pair topology (the pools differ, not the slice -- both `gpu-0123` and `gpu-4567` appear fast and slow). **The fix worth making is one field: record `runner_name` in the nightly result JSON**, and every future alert can be triaged without the Actions API.
- **The FLUX nightly regression, root-caused end to end: #34391 broke it, #34615 hid it.** FLUX.1 4.48 -> 5.58 (+24%) and FLUX.2 14.27 -> 16.6 for three nightlies in August. Not the runner pool (slow twice on the FAST pool, recovered on the slow one). Bisected on 2xB200 in two passes: **#34391 `[diffusion] feat: support dynamically cpu offload components` (2026-08-12)** is the first slow commit -- it rewrites the component offload/transfer stack (component_manager, gpu_worker, every component loader), and with `dit_cpu_offload=true` per-step goes 0.0441 -> 0.0494 s (+12.0%, reproducible to four decimals) plus ~0.38 s of one-off work inside DenoisingStage. Confirmed by interleaving culprit/parent twice, with and without the flag forced; the flag changes nothing. Only FLUX ran that path: it is the only nightly case passing `--dit-layerwise-offload false`, which set `_explicit_memory_policy` and made `maybe_adjust_auto_component_residency_after_offload` bail out before it could turn the implicit `dit_cpu_offload=True` off. **#34615 then removed `_explicit_memory_policy` from that guard, so the adjustment ran and switched CPU offload off -- the symptom vanished and the cause did not.** Anything that genuinely runs with DiT CPU offload (small cards, or an explicit request) still pays the 12%. I first reported #34615 as the root cause; that was wrong, and the thing that showed it was the nightly's own resolved args -- `dit_cpu_offload` was already true on 2026-08-08 while FLUX was still fast, so the flag being true could not be what made it slow. **One observation is still unreconciled and is not papered over:** the 08-12 06:38 nightly ran b20c375c (2026-08-11, before #34391) and was already slow on H100, while that same commit measures fast on B200 -- so either H100 carries an additional earlier regression or the recorded sha does not reflect the tree. Settling it needs H100 hardware.
  - The MECHANISM is open. A fixed post-compute cost (the work `gpu_worker` does after taking `duration_ms` — `_materialize_output_transport`, conditionally `empty_cache()`) does not fit: zimage and qwen-image both emit one 1024x1024 image, so a fixed output cost would add the same absolute time, and the deltas are 0.166s vs 1.526s — a 9x ratio, tracking their compute times rather than their output. That points back at compute, which would make the high mode a real slowdown. `scripts/probe_zimage_bimodality_20260913.sh` settles it by recording client AND server `total_duration_ms` per request and splitting at the midpoint: equal server p50 across the groups means post-compute, differing server p50 means compute.
- **Some of the jitter is the box, and it hits everyone.** After the above, the uninstrumented arm still produced 2 outliers in 40 at +21% and +34%; vLLM-Omni shows the same shape on this hardware (0.690 among 0.485s warmups, 0.852 among 0.66s measurements). Do not attribute an outlier to a framework until the competitor on the same box has been sampled enough to show whether it does it too -- 5 repeats cannot distinguish a 5%-rate event from a framework property, which is why the samples (`latency_samples_s`) are always recorded and why a ~40-sample probe is the tool for questions about spread.
- **Warm at the shape you MEASURE, and converge on that shape.** The harness's fixed warmups deliberately run a reduced-step request (`warmup.num_inference_steps: 3` against a case's 50) -- they exist to load weights and trigger compile cheaply. Converging on *those* is vacuous: two 3-step warmups agree within 1% immediately, so the adaptive loop never fires, and the first measured request still pays one-time cost the cheap shape never touches (cosmos3 4xB200: warmup 0.33s, then measured 1.054s, 0.844, 0.827, 0.831, 0.846 -- a 27.5% spread that is entirely the first sample). The adaptive phase therefore runs the REAL case and stops when two consecutive full-shape requests agree within 5%. Budget it *before* the first request (`spent + estimate <= budget`, estimate = last cheap warmup x step ratio): with `spent` starting at zero, an unguarded loop always bills one full request, which is 690s on wan22. Do this in the harness for every framework rather than handing one framework a warmup flag -- **neither sglang nor vLLM-Omni warms at the request's shape by default** (vLLM-Omni's `_dummy_run` is a hardcoded 512x512, 2-step request, unchanged since #6094 on 2026-08-18; sglang's is the model's default resolution), so `--warmup-resolutions` for sglang alone would be an advantage the competitor has no equivalent for.
- **Throughput mode measures 1/latency for every framework today — batching is default-off everywhere and vLLM-Omni's cannot even be forced on.** sglang default `batching_max_size=1`; vLLM-Omni diffusion default `max_num_seqs=1`. Measured (H100, qwen 1024² + zimage, conc=2/4 req, ABAB ×2): vllm-omni with explicit `--max-num-seqs 2` (flag confirmed received in server log) produces **identical qps AND an unchanged serial latency shape** (p50≈2×single, duration≈4×single) — no batch ever forms, because its request-granular scheduler admits the first arrival immediately (no batching window; `StepScheduler` mid-flight join is a placeholder) and the ms-later second request waits for the whole first request. Implications: (1) published throughput numbers are fair — vllm gains nothing from its batching flag; (2) a batch-window (sglang's `batching_delay_ms`) or step-level join is the piece that actually makes diffusion batching real under live arrivals — validate sglang's own dynamic batching forms batches before claiming throughput wins.
- **Parallelism STRATEGY (TP vs Ulysses/SP vs CFG) is a per-model choice, measured e2e.** qwen-image no-CFG 1024²: Ulysses (`--tp-size 1 --ulysses-degree 2 --enable-cfg-parallel false`) beats best-TP (incl. #29774 selective shard) by −4.7% (idle-node ABAB×3, 3/3; 4.89 vs 5.14; vLLM 1.04×) — big comm-heavy image → SP all-to-all < TP all-reduce. But flux1/zimage LOSE on Ulysses (+4.7%/+8%) — smaller/less-comm-bound → TP wins. multi-branch (true-CFG) → CFG-parallel. Lossless check that mattered: TP-vs-Ulysses is same-precision-class (converged MAE 0.74/255 eager, 2.27 with compile), and it's NOT a bug — MAE DECREASES with steps (3.41→0.74 over 1→30, TP-vs-TP floor=0.0) = convergent FP-reorder from the all-to-all. Method note: run parallelism A/B on an IDLE node — a second GPU job on other cards of the same node contaminates latency via shared host/PCIe (it silently wrecked the first qwen Ulysses run). This strategy axis belongs in the #30004 planner's measured registry (currently it only tunes layer layout WITHIN tp).
- **A throughput cell needs each framework's fair multi-replica mode, selected explicitly.** MiniMax-H3 on B300: sglang `dp2-throughput` (one replica per GPU) against vLLM-Omni `replica2-throughput` (native replica data parallelism), chosen through `SGLANG_BENCH_SGLANG_PROFILE` / `DIFFUSION_BENCH_VLLM_OMNI_PROFILE` in a separate `--case-ids minimax_h3_t2va_5s --modes throughput` invocation. Neither profile has a `hardware` key, so auto-selection never picks them, and auto-selection compares sglang U2 with vLLM-Omni TP2: the 2026-10-22 round published 1.09× where the fair pair is 1.05× (2026-11-02 supplement, 2×B300: DP2 238.6 s, replica2 251.1 s, U2 250.2 s, TP2 276.1 s — vLLM-Omni's replicas tie sglang U2). Both profiles are validated on B300 only; `scripts/biweekly_fair_bench.sh` runs H200, so do not select them there before an A/B. The drift gate checks an explicitly selected row against the profile it named. When a competitor's margin moves by more than a few percent between rounds with no sglang change, bisect the competitor: vllm-omni#9272 slowed Qwen-Image-2.1 by ~6% (2.34→2.49 s) and turned a 10–12% lead into 18–22%.
- **Command-error guards are in the system — use them, don't re-derive**: ① `configs/benchmark/SELECTED.md` (auto-generated by the build) shows the profile the harness will ACTUALLY select per case on the policy hardware — edit THAT profile, never guess; ambiguous multi-matches are flagged there and warned at build AND harness runtime. ② `build_report_artifacts` cross-checks every published sglang row against the current config selection (profile name + serve_args token subset) and prints COMMAND DRIFT warnings; `DIFFUSION_BENCH_STRICT_COMMANDS=1` turns them fatal — a config edited without re-running its cell can no longer publish silently. ③ Selection semantics live in `src/diffusion_bench/config_guard.py`, MIRRORING `run_comparison._select_command_profile` (candidate substring of profile NAME or `hardware` values; first non-default match wins) — change both in the same commit. ④ Run devbox cases with `scripts/devbox_run_cases.sh` (set -u, readonly port, narrow per-device GPU kill, greppable RESULT lines) instead of hand-rolled bash. ⑤ `policy_exception` must cite dated evidence (lint-enforced).
- **The build now machine-enforces "best lossless" per case** (`build_benchmark_config.py` lint): the sglang profile actually SELECTED on the published hardware must have compile on and offloads off, or carry a `policy_exception` with measured evidence. Origin: the 07-02 published run silently left 5 cases on conservative auto/offload defaults. Measured-fastest H100 rules it encoded (A/B 2026-07-03): wan21/wan22/cosmos want `--performance-mode speed --enable-torch-compile` (-5.7%/-11.4%/-2.7%); **Z-Image wants speed WITHOUT compile** (0.70s eager vs 0.99s compiled vs 0.79s auto — compile loses on 9-step turbo models); **LTX-2.3 speed+compile OOMs on 2x80GB** (snapshot mode stays). sglang PR #30016 makes performance_mode=speed auto-enable compile, so eager exceptions must say `--enable-torch-compile false` explicitly.
- **qwen-image no-CFG also wants compile OFF — twice measured, and the compile regression compounds over time.** 07-20 same-machine sweep (2xH100, ms/step): true eager 88.3 (4.54s e2e) vs compile 96.5-114.5 (4.97-5.83s); inductor's triton GEMMs lose to cublas nvjet on this shape mix, and sglang #31849 (a dynamo-crash workaround) additionally drops the fused qk-norm-rope kernel when compiling. The 07-28 run published 5.74s under compile before this was caught; the eager profile measures 4.564s (vs vLLM 0.24's 4.48 — near-parity; the campaign PRs #31852 FCG + #31854 IPC A2A measured 3.95s on top of eager). Lesson: "compile ON everywhere" is a *default*, not a law — models where compile is a measured net loss (Z-Image, qwen no-CFG) need an explicit eager `policy_exception` with dated numbers, and a case that regresses vs its own history should have its compile assumption re-measured before blaming anything else.
- **Wan2.2-A14B (dual 14B experts) is a capacity-boundary family on 4x80GB — per-variant profiles differ.** With sglang's dual-tower-resident profile (fastest when it fits): T2V single_e2e works and wins (209.9s vs lightx2v 214.4 / vllm-omni 247.6, measured 2026-07-29 post-#32743), but T2V **throughput at concurrency 2 hits a deterministic VAE-decode OOM** (one request's 720p x 81f decode overlaps the other's denoise on top of 53GB resident weights; ~73GB used, 346MiB short — not flaky, do not just retry), and **I2V OOMs during 720p compile even at concurrency 1** (CLIP image encoder resident + image-cond latents double the DiT input channels). So: T2V keeps the resident profile with the throughput cell marked as a known capacity limitation; I2V uses a `--dit-layerwise-offload true` profile (lossless capacity lever, higher latency by design, policy_exception documents it). Upstream capacity levers worth revisiting: main's new `--dit-layerwise-resident-layers` partial residency, and deferring/chunking VAE decode under memory pressure.
- **A handwritten fused kernel gated on `torch.compiler.is_compiling()` is a silent tax on every compile-on case — and the reason is structural, not a corner case.** sglang #31849 blanket-disabled the fused qk-norm+rope kernel under compile to stop `AsPythonConstantNotImplementedError: SymNodeVariable() is not a constant`. The kernel is already a proper custom op (`@register_custom_op(mutates_args=["q","k"])`), so the mutation was never the problem; the blocker is only its capability gate, `@torch.compiler.assume_constant_result can_use_fused_inplace_qknorm_rope(head_dim, rope_dim, ...)`, which cannot fold a SymInt. Measured with a standalone probe (`scripts/probe_dynamo_symint_gate.py`): a dim read off a tensor (`cos_sin_cache.size(-1)`) raises **under both `dynamic=True` and the default `dynamic=None`**, while the same dim read from a **module attribute** passes in both and the gate is folded to a single call. Two consequences worth remembering: (1) inside traced code you **cannot** detect the symbolic case — `type(d) is int` and `isinstance(d, int)` both return True for a SymInt — and `try/except` cannot degrade gracefully either, because the error is raised by the compile layer, not inside traced code; so "only consult the gate when the dims are static" is not implementable. The dims must come from Python-level module state. (2) Check which published cases actually run compile before valuing such a fix: `SELECTED.md` shows flux1, flux2 and all three cosmos3 cells compile-ON (they pay this tax today, on 5 published cells), while qwen no-CFG and Z-Image are eager exceptions and are unaffected — so this is *not* the fix for the qwen-vs-vLLM cell, whose real lever is #31852 + #31854 (measured 3.95s).
- **VAE `parallel_decode` policy is already correct; don't "fix" it from image-side numbers.** `VAEConfig.auto_parallel_decode_prefers_spatial_shard()` is `False` in the base class and overridden `True` by exactly three configs — `wanvae`, `hunyuanvae`, `ltx_video`, all video — so under `auto` an image VAE never takes the spatial path and toggling `--vae-config.use-parallel-decode` on flux/qwen/zimage changes nothing (a 3-sample "32% pessimisation" there was two overlapping noise ranges). Measured where it matters (2×B200, WanVAE, median of 5, `scripts/bench_vae_spatial.py`): 480p×81f split 706.7 ms / 2.8 GiB vs replicated 1022.4 ms / 4.8 GiB (**1.45x**, 1.73x less peak memory); 720p×81f 1380.1 vs 2322.4 ms, 6.1 vs 10.7 GiB (**1.68x**, 1.77x less). Both axes win and the margin grows with resolution, so default-on for video plus the `min_latent_elements_per_rank=4096` small-latent gate is the right policy. Corollary: a batch-DP decode has no measured winning case — batch 1 is already covered by the split, batch ≥ 2 would *raise* peak memory exactly where the split lowers it, and image decode is ~1.5% of a request.
- For Wan, LTX, Flux, Qwen-Image, and Z-Image, verify official model-family semantics first: scheduler, frame count, guidance fields, VAE dtype/offload, and whether the upstream implementation is one-stage or two-stage.
- **LightX2V main HEAD's `flash_attn.cute` submodule can be unusable regardless of install order, because no single `nvidia-cutlass-dsl` release satisfies it.** `flash-attn==2.8.3`'s `cute/utils.py` references `cutlass.cute.core.ThrMma` at import time; `flashinfer-python==0.6.11`'s unpinned `nvidia-cutlass-dsl>=4.5.0` constraint resolves to the newest release, and `ThrMma` was removed in 4.6.0 (confirmed present-but-broken at 4.6.0/4.6.1). Pinning back to the last pre-removal 4.5.x (4.5.3) doesn't fix it either — that release is itself missing `cutlass.utils.ampere_helpers`, which the same cute code also needs, and `nvidia-cutlass-dsl-libs-core` (a hard dependency for that module) was never published for 4.5.x at all (PyPI only lists 4.6.0/4.6.1 for it). LightX2V's own attn modules (`flash_attn.py`, `dynamic_sparse_attn.py`, `sparse_operator.py`) already wrap the cute import in `except ImportError`, so the fix is to delete the unusable `flash_attn/cute/` directory post-install (`scripts/install_comparison_frameworks.sh`, lightx2v branch) rather than chase a cutlass-dsl version — the missing directory then raises a plain `ModuleNotFoundError` (an `ImportError` subclass) that the existing fallback already handles correctly. This is a moving-target problem under the latest-vs-latest policy: re-check it whenever `flash-attn`/`nvidia-cutlass-dsl` versions drift.
- **A `rope_type` value in a case's `lightx2v_config` is describing a specific `ROPE_REGISTER` backend key, not a semantic/architecture label — don't hand-write one without checking the current registry.** Six Wan case profiles carried `"rope_type": "torch"` (set months earlier, likely valid against an older LightX2V), but current main's registry only has `chunked_rope`/`flashinfer_rope`/`torch_complex_rope`/`torch_real_rope` — `"torch"` alone raises `KeyError: 'torch'`. Upstream's own example configs (`configs/wan/*.json` in the LightX2V repo) don't set `rope_type` at all, so the fix was to delete the stale key and let it default to `flashinfer_rope` (also the fastest option, so this is a pure win, not just a fix). Separately, `_merge_ltx2_single_file_metadata` (`run_comparison.py`) was blindly forwarding a checkpoint's own `rope_type` metadata field (describing rope *layout*, e.g. `"split"`) straight into `lightx2v_config["rope_type"]` as if it were the backend-selection key — two different axes that happen to share a field name in the checkpoint's metadata vs. LightX2V's config schema. Don't assume a same-named field means the same thing across a model's own metadata and a serving framework's config.
- **MiniMax-H3 on LightX2V (2026-10-08, profiles VALIDATION PENDING).** Native since LightX2V #1326 (2026-08-06); the "no H3 pipeline" classification was stale. Non-obvious: (1) **`infer_steps` counts DiT evaluations** (`linspace(1, 0, N + 1)`), so the profiles set 49 for the official 50-point grid. vLLM-Omni (#7219, 2026-09-24) and sglang (#38671, 2026-10-10) count evaluations too and are sent 49 through `framework_request_extra` (sglang only since 2026-10-23); `scripts/tests/test_lightx2v_h3.py` and `test_h3_step_semantics.py` tie them. (2) **No startup task**: serve_args `--model-variant fl2av|ref2av` picks `transformer/` or `transformer_ref/` (the repo's Diffusers layout; `model_allow_patterns` skips the other 330 GiB) and each request names `task`; the base variant also accepts ref2av, on the wrong transformer. (3) **Every upstream preset is lossy or offloaded as shipped** (SageAttention2, CPU offload, an AdaLN cache keyed to one schedule that only cpu_offload requires); keep their parallelism, swap in FA3/FA2, residency and compile with the compile preset's `torch_real_rope`, but `warmup: false` -- its startup warmup at two other shapes would leave ours on a shape-dynamic graph. (4) **The MP4 is opt-in** (no `save_result_path`, no encode), so the harness checks the file's video and audio tracks off the clock. (5) bench_serving's LightX2V client still sent the fields dropped in 2026-09 to the deprecated `/v1/tasks/`; every LightX2V throughput cell would have 422'd. FastH3 V2 stays `unsupported` (no VSA backend). The installer's default pin predates H3: set `LIGHTX2V_INSTALL_SPEC` to main.

## Running Benchmarks

Use repo scripts when available instead of ad hoc one-liners:

- single request: `scripts/run_h200_single_e2e_*.sh`
- throughput: `scripts/run_h200_throughput_*.sh`
- targeted reruns: set `CASES` / `FRAMEWORKS` env vars when the script supports them, or add a dedicated script for repeatable reruns

Before running:

- Use isolated pyvenvs for conflicting frameworks, and record the install spec plus observed version/commit.
- Keep H100 and H200 data separate unless a report explicitly compares hardware.
- Confirm generated commands before expensive runs, especially `num_frames`, resolution, steps, dtype, attention backend, GPU count, and selected command profile.
- Warm up long enough to remove first-request artifacts, but do not hide compile, cache, or model-download effects inside reported latency.

For throughput, use enough warmup to avoid first-request artifacts, then record at least:

- `num_requests`
- max concurrency
- p50 latency
- p99 latency
- QPS
- failure count

Also record p95 latency when available. For very fast image cases, run multiple requests at realistic concurrency; for long video cases, a small number of measured requests (with extra warmup) is enough — but single-request latency is still the steady-state median of those repeats, never one isolated shot (see the Fairness Checklist).
For high-pressure cross-framework throughput reports, prefer cases supported by every framework in scope. It is fine to include one or two video cases, but use a smaller request/concurrency budget than fast image cases and keep the image/video budgets explicit in the reproduce script.

Use `py-spy` only for diagnosis, not as part of the benchmark timing path.

### Two ways a `git bisect run` lies

Both cost a full pass here. **A shallow clone has no range to bisect**: the sglang
devbox clone is shallow, so after fetching two commits by SHA at `--depth=1` git
saw `rev-list --count A..B == 1` and "converged" on the endpoint I had handed it
in 54 seconds. Check `rev-list --count` against the same count computed on a full
local clone before believing any bisect. **And `git bisect run` reads exit 0 as
term-OLD, non-zero as term-NEW** -- with `--term-old=slow --term-new=fast` that
means 0 = slow. Returning 0 for "fast" records every fast commit as slow, walks
the search away from the answer, and again lands on an endpoint. The tell both
times was the same: the answer was a commit that could not plausibly cause the
effect (an LLM scheduler fix for a diffusion regression). **Treat an endpoint as
the answer as evidence of a broken bisect, and confirm any candidate by
interleaving it against its parent rather than trusting one pass.**

### A box can be broken for 4-GPU work only

The published 4xB200 run has three 4-GPU cells 3-4x SLOWER than the same cases on
H100 and H200, while every 2-GPU cell in the same run is 1.7-2.6x FASTER. Every
framework in those cells moved together (sglang 0.25-0.32x, vLLM-Omni 0.28-0.30x,
LightX2V 0.22x), which already rules out a framework regression -- yet the cell
was first annotated as a "suspected sglang regression" because the elimination
"not the box, the image cases are fast" was run without noticing that **every
image case is 2-GPU**. A per-case sweep cannot see a per-GPU-count fault.

Settled 2026-09-18 on a fresh 4xB200 of the same node family, cosmos3 t2v 189f,
identical workload and flags: 2 GPU 58.05s, 4 GPU 32.34s -- 1.80x scaling, and
1.64x faster than H200. bench-0912 reported 214.90s for that cell, 6.6x the
healthy figure. The hardware is fine; that box was.

Three hypotheses died in that one experiment and are not worth re-running:
`--attention-backend fa` is NOT pathological on Blackwell (the fast arm pins it),
the NUMA split that puts GPU3 on the other socket costs nothing measurable
(58.05 same-socket vs 58.24 across it), and interconnect topology was already
clean (NV18 all-pairs). **When a subset of cells is slow, group them by GPU count
before by model** -- and record enough per-cell context that "was anything else on
the cards" is answerable later, because nothing in the artifact is.

### A case that needs more GPUs than you exposed

`run_profile_vs_default.sh` takes `PVD_GPUS`, default `0,1`. That is right for the
ten image cases and for minimax_h3, and wrong for three of the five video cases:
cosmos3 189f pins `--cfg-parallel-size 2 --ulysses-degree 2` and wan22 pins
`--enable-cfg-parallel --ulysses-degree 2` -- both 2x2 = 4 -- and the published
run records all three at 4 GPU. `num_gpus` in the profile is only half the story;
wan22 leaves it null and still needs four.

With two visible it fails one of TWO ways, and the cheap one is not the common
one. Sometimes the server dies at startup with `AssertionError: Invalid device
id`, reported as `sglang server exited before health check passed (exit 1)` --
about three minutes. Sometimes it neither starts nor dies, and the harness waits
out its whole budget: `Server at http://127.0.0.1:PORT/health did not start
within 2400s` -- **forty minutes per arm**. wan22 did the second on its profile
arm and the first on its default arm, in the same run, for the same reason.

**Read the exit code before blaming the machine**: exit 1 is the server failing
on its own, exit -9 is something else clearing the cards. Treating the first as
contamination sends you hunting a lock bug that is not there.

Run those cases with `PVD_GPUS=0,1,2,3` -- the runner honours it, so no edit is
needed. Check a new case's parallel degrees against the GPUs you are exposing
BEFORE a two-hour queue, or a mid-run peek at the result JSONs will be what tells
you, as it was here.

### The box outliving the queue

Check the devbox's remaining TTL before queuing hours of work, with
`source scripts/rx_ttl_guard.sh; rx_require_ttl <box> <minutes> "<what>"`.

A 4xB200 was acquired with a 24h TTL and auto-released a day later with five jobs
queued behind the lock -- `release_requested · auto:ttl_expired` -- and every one
of them died with it. `rx devbox list` had been printing an EXPIRES column the
whole time.

When this was written there was no `rx devbox extend`; by 2026-11-16 `acquire --help`
documents one (the TTL maxes at 48h per acquire, and `extend` never goes past 72h from
now). `rx devbox keepalive` is still about the CPU-busy bar on unattended EC2 agent
boxes, not about TTL. So acquire with a `--ttl` that covers the work, extend before
it runs short rather than after, and check before committing to a queue -- after the
fact, `rx devbox why <box>` gives the release reason and the last commands that ran.

Related: `scripts/rxrun.sh` now fails fast on the resulting 409. That error begins
`rx: `, so the transport-error predicate matched it and retried a released box
five times before reporting "giving up after 5 transport failures", which reads
like flaky networking rather than a box that no longer exists.

### Two jobs on one box

A devbox has one set of cards, and several of these scripts open with
`nvidia-smi --query-compute-apps=pid ... | xargs kill -9`. A second job that walks
past the first does not merely add noise -- it kills the first job's server, which
surfaces as `sglang server exited before health check passed (exit -9)`: a failure
that reads as sglang's and is not. Both runs then have to be discarded.

- Take the lock: `source scripts/gpu_job_lock.sh; gpu_lock_acquire`. It is a
  `mkdir` mutex (atomic), releases only when the pid file still names you, and
  reclaims a lock whose owner is gone.
- Release must be ownership-checked. An unconditional `rm -rf` in the EXIT trap
  deleted whatever lock existed when a job was killed -- including the one its
  successor already held -- and the next starter walked straight in.
- **The checkout is shared state too.** `/scratch/dbf2` is what every job runs FROM, so `git checkout` in it while another job is mid-run is the running-script hazard at repo scale: bash reads a script incrementally by byte offset, so a file that changes size under a live job feeds it misaligned text. Refresh the tree from INSIDE the lock -- in the job's own wrapper, after `gpu_lock_acquire` -- never from a separate shell "just to pick up a fix". I did it from outside while a two-hour video run was going, and only checked afterwards that the running script had not changed between the two commits. It had not; that was luck, not method.
- **The lock outlives the box.** It sits under `DBF_STATE_DIR`, which is `/personal` here -- per-developer cluster storage that survives across devboxes on the cluster. A released box leaves its lock behind naming a pid from a machine that no longer exists, and `kill -0` on the next box answers about whatever unrelated process now holds that number, so the stale check says the lock is live and every job waits forever. A freshly acquired box really did come up with `job=tune_qwen.sh pid=438991` still sitting there. The lock now records its hostname and treats another machine's lock as stale. Same trap for the launch-guard directories and for anything else keyed on a pid across boxes.
- **A signalled job must exit, not just release.** A trapped signal does not end a bash script: the handler runs and execution resumes on the next line. With a bare release on INT/TERM, `kill` made a job hand over its lock AND KEEP RUNNING. One did: TERM'd, it released, the queued job behind it took the lock and started measuring, and the "killed" job walked into its next arm, ran `nvidia-smi | xargs kill -9`, and destroyed the new holder's server. The victim cell reported `sglang server exited before health check passed` -- an sglang failure that is not one. Test this with `kill -TERM`, not `kill -9`: bash cannot trap -9, so a -9-only test exercises the one signal that never reaches the handler, which is why ours passed while the hole was open. Note too that bash defers a trap until the running foreground command returns, so a job asleep in a long `sleep` absorbs the signal until it wakes.
- **Never synchronise on a process name.** It failed three ways in one round:
  `rxrun.sh` retries re-launched a detached job; `pgrep -fc <path>` also matched
  the launching `bash -c`; and a waiter ending in `exec` had its argv replaced, so
  the predicate went to zero and the next job started concurrently.
- The same trap outlives the fix in the *monitoring* layer. Count what `ps` shows
  AFTER an `exec` -- or better, read the job's log, where `gpu-lock: waiting for
  <job>` cannot be confused by a replaced argv. A process-count monitor reported a
  live job dead, and later reported two instances where exactly one was running.

### Acquiring and driving a box from a script

Four things that cost real minutes on 2026-09-22, all in the plumbing rather than the benchmark:

- **`rx devbox acquire` has two interactive prompts, and a script has to survive both.** With any devbox already active it asks `Acquire another devbox? [y/N]` — on EOF (no TTY) it prints `Cancelled.` and exits **0**, so `set -e` sails on believing it has a box. Without `--image` it then shows an image menu (`Choose [1-6/c], or Enter for default:`), and the piped `y` that answered the first prompt is an invalid choice here (`Invalid choice. Cancelled.`, exit 1). Working shape: `yes y | rx devbox acquire --gpu h200 --count 1 --ttl 5h --image lmsysorg/sglang:latest --name X`, then **grep the output for `Cancelled`** — the exit code alone is not a verdict. Filed as gpu_platform#140. **Since 2026-10-10 an invalid menu choice no longer cancels -- it takes the default `lmsysorg/sglang:latest` and acquires the box.** Piping a junk choice to "just look at the menu" acquired a 4xRTX 5090 and an 8xMI355X, the second with a CUDA image an AMD box cannot run; slurm clusters (mi355x-amd-slurm) do not support `reprovision`, so it had to be released and re-acquired. Always pass `--image`, and never probe a prompt with input. The menu's ROCm presets lag: its MI355X entry `lmsysorg/sglang:v0.5.14-rocm700-mi35x` was too old for sglang main on 2026-10-10; `lmsysorg/sglang:v0.5.21-rocm10-mi35x` worked.
- **GB300 rx pods (gb300-tml-k8s, aarch64, 2026-10-10).** (1) The pod's `memory.max` is 626 GiB while `free` shows the node's 942 GB. Two `MAX_JOBS=32` source builds (LightX2V's flash-attn, FastVideo's kernels) plus parallel model downloads got both pods **OOMKilled**, and kubelet restarts the container **in place with its writable layer wiped**: `/scratch` survives, but `/sgl-workspace/sglang` silently returns to the image's commit, the harness's editable install in `/opt/sglang` is gone, and every process dies. Build one framework at a time with `MAX_JOBS=12`, check `rx devbox events <box>` for `oomkilled` whenever processes vanish, and make the round's wrapper refuse to start off the sglang pin (`scripts/run_gb300_full_20261010.sh` does). (2) HF's xet CDN answered `429 Too Many Requests` to several parallel `snapshot_download`s (FLUX.2-dev, ideogram-4, MiniMax-H3). Retrying on xet kept failing; `HF_HUB_DISABLE_XET=1` with fewer workers works. (3) On aarch64, LightX2V's `decord` has no wheel; the installer now skips it there (it is only imported lazily, by video-input runners). FastVideo's aarch64 FA3 artifact links `libcudart.so.12`; FA3 is Hopper-only, so install with `FASTVIDEO_INSTALL_FA3=0` on Blackwell. vLLM 0.31.0, TRT-LLM 1.3.0rc29 and ComfyUI install unchanged.
- **GB300: sglang lost cells to placement, not kernels (2026-10-10).** (1) The pod is two Grace sockets (GPU0/1 on NUMA node 0, GPU2/3 on node 1). sglang-diffusion workers were never NUMA-bound (srt binds by default), so a worker drifts to the other socket while its memory stays behind. The same command then lands at ~4.0 s or ~6.5 s run to run (FLUX.1 TP2 eager), and host-bound cells lost to vLLM-Omni. vLLM-Omni moves only 3–8% when pinned. Fixed upstream by sglang#43565. Before blaming kernels on a multi-socket box, A/B `numactl --cpunodebind=N --membind=N` with a fresh server per arm. (2) BCG only exists where a denoising stage captures. `Cosmos3DenoisingStage` never does, so "BCG" Cosmos3 runs were eager: grep the server log for `[Diffusion BCG] captured N segment(s)` (sglang#43568 warns when nothing was captured). (3) sglang compile was slower than eager on Cosmos3, because `is_compiling()` gates dropped its fused custom ops and a bare JIT qk-norm graph-broke every layer. sglang#43577 fixes it (compile 1.43 → 0.88 s, eager 0.93 s, outputs bit-identical to main). FLUX regional compile needs sglang#43575. (4) Stage timers (`[XStage] finished in`) are not synchronized, so queued GPU work lands in whichever later stage blocks. Compare totals only, which every entrypoint synchronizes. (5) To measure main plus unmerged fixes, commit them on a local branch of an sglang worktree and set `DBF_SGLANG_PYTHONPATH=<tree>/python`; the result then records that sha. (6) Before dbf 4cac45e, vLLM-Omni's `--usp/--ring` were not recognised, so a "2-GPU" Qwen cell also got TP2 and ran on all four cards. Every framework now sees exactly its cell's GPUs.
- **sglang torch.compile on GB300, round two (2026-10-10 evening).** (1) **Z-Image `--enable-torch-compile` fails on every start after the first** (main since #35755 `multi_kernel_hints`, torch 2.13). On an inductor FX-graph cache hit, `SizeHintMultiKernelCall` reads its saved pick through sub-kernels whose triton `_hash_lock` is still None, and raises `BackendCompilerFailed: TypeError: 'NoneType' object does not support the context manager protocol`. With TP only the rank that hit the cache raises; its peer spins in the custom all-reduce and `cuModuleLoadData` blocks behind it. The run then looks like a hang (one GPU at 100%, the other idle), not a crash. Fixed by sglang#43601. Before calling a compile hang "contention", grep the runlog for `Synthetic server warmup failed` and `raised:`. (2) **A TP compile graph-broke at every row-parallel all-reduce** (Dynamo cannot trace the custom all-reduce's tvm_ffi communicator). sglang#43602 makes it an opaque op: FLUX.1 TP2 compile 3.65 → 2.59 s. (3) **`--offload-during-compile` (default on) leaves serving on per-block graphs for good.** The warmup traces the layerwise hooks, and their `torch.compiler.disable` graph-breaks inside the block loop. Dynamo caches a SKIP for the transformer frame (`ConvertFrameReturn` defaults to SKIP with `apply_to_code=True`), so removing the hooks at the first request changes nothing. Qwen-Image-2.1 TP2 compile: 2.18 s with it, 1.50 s with `--offload-during-compile false` (eager 1.71). Pass `false` in compile profiles wherever the warmup fits without it. (4) **A server-reported duration well under client latency means GPU work was still queued when the server's (unsynchronized) timer stopped.** Eager Z-Image TP2 reads 0.516 s client against 0.511 s server; compiled it read 0.98 s against 0.63 s. Treat that gap as "the GPU side got slower", not as client overhead.
- **gb300-coreweave pods cannot stop a process (2026-10-10).** Their AppArmor stack (`cri-containerd.apparmor.d//&unconfined`) denies every signal from an exec session: `kill`/`killpg` with TERM, INT, HUP or KILL return EPERM (only `kill -0` works), and PDEATHSIG does not fire either. Each arm's sglang server outlives its arm, the harness's `nvidia-smi | xargs kill -9` fails silently, and every leaked scheduler spins at 100% CPU, so the later arm of each ABAB pair always runs beside more spinning processes. Before measuring on a new cluster, check `sleep 60 & kill -TERM $!`. If it fails, run there only single-server checks (correctness, MISSED greps), and release the box when you are done, because releasing it is the only way to stop what leaked. h200-sci pods passed this check. **An A/B that needs no stop does work there (2026-10-12):** start both arms' servers side by side on the same GPUs, each with `--strict-ports` and its own `--scheduler-port`/`--master-port`, and alternate requests between them. Each arm then runs beside exactly one idle peer, and the two arms see the same neighbour. GPU-to-GPU variance drops out as well. Every `sgl_diffusion::scheduler` busy-spins one core even when idle (seen at ~100% CPU on all of them, leaked or not), so count live servers before trusting a host-bound number. The sglang Triton fast-launch A/B used this design (main vs branch, Z-Image 1 GPU and TP2, 12 pairs, md5-identical). Two more traps from that run: a diffusion server with `--tp-size 2` also needs `--num-gpus 2` (`num_gpus (1) must be divisible by (dp_size * tp_size)`). And when a stop silently fails, the next arm's server moves to another port, so `ab_serve`-style clients keep measuring the old server under the new label. `--strict-ports` turns that into a startup failure. Space co-resident servers' port bases 100 apart and keep them at 61000 or above: a TP2 server takes ports beyond the three it is given (a 10-apart layout failed with `Scheduler[0] port 61031 is unavailable`), and bases inside Linux's ephemeral range (32768–60999) collide with outbound connections (`address already in use` on 46010, 2026-10-13).
- **Co-resident servers carry their own instance bias: for a sub-5% host-side change, A/B inside one server (2026-10-15).** On H200, an A/A of two identical main servers resident together (Qwen-Image-2.1 TP2 512², 12 pairs) put the second server 3.5% faster (10/12). The bias is not tied to start order: one branch run came out 1.7% slower, and the same branch started first instead came out 0.9% faster. That is as large as the 1–3% a host-side optimization buys there, so a co-resident A/B cannot resolve it. Instead build both implementations into one tree and choose per request. The denoising stage sets a module global from `batch.seed % 4`, every TP rank sees the same seed, and each changed call site branches on one bit. Rotate seeds 40–44 through each round, with 44 as a second base arm (an in-process A/A, which came out within ±0.5%). Compute does not depend on the seed, so the arms differ only in the code path. The measurement patch never goes into the PR. sglang #44471 and #44478 carry numbers measured this way.
- **Qwen-Image BCG cells (2026-10-10).** On sglang main, Qwen-Image-2.1 replays no graph for any prompt whose length differs from the warmup placeholder, so its BCG cells are eager. Qwen-Image and Qwen-Image-2512 miss on `freqs_complex`, and the fallback eager forward attends the padded text, so their BCG images are wrong (PSNR 17–38 dB against eager, different composition). sgl-project/sglang#43633 has the 2.1 replay and #43632 the Qwen-Image / 2512 padding. Measured on it with `scripts/tune_sglang_serve_args.sh` (3 rounds × 5 requests): on 1×H200, 2.1 BCG is **0.5% slower** than eager (4.543 vs 4.521 s). The cell is GPU-bound, and every attention break copies its output into the graph's bridge buffer. On 2×H200 TP2 it is **1.9% faster** (2.736 vs 2.790 s). Pin BCG for the TP2 cell only, and only once the fix is on the measured sglang. A tune arm that prints `no sglang row` within seconds means that checkout's config has no such case id; `run_comparison` runs nothing and still exits 0.
- **AMD (MI355X, 2026-10-10) — three things the CUDA boxes never showed you.** (1) sglang kernels built on `sglang/kernels/numerics.py` use PTX inline asm (`mul.rn.f32`, constraint `'f'`). On ROCm, Triton prints `could not allocate output register for constraint 'f'` and the server keeps going with the broken kernel: MiniMax-H3's VAE decoder returned an all-NaN video, and every request failed with StageVerificationError. Until sglang fixes it, the AMD H3 profiles set `MINIMAX_H3_VAE_DECODER_FUSED_NORM=0`, which keeps the eager norm and computes the same values. Grep any AMD server log for `constraint` before you trust it. (2) The ROCm image has no `libGL.so.1`, and vLLM-Omni dies at `import cv2`. Run `apt-get install -y libgl1 libglib2.0-0` during box setup. (3) Stopping a round with `pkill -s <runner sid>` does not stop the framework server, because the harness starts it in its own session. It holds the GPUs until you find it (`/dev/kfd` holders whose `CUDA_VISIBLE_DEVICES` matches, or the case port) and stop that session too. (4) The MI355X devbox is a **shared-node** pod on a slurm cluster. Mid-round, cards that were empty at case start filled with ~250 GB of foreign memory within a minute, and later the node's GPU-to-GPU transport collapsed while single-GPU compute stayed normal (see `scripts/gpu_health_probe.py`). `scripts/devbox_run_cases.sh` now refuses to start a case on occupied cards; a node whose probe shows single-digit GB/s all-reduce cannot produce a multi-GPU number.
- **A home desktop drops off the network when its RAM runs out (rdxa-5090-pa, 2026-10-10).** ComfyUI's MiniMax-H3 480p run staged 63 GB for dynamic VRAM loading on a 60 GB host. The OOM killer took `tailscaled`, so the box vanished for a day while its results sat on disk; the kernel log said `Killed process ... (tailscaled)`. On such a host, do not start a cell whose weights exceed host RAM without a streaming loader, and run a memory watchdog that stops the run's own servers below ~3 GB `MemAvailable` (`pa_rerun_1011.sh` in the round's evidence does). Copy results off the box after every cell.
- **Two launch traps on h200-sci (2026-10-11).** (1) `rx devbox run box -- bash -lc '… nohup job &'` keeps the rx session open until the job exits, so the local call hangs. Launch with `setsid -f bash job.sh > log 2>&1 < /dev/null`. (2) sglang moves to another HTTP port when the requested one is taken (`Port 60009 was unavailable, using port 5446 instead`, unless `--strict-ports`). 60009 is inside Linux's ephemeral range (32768–60999), so any outbound connection can hold it. The harness polled 60009 for the whole 2400 s timeout while the server was ready on 5446. `run_comparison` now fails the start when that line names its port. Pick port bases at 61000 or above on shared boxes.
- **`rx devbox list` columns shift.** UTIL is `—` while provisioning and `NN%` once running, so `awk '{print $7}'` reads STATUS in one state and UTIL in the other (a `10%` that looked like "not running yet"). Test the row with `grep -F <name> | grep -qw running`; never index columns.
- **Do not `sed`-edit a remote script through the rx quoting layer.** `rxrun.sh box 'sed -e "s#…\#…#" a.sh > b.sh; nohup bash b.sh &'` lost the `\#` to the remote `bash -c`, sed died with `unterminated s command`, the redirect left a **0-byte b.sh**, `nohup bash` of an empty file exited at once, and the waiter sat 30 minutes on a DONE marker that could never appear. Generate variants **locally** (python, asserting each replacement matches exactly once), push with `scripts/rxput.sh` (md5-verified), and after launching **read the log's first lines before arming any waiter**. Waiters must match the failure markers too (`NEVER BECAME HEALTHY`, `REQUESTS FAILED`), not only the success one.
- **The first request of the first server on a box is a page-cache artifact.** Same config read 6.9 s as the first server after a fresh download and 4.8 s as the second; the five steady-state samples agreed to ~10 ms in both orders. Never quote a first request from the first server, and when both arms restart cheaply, run AB then BA with a fresh server per arm — "every sample of one arm below every sample of the other, in both orders" is the acceptance that survived here (permanent vs forward resident lifetime, H200, −0.23 s, 20 samples disjoint, md5 identical).

### Two things a fresh `lmsysorg/sglang:dev` box lies to you about

Both cost a full round of four boxes on 2026-09-21, and both produce an error
message that points at the wrong layer.

- **Its git clone carries a dead credential.** The image bakes a GitHub Actions
  token into `/sgl-workspace/sglang`'s `http.https://github.com/.extraheader`.
  It expires, and git then sends a dead credential to a PUBLIC repo, gets 401,
  and reports `fatal: could not read Username for 'https://github.com': No such
  device or address` -- which reads like missing network or missing setup. The
  network is fine. Fetch with the header blanked for that command only:
  `git -C <repo> -c http.https://github.com/.extraheader= fetch --depth=50 origin main`.
  You will need this whenever the image predates the model you are benchmarking.
- **`HF_HOME` does not decide where weights are read from.** Several clusters
  export `HUGGINGFACE_HUB_CACHE=/cluster-storage/models` into every shell, and
  both it and `HF_HUB_CACHE` outrank `HF_HOME`. Set only `HF_HOME` and the
  runtime reads a READ-ONLY cache, which surfaces as `ValueError: Could not get
  model info for '<model>'. If using a safetensors file, please specify
  pipeline_class_name` -- a message that reads as "this model is unsupported".
  `scripts/devbox_run_cases.sh` now pins all three; do the same in any ad-hoc
  script.

### When the client metric cannot resolve the frameworks

The Fairness Checklist makes client-side wall clock the headline because it is
the only framework-agnostic number. That is right, and it carries an unstated
precondition: the client metric's *resolution* has to be finer than the
difference being measured. Check it, because a framework can break it.

LightX2V's sync endpoint releases responses on a ~0.5 s tick. Every client
latency measured against it on Qwen-Image-2.1 landed within 0.010 s of a 0.5 s
multiple (4.505, 5.004, 14.509, 14.510) while its own server-side `RUN pipeline`
times (4.443-4.477 s, 14.10-14.20 s) were nowhere near one. On a 4.5 s workload
that tick is 11%, against framework gaps of ~2%: the client number reports the
quantiser, not the framework, and whichever side of the boundary the compute
lands on decides the "winner".

It took three things stacked to see it, and any one alone gives a wrong answer:

- **repeat more than three times.** Three repeats read 4.505 s and looked like a
  tie; seven read 5.004 s and looked like a 9.4% sglang win. Both were sampling
  a bimodal client distribution.
- **interleave.** The paired ABAB rounds came out -0.2%, +9.6%, -0.4% -- mixed
  sign, so no resolvable difference. A sequential pass would have published
  whichever round it happened to run.
- **read the competitor's own server log.** It showed the compute is not bimodal
  at all (0.8% spread), which is what proves the variance is in the serving
  layer rather than the kernels.

So: when two frameworks land within a few percent, say "not separable" and give
the server-side numbers as diagnostics, rather than promoting a difference the
measurement cannot support. A quantised serving layer is still a real cost to a
real user -- report it as the distribution's shape (sglang 4.51-4.57 across
fifteen samples; LightX2V ten at 4.50 and five at 5.00), not as a median.

### Installing a competitor when the box's torch has moved on

`install_comparison_frameworks.sh` builds flash-attn from source on purpose
(`--no-binary flash-attn`). On a devbox whose torch is 2.14+cu130 that build
fails with `#error C++20 or later compatible compiler is required to use ATen`
and a wall of `std::string_view has no member named ends_with`: flash-attn
2.8.3's setup.py pins `-std=c++17`, and 2.8.3.post1 is the newest release on
PyPI, so there is nothing to bump to. Do not patch a competitor's build to get a
number -- run it in the environment its own project publishes, which is both
faster and the more faithful reading of "give each framework its best supported
path".

Two traps when you do: a project's README may name an image tag that does not
exist (LightX2V documents `lightx2v/lightx2v:26062001`, and the real tags carry
a platform suffix -- `26062001-cu130` for datacenter, `...-cu130-5090-*` for
sm120), and `rx devbox acquire` caps you at 6 active boxes, so a second image
usually means releasing a finished one first. Check every artifact is already
pulled locally before releasing -- a released box is gone.

When a second box is not worth it, the same principle works inside the venv:
hold torch at the version the competitor's own image ships. For LightX2V that
is torch 2.11.0 (lightx2v/lightx2v:26062001-cu130), passed as
`PIP_CONSTRAINT=<file with torch==2.11.0, torchvision==0.26.0,
torchaudio==2.11.0>` around a normal `install_comparison_frameworks.sh
lightx2v`. LightX2V pins no torch, so on 2026-09-25 pip took the just-released
2.14 and the flash-attn build died on `namespace "std" has no member
"strong_ordering"` (torch 2.14's headers need C++20); with the constraint the
same installer built cleanly. This selects the upstream environment rather than
patching the competitor's build.

**Install each round into a FRESH venv root.** The 2026-09-15 biweekly run lost
every vLLM-Omni cell because `python3 -m venv --clear` over the existing tree
on /personal failed with `Directory not empty: 'torch'` -- NFS will not always
delete a large tree in one pass -- and the installer went on without a venv.
A new root costs one install per framework and cannot hit it.

### A read-only model cache with empty snapshots

On b200-verda-k8s `/cluster-storage/models` is mounted read-only and its
`snapshots/` directories are empty while `blobs/` and `refs/` are complete.
huggingface_hub decides "already downloaded" by looking for `blobs/<etag>` in
ITS OWN cache dir, so build an overlay in a writable cache (`/scratch/hf/hub`):
per repo, copy `refs/`, symlink every shared blob into `blobs/`, leave
`snapshots/` empty. `snapshot_download` / `hf_hub_download` then materialise
snapshot links in the writable dir for every cached file and download only what
is missing. On 2026-09-25 the thirteen sglang repos of the matrix resolved this
way with 0 GiB transferred. Point the runner at it with `DBF_HF_HOME=/scratch/hf`
(devbox_run_cases.sh derives `HF_HUB_CACHE=$HF_HOME/hub` from it).

**A shared cache can hold a blob whose content no longer matches its name — check
before you trust it.** Small (non-LFS) blobs are named by the git sha1 of their
content, so `git hash-object <blob>` must print the blob's own name; the audit over
all 297 small blobs the matrix links to takes seconds. On 2026-09-25 exactly one
failed: `/cluster-storage/models/models--Lightricks--LTX-2/blobs/67136eaf…`
(`text_encoder/config.json`) hashed to `857e14f7…`, mtime 2026-09-13 12:09 UTC —
the previous B200 round, when that cache was still writable. The copy under
`/cluster-storage/models/hub` was intact, so the overlay was repointed there. The
writer was sglang: its overlay materializer (`runtime/utils/model_overlay.py`
`_link_or_copy_file`) hard-links (else symlinks) every component file of the
auxiliary repo into the materialized tree, and `MickJ/LTX-2.3-overlay`'s
`materialize.py` then `open(path, "w")`s `text_encoder/config.json` — through the
link, into the cache blob. On a read-only cache the same write fails as `OSError:
[Errno 30] Read-only file system: …/materialized_models/Lightricks__LTX-2.3-….tmp/
text_encoder/config.json` and the LTX-2.3 server exits before health. Fix belongs
in the materializer (write a temp file and `os.replace` it, which replaces the
link instead of writing through it). Until then, give that one file a private
copy for the materialization, turn the materialized tree's entry into a real
file, and restore the link (`/personal/bench0925/post_round_job.sh` step A does
exactly this). The corrupted config lacked `dtype`, `_sliding_window_pattern`
and `layer_types`; sglang's per-stage times were identical on both files, so it
changed no compute, but a row measured on it is not a row on the published model.

### ComfyUI

ComfyUI (added 2026-09-25) serves workflow graphs, not a generation endpoint:
the harness renders `configs/benchmark/comfyui/<name>.json` (API format,
`{{placeholders}}` filled from the case) per request, POSTs it to `/prompt`
and waits on the websocket. Things that decide whether its number means
anything:

- **Its node cache answers repeats.** A second identical graph comes back from
  cache without sampling, and the harness repeats the seed on every request (and,
  before 2026-09-30, the prompt and reference image too; see the Fairness
  Checklist). Templates therefore put an undeclared `__bench_nonce` input on the
  node(s) that consume the request (text encoders). Undeclared inputs are part
  of the cache key but are not passed to the node (verified in
  `comfy_execution/caching.py` / `execution.get_input_data` at 88ab4a06), so the
  encoder and everything downstream re-run while the loaders stay cached --
  what a resident server does. Every request is checked: a sampler in the
  `execution_cached` list is a failure. The runlog prints the cached nodes
  (`cached node(s): 1,2,3,7` on FLUX.1 = three loaders + the empty latent).
- **Completion is `executing` with `node: null`.** `execution_success` is sent
  before /history is written, so reading outputs right after it can race.
- **The official templates default to quantized weights** (fp8_scaled,
  fp8mixed, int8_convrot, nvfp4_awq, pruned DiTs). Every cell here swaps in the
  full-precision file from the same repo family; the case's `comfyui.models`
  maps each loader filename to `repo:path`, and the builder fails if a graph
  loads a file the map does not name.
- **A `comfy_quant` checkpoint runs W8A8, whatever the startup log says.**
  Comfy-Org's `*_fp8_scaled` (and int8/nvfp4) repacks carry per-layer
  `comfy_quant` metadata, which routes them through `mixed_precision_ops`; on
  sm90+ its inference path quantizes every linear's activations too
  (`quantize_fp8_tensor_kernel` + an `nvjet_sm100_qqtst` GEMM). The line
  `model weight dtype torch.bfloat16, manual cast: torch.bfloat16` covers only
  the unquantized layers -- it is how the 2026-09-25 Ideogram-4 cell got
  published as "same precision class" while running W8A8 (2.7% relative error
  per linear, 1.75x faster GEMMs, and per-tensor requantized where the official
  release scales per row). There is no switch to turn it off. When a model's
  only release is FP8, map the loader file to `dequant-fp8:<repo>:<folder>`:
  the harness dequantizes the official FP8 exactly as sglang's weight-only FP8
  does and ComfyUI loads plain BF16. Confirm with a one-linear kernel probe: no
  `quantize_fp8` kernel, no `qq` GEMM.
- **One multi-GPU path only**: the core `MultiGPU_WorkUnits` ("MultiGPU CFG
  Split") node puts CFG branches on separate cards; there is no SP/TP.
  `max_gpus=1` is a no-op, so templates carry it with `{{cfg_gpus}}`. ComfyUI
  has no GPU-count flag and `--cuda-device` rewrites CUDA_VISIBLE_DEVICES with
  ABSOLUTE ids, so the harness narrows visibility to the first `num_gpus` of
  what it was given instead. **`cfg_gpus` defaults to 1 in the client**: a
  multi-GPU cell must set `comfyui.params.cfg_gpus`, or the split is a silent
  no-op. The FLUX.3 cell was first committed without it, and its "2-GPU" and
  1-GPU runs both measured 9.05 s.
- **Compile and dynamic VRAM conflict; `--gpu-only` resolves it.** ComfyUI
  master auto-enables fast-disk / dynamic VRAM. Its malloc graph
  (`comfy/model_prefetch.py` → `comfy_aimdo.malloc_graph.record`) then runs
  inside the TorchCompileModel trace, and the first KSampler fails with
  `'torch.Stream' object has no attribute 'cuda_stream'`. That error is why
  Qwen-Image 2.1 and MiniMax-H3 went eager. `--gpu-only` turns dynamic VRAM off,
  and compile then runs: FLUX.3 on H200 measured 9.05 s compiled vs 9.73 s eager
  (2026-10-16, ComfyUI 5a665890). The flag changes placement only. Use it
  wherever the graph fits on the card before falling back to eager.
- **A gated Comfy repack can usually be rebuilt from the model's own repo.**
  `black-forest-labs/flux-3-image-klein-comfy` returned 403 to a token that
  could read `flux-3-image-klein-base`. The HF tree API exposes LFS sha256
  without file access. Comparing hashes showed the Comfy DiT and VAE are
  byte-identical to the Base repo's root `model.safetensors` / `ae.safetensors`.
  The Comfy text encoder is the Base repo's two transformers shards in one file:
  ComfyUI's Qwen3-VL loaders strip the `model.language_model.` prefix
  themselves. So map the DiT and VAE to the Base files, and the text encoder to
  `merge:<repo>:text_encoder`, which joins BF16 shards with names and values
  unchanged.
- Each case gets its own model tree of symlinks (`--extra-model-paths-config`),
  because the checkpoints do not have unique names (FLUX.1, Z-Image and FLUX.2
  all ship `vae/ae.safetensors`).
- V3 autogrow inputs are keyed `<input>.<name>` in API format:
  `ref_images.ref_image_0` (MiniMax-H3 R2V), `images.image_1` (Qwen-Image 2.1).
- **LTX on ComfyUI (the LTX-2 and LTX-2.3 rows were retired for LTX-2.5 on
  2026-10-24).** LTX-2.3's stage-1 multimodal guider (up to four DiT passes a
  step) had no official graph, so that cell was `no_profile`. LTX-2.5's official
  T2V template (`video_ltx2_5_t2v`) is the case's distilled two-stage at cfg 1,
  but ships the int8-convrot DiT and text encoder, decodes with the diffusion
  VAE, starts stage 2 at sigma 0.85 instead of 0.909375, and has a
  prompt-enhancer node. A bf16 graph with the conv VAE and the official stage-2
  sigmas is still to be built; it would run on one GPU (cfg 1 leaves the CFG
  split nothing to split).
- Before a round, `scripts/smoke_comfyui_workflows.py` runs every workflow once
  at 2 steps through the harness's own launch/request path (all twelve passed
  in about ten minutes on 2026-09-25).

### FastVideo (2026-10-08)

FastVideo (hao-ai-lab/FastVideo, the home engine of the FastH3 distillations)
serves the four MiniMax-H3 cases; every other case classifies it. Its profiles
are VALIDATION PENDING until a GPU round measures them.

- **Install**: `scripts/install_comparison_frameworks.sh fastvideo` clones
  `FASTVIDEO_INSTALL_SPEC` (`https://github.com/hao-ai-lab/FastVideo.git@<sha>`,
  default `@main`) into `<venv>/FastVideo`, fetches only the kernel submodules,
  and runs FastVideo's own `UV_TORCH_BACKEND=cu130 uv pip install -e ".[fasth3]"`.
  uv is required: its `[tool.uv.sources]` builds fastvideo-kernel from the same
  checkout (ThunderKittens sm_90a, the sm_100a/103a VSA forward, the fused Ulysses
  all-to-all) and pins flash-attn-4 to 14c37795; pip ignores that table. One venv
  serves Hopper and Blackwell (`TORCH_CUDA_ARCH_LIST` defaults to
  `9.0a;10.0a;10.3a`, `10.0a;10.3a` on aarch64). The installer refuses an nvcc whose
  CUDA major differs from `FASTVIDEO_UV_TORCH_BACKEND`, prints the kernel routes it
  built, and adds FA3 from LightX2V's prebuilt artifact (torch212-cu130): without
  `flash_attn_interface` FastVideo's FLASH_ATTN quietly becomes SDPA on Hopper. The
  run records the checkout commit; the editable install says 0.2.1 at every commit.
- **Launch**: `fastvideo serve --config <stub {"generator": {}}>` with the model,
  GPU count, host, port and output dir as `--generator.*`/`--server.*` overrides,
  then the profile's `serve_args`, also all overrides -- the recorded command is
  the whole configuration. **Every offload switch defaults to true**, so a resident
  profile writes `false` for dit, dit_layerwise, text_encoder, image_encoder and
  vae; the build lint flags any it does not.
- **Request**: JSON to `POST /v1/videos/sync`, which blocks and answers with the
  MP4, so the clock stops at the last MP4 byte with no poll quantum (sglang and
  vLLM-Omni are polled at 0.2 s). The body is checked for a `vide` track and, with
  the entry's `output_audio`, a `soun` one: FastVideo saves a silent MP4 when its
  mux fails. The request model is `extra="forbid"`: prompt, size, num_frames, fps,
  num_inference_steps, seed, guidance_scale 1.0, `task`, and for Ref2VA
  `image_reference: [{"image_url": <data URI>}]`. Never a flow_shift: H3's shifts
  (12/3, V2 10/3) come from the checkpoint's scheduler configs.
- **Steps**: FastVideo counts sigma grid points
  (`linspace(1, 0, num_inference_steps)`), as TRT-LLM does. FastH3 V2 sends 9 = 8
  forwards (its denoiser rejects any other count); base H3 sends 50 = 49 forwards.
  vLLM-Omni and sglang (since sglang#38671) count evaluations, so V2 sends them 8
  and the base H3 cases send them 49. ComfyUI counts evaluations and still gets
  50 on the base cases: one forward more, its own extra work.
- **Lossless vs not.** On: #1930's bit-identical switches
  (`FASTVIDEO_MINIMAX_H3_EXACT_KERNELS=all`, Triton RoPE/AdaLN/SwiGLU rounding where
  eager rounds; `FASTVIDEO_H3_VSA_HEADS_FIRST_TILE=1`; `FASTVIDEO_H3_VAE_TILE_PARALLEL=1`,
  which needs an uncompiled VAE), #1807's `FASTVIDEO_ULYSSES_A2A=auto` (matches NCCL
  exactly, falls back to it), resident encoders, parallel VAE decode, and regional
  DiT compile (`inference_torch_compile`) where FastVideo has a compile-safe route:
  dense FA2/3/4, and VSA-H3 only on sm_100a with 64-token tiles -- Hopper's V2 DiT
  runs eager whatever the switch says (its profile's policy_exception). Under
  compile the exact kernels and heads-first tiles stand aside. Off, because they
  change the output: `FASTVIDEO_MINIMAX_H3_FUSIONS` (FP32 round-once; #1930: ~95% of
  pixels change), `FASTVIDEO_MINIMAX_H3_FA4_PACKED_VARLEN` (FastVideo: "not an
  exact-parity mode"), NVFP4/FP8, the TAEH3 decoder. Also off: the Ref2VA memo
  (`FASTVIDEO_H3_REF2VA_MEMO_ENTRIES`), a content cache that distinct inputs miss.
- **Placement**: Hopper profiles FSDP-shard the 66.3 GB DiT -- replicated, it, the
  resident 66.7 GB Qwen3-VL and the 11 GB of VAEs (the video VAE is 10.4 GB in
  fp32) come to 144 GB, more than an H200 holds -- and use FA3 and V2's TK kernel;
  Blackwell profiles replicate it (FastVideo's measured GB200 layout) with FA4
  (`FASTVIDEO_FA4=1`, never auto-selected) and the sm_100a VSA kernel.
- **First GPU run**: read the receipts in the server log (`Using FlashAttention-3`
  or `-4`, the VSA-H3 backend, `FastH3 checkpoint schedule: 8 transformer
  forwards`); A/B every profile against `DIFFUSION_BENCH_DISABLE_TORCH_COMPILE=1`
  (eager, where the exact kernels take over) and keep the faster, with a dated
  policy_exception if eager wins; A/B FSDP against replicated on B200; ffprobe one
  MP4. `scripts/tests/test_fastvideo_integration.py` checks the command, request
  and MP4 handling offline.

### A checkpoint whose images are RGBA

Qwen-Image-2.1 emits RGBA. The default response encoder is JPEG, which cannot
hold an alpha channel, so every request dies with `OSError: cannot write mode
RGBA as JPEG` and reaches the client as a bare `HTTP 500` with no hint. The
harness now asks every image request for PNG (`IMAGE_FORMAT_FIELD`, 2026-10-23),
so this cannot recur; the Qwen cases' `request_extra.output_format: png` predates
that and agrees with it. Check a new checkpoint's mode before blaming the server.

### The generated config is not the sources

`configs/comparison_configs.json` is built from `configs/benchmark/cases/`. Edit
a case and forget `scripts/build_benchmark_config.py` and nothing tells you:
`test_config_copies_in_sync.py` compares the two GENERATED copies with each
other, and they are equally stale. A case field renamed to the name the harness
actually reads shipped that way, and four GPUs ran with the dead key.
`scripts/tests/test_built_config_matches_sources.py` now rebuilds into a scratch
copy and requires a match -- run the suite, not just the build.


### A competitor that learned a model since the case was written

A cell classified `unsupported` stays that way until someone re-reads the reason. vLLM-Omni merged FLUX.3 (#9523) six days
before the 2026-11-16 round; the case still said "no FLUX.3 pipeline, PR open", the round published without that row, and
when it was finally measured (2026-11-18) vLLM-Omni was 7% ahead of sglang on it. Before every round, check each
`unsupported` / `no_profile` reason against the competitor's pin: list the model directories at that commit
(`vllm_omni/diffusion/models/`, `tensorrt_llm/_torch/visual_gen/models/`, LightX2V `configs/`) and its supported-models doc.
`reports/round-20261116/learnings.md` has the whole follow-up.

When a competitor is ahead, lay the two torch-profiler kernel tables side by side before blaming "they compile"
(`scripts/trace_kernel_summary.py`; sglang: request fields `profile: true, profile_all_stages: true` with
`SGLANG_DIFFUSION_TORCH_PROFILER_DIR`; vLLM-Omni: `--profiler-config '{"profiler":"torch","torch_profiler_dir":...}'`, then
POST `/start_profile`, one request, POST `/stop_profile`). On FLUX.3 the GEMMs and attention were identical; one activation
kernel was not. `SGLANG_DIFFUSION_SYNC_STAGE_PROFILING=1` gives sglang's real stage split: its default stage timers are
asynchronous, and the "decode" time and the client-minus-stages tail absorb the denoise tail.

sglang's profiler records Python stacks and shapes by default (`SGLANG_PROFILE_WITH_STACK` and `SGLANG_PROFILE_RECORD_SHAPES`
default to 1 in srt's environ). On 2-4 step H3/Wan requests (2026-12-07, H200) that made each rank's trace 0.6-1 GB gzipped:
the export ran past 20 minutes, `stop_profile` timed out after 600 s, and killing the server truncated four of the files.
For a kernel timeline, start the server with both set to 0. The 2-step Wan 2xH200 trace was then 3.7 MB per rank. Turn
`RECORD_SHAPES` back on only to trace a copy kernel to the op that launched it. A server started by hand (not through the
harness) saves each reply as `outputs/<request uuid>.mp4` relative to its own working directory. Find the md5 there from
the uuid in its log.

A competitor's per-request option can be an A/B arm: a profile's `request_extra` is laid over the case's request extras for
that framework (first user: vLLM-Omni Wan `extra_params.preencode_mp4`). LightX2V sets `PROFILING_DEBUG_LEVEL=2` unless told
otherwise (a device synchronize and a log line around every denoise step); a new LightX2V cell needs `PROFILING_DEBUG_LEVEL=0`
in its `extra_env` the way the H3 entries have it.

### Putting an urgent arm ahead of a running plan queue

`scripts/run_plan_queue.sh` runs one item at a time, so a long plan blocks a ten-minute experiment for hours. To cut in:
(1) add a gate item that sorts before the experiment (`until [ -e $STATE/go ]; do sleep 2; done`) and the experiment itself;
(2) copy the running item to a later name so it runs again; (3) kill the running item's whole process tree (TERM, 12 s,
KILL); (4) while the queue sits at the gate, kill every leftover `vllm serve` / `sglang serve` / `run_comparison` /
`DiffusionWorker` process and check `nvidia-smi` shows 0 MiB; (5) `touch $STATE/go`. Killing without the gate leaves the
plan's next arm running as an orphan that holds the GPUs under the new item (twice on 2026-11-18). Do not `pgrep -f` a string
that is also in your own remote command line: it matches your shell.

### A default-off switch that wins on one cell

A competitor's gain from an option (vLLM-Omni's copy-engine Ulysses exchange, 2026-11-19) points at sglang's own default-off
counterpart. One winning cell is not a default: (1) force the switch on in every cell that reaches the code path, selected
profiles and candidate layouts alike (FastH3 -1.6%, Qwen-Image at Ulysses 4 +8.7%, the rest flat); (2) measure the primitive
alone across the quantity that differs between the winners and the losers (`scripts/bench_a2a_sweep.py`: payload per rank, by
group size); (3) histogram what the real cells send (a `sitecustomize.py` in the tree's `python/` directory wrapping the
function; `DBF_SGLANG_PYTHONPATH` must stay one directory, the harness checks it); (4) put the choice where the quantity is known
and measure the exact patch against main again. The primitive alone understated the end-to-end gain here (at break-even alone,
FastH3 still gained 0.2-0.3%), so the threshold needs the end-to-end arms, not only the sweep.

### Timing a server with your own client

The harness tags every prompt (`(take NN)`), because sglang answers a repeated prompt from its conditioning cache. A hand-written
loop that repeats one prompt measures that cache: FLUX.3 read 1.858 s that way against 1.889 s with a different prompt per
request. Vary the prompt, and do not set such numbers beside harness numbers: the harness's client adds a few ms of its own.

An in-process sampler (`sys._current_frames()` from a thread) undercounts whatever holds the GIL in C (PNG encode, pickling,
kernel launches): read it for where a rank waits and which code runs on which rank, not for milliseconds. Idle ranks sit in the
request broadcast, so the sampling window's idle padding shows up there on every rank.

### One arm with another request field, and an "eager" arm that is not

- To send one arm's requests with an extra field (2026-11-19: `quality: exact`
  as a numerics reference), give a candidate profile a `request_extra` next to
  its `serve_args`; the harness lays it over the case's request. Do it on the
  box's checkout, rebuild with `scripts/build_benchmark_config.py`, and restore
  **both** generated copies afterwards (`configs/` and
  `src/diffusion_bench/comparison_configs.json`).
- A profile without `--enable-breakable-cuda-graph` is not an eager arm: sglang
  turns the breakable graph on by itself for validated models (LTX-2.3 among
  them). The LTX-2.3 `default` arm produced the same md5s as the explicit graph
  arm. For a real eager arm pass `--enable-breakable-cuda-graph false`, and
  confirm with the server log (`[Diffusion BCG] captured`).
- Before reading a PSNR between two trees as a quality change, measure the
  model's own band: LTX-2.5's videos move 24-29 dB between any two numerically
  different correct runs (lossless against exact, K/V-gather against Ulysses).

### Reproducing an InferenceX VideoGenX cell

VideoGenX (https://inferencex.semianalysis.com/vgx) runs its own builds daily; a cell there is
reproduced from its public sources, not from this repo's profiles (2026-11-22, MiniMax-H3 on AMD).

- **Read the engine builds from the data, not from hearsay.** `GET /api/v1/views/video?view=overview`
  returns every cell; `point.runtime` is the engine commit and `point.server` the parallel layout.
  A relayed "vLLM-Omni v0.32.0" was v0.30.0 (`a8576ccb`) on MI355X.
- **Serve flags and env** are in SemiAnalysisAI/InferenceX,
  `inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/<model>/<engine>/<hw>/video/*.yaml`;
  the images are in `inferencex-e2e/configs/{amd,nvidia}-master.yaml`.
- **Use their request shape** (`video-generation/evaluator/runner.py`, `_payload`): both engines
  get `POST /v1/videos`, a 0.1 s status poll and `/content`; vLLM-Omni takes multipart with
  `width/height/fps/num_frames` and `extra_params.target`. Latency is submit to the last MP4
  byte, p50 is `statistics.median`, one warmup case. `scripts/vgx/vgx_client.py` does this;
  `arm.sh` / `chain.sh` run fresh-server arms one after another on GPUs `0..N-1`.
- **Two engines on one node need two images.** On a k8s cluster swap the image in place
  (`rx devbox reprovision`) and keep data on the data volume. The new container has no sshd, so
  poll and fetch with `rx devbox run` (a wait loop on `ssh` idled a box for 2.5 h). Slurm-variant
  clusters cannot reprovision.
- **MI350X stands in for MI355X within about 2 points.** SGLang v0.5.23 against vLLM-Omni v0.30.0
  on 8x MI350X (virtual functions): +6.3 / -2.3 / -3.7 / -5.3 % at 8 / 4 / 2 / 1 GPUs; VideoGenX
  on MI355X: +5.1 / -3.6 / -3.7 / -7.7 %. Run that calibration pair before reading other arms.
  Per-cell min-max stayed under 1 % and two near-identical trees 7 h apart differed by at most
  0.5 %, so 8-10 requests give the same median as 20 on the long 1- and 2-GPU cells.
- **VGX v2 (PR #5309) runs through the harness itself** (2026-12-04): `minimax_h3_vgx_v2_{1,2,4,8}gpu`
  and `wan22_vgx_v2_{1,2,4,8}gpu` carry the spec's warmup and 20 (prompt, seed) pairs as `prompt_set`
  (`scripts/gen_vgx_v2_cases.py` writes them from the YAMLs and checks VGX's `plan_sha256`), and
  `vgx-<hw>-<n>gpu` profiles hold the recipes with `--revision` pinned (H3's `main` has moved past the
  spec's 42ed227e). Only for these cases does sglang read `/content` inside the timed window; every
  other sglang video cell stops its clock at `completed`. vLLM-Omni uses `/v1/videos/sync`, timed to
  the last byte, without VGX's 0.1 s poll quantum. VGX's own serial `latency_seconds` also includes its
  media validation (`runner.py`, `validate_media` before `finally`); `submit_to_media_seconds` is the
  last-byte figure to compare with. Its vLLM-Omni codec options drop Omni's default `threads: 0`.
- **Version arms in a plan:** `DBF_SGLANG_VENV=<venv>` serves a pip-installed sglang (no tree on
  PYTHONPATH; the row records `sglang_runtime.install: pip` and the venv's version) and
  `DBF_VENV_ROOT=<root>` a second competitor install. A 1-GPU VGX cell sends 21 long requests: raise
  that arm's `DBF_CASE_TIMEOUT`, and check one Wan request fits the harness's 1200 s `REQUEST_TIMEOUT`.
- **vLLM-Omni on H200 needs `fa3-fwd` for Wan2.2** (0.32.0 and 0.34.0, 2026-12-05). The pip install
  dies at warmup with FLASH_ATTN + compile (`InternalTorchDynamoError` tracing vllm's
  `_is_fa2_supported`); `fa3-fwd==0.0.3` is both tags' `[dev]` extra, and with it the 0.32.0 VGX
  command lands within 0.1 % of VGX's number, so VGX's image carries it. Install it into a venv root of
  its own (`install_comparison_frameworks.sh` + `uv pip install fa3-fwd==0.0.3`). cuDNN is not a fair
  stand-in (+13 %). H3 does not take that path.
- **A prompt-set result has no stage split, and `comparison-logs/<case>_<fw>.log` is overwritten by the
  next arm of the same case.** For the e2e − stage-sum gap run a 3-prompt sglang arm with
  `SGLANG_DIFFUSION_SYNC_STAGE_PROFILING=1` (async timers under-read H3 1-GPU denoise by 5 s) and read the
  stage lines and vLLM-Omni's progress bars from `logs-ab/run_<tag>_<arm>_<case>.runlog`, which keeps
  the `[server]` lines per arm.
- **Refreshing an InferenceX image (2026-12-10): smoke before the PR, check after the sweep.** No
  same-box version matrix. Before opening the PR, run `scripts/vgx/smoke_cell.py` inside the new image
  for one cell per model (H3 4 GPUs, Wan2.2 2 GPUs). It runs the bound official serve, InferenceX's
  `run_matrix` client with 1 warmup and 2 requests, and the work attestation. After the PR's sweep,
  `scripts/vgx/check_sweep.py <run-id>` (no GPU) compares every cell's P50 with the published cell of
  the same model/shape/precision/hardware/engine/GPU count. It flags a cell slower by more than 1 %, any
  invalid request, an invalid or missing attestation (vLLM-Omni is unattested), a failed cell or a
  missing bundle; re-measure only the flagged cells. Gotchas: results live in
  `h3-results-<run>-<attempt>-<recipe-fingerprint>` bundles of about 120 MB (MP4s), so extract only the
  JSON. A failed cell still leaves a small bundle whose cell `status` is `failed` and `metrics` null.
  The view's defaults are `precisions=[bf16]` and `lossy=false`, one workload per request. The
  `unofficialrun=<run>` overlay is missing for some fresh PR runs. `/api/unofficial-run` serves LLM runs
  only. The spec loader rejects a v2 set with other than 20 prompts, so cut the plan, not the YAML.
  On an rx pod, unset `HF_HOME`/`TRANSFORMERS_CACHE`/`HUGGINGFACE_HUB_CACHE`: they point at the read-only
  model mount and vLLM-Omni's remote code fails to start with Errno 30.

## Failure Classification

Classify every failed or missing cell:

- `unsupported`: upstream does not support this model/task
- `no_profile`: upstream support is unknown or possible, but this benchmark has no validated aligned serving profile
- `not_run`: framework is configured for the case, but this result artifact does not include a run
- `failed`: server or request failed; include the short root cause
- `invalid`: command used wrong shape, frames, model, dtype, cache, compile, or sampling params

If the failure is SGLang, treat it as a bug or bad profile and fix before finalizing the report. If the failure is another framework, verify the official docs/scripts before marking unsupported.

**A verdict that is really the box's belongs to the box.** `status` is global and drops the framework on EVERY hardware, so an OOM-on-80GB classified globally silently removes a competitor from a Blackwell matrix for a constraint that expired with the machine. Scope it with the case file's `status_by_hardware` (`{"h100": {"status": "failed", "reason": "..."}}`) — see the `diffusion-case-onboarding` SKILL for the schema. Ask which one you mean before writing a `failed`/`unsupported`: "this framework cannot run this case" is global; "it could not run it on this box" is per-hardware. Re-examine old global verdicts whenever the run moves to a bigger box — that is exactly when a stale one goes unnoticed.

## Reports And Images

Formal reports use the fixed tracker issue, not ad hoc issues. For this repo, keep `mickqian/diffusion-bench-framework#1` as the canonical tracker and maintain one latest data-only formal report comment there.

Formal issue comments should be data-only: run metadata, framework versions, case tables, ratios, statuses, and reasons. Put debug analysis elsewhere.

Use the fixed artifact workflow for future reports:

- regenerate merged JSON, issue Markdown, dashboard Markdown, PNG, and SVG from `scripts/generate_h200_report_artifacts.sh`
- review `tmp/report/h200-framework-comparison-merged-local.issue.md` and `.png`
- delete stale formal tracker comments before appending the new generated issue Markdown
- keep the report shape stable so historical comments/images are comparable

For comparison images:

- group rows by case so SGLang and other frameworks are adjacent
- separate single-request and throughput sections
- show missing/failed cells explicitly
- show ratios relative to SGLang for the same case
- include source result JSON names and filter rules in the footer
- regenerate from a fixed script so future reports are reproducible
- include every framework in scope, even when the cell is `unsupported`, `no_profile`, `failed`, or `not_run`

Formal tracker-issue report (data-only comment on the fixed tracker `mickqian/diffusion-bench-framework#1`, one grouped block per case, stable layout across runs):

- run header: run timestamp, benchmark commit, sglang commit/version, run id, GPU count + model
- case metadata table: `| model | task | dims | steps | cfg |`
- framework comparison table: `| framework | profile | gpus | single_e2e_s | single/sglang | single_status | done/reqs | concurrency | p50_s | p50/sglang | p95_s | p99_s | qps | qps/sglang | throughput_status | reason |`
- thinnest-lead tables (`### Thinnest lead - <mode>`, before the per-case blocks; `thinnest_lead` in `docs/data/latest-cross-framework.json`): per mode, the three comparable cases (the headline's rule) with the smallest SGLang-Diffusion margin over the fastest competitor, losses first; single_e2e rows add sglang's `diagnostic_client_s | stage_sum_s | unattributed_tail_s`
- delete stale formal comments before appending the new one; keep interpretation OUT of the comment (if a run looks unfair/regressed, write a separate investigation note)

**2026-09-30: itemize the tail, and read the thinnest lead first.** Every performance breakdown lists `e2e - sum(stages)` as its own row, with e2e measured to the last response byte. sglang's stage timers stop before the output is saved, so the ~1 s serial MP4 encode behind the external MiniMax-H3 few-step 4-GPU result was in our own data (the 2026-09-25 LTX-2 note above) and never itemized. Each sglang single_e2e cell whose diagnostic ran (median under `PERF_DUMP_MAX_S`) now carries `unattributed_tail_s` / `unattributed_tail_frac` next to `diagnostic_stages_s`, `diagnostic_stage_sum_s`, `diagnostic_client_latency_s` and, for polled video, `poll_interval_s`, all from the one diagnostic request, so they add up. Until sglang#41711 lands, that request's tail also holds the dump's own first-call NCCL setup (~0.2 s on multi-GPU servers), visible as `diagnostic_client_latency_s` above `client_latency_s`. After a round, read the thinnest-lead table before the headline count: "fastest in 14/15" reads the same whether the wins are 2.5x or 1.03x, and it does not name the loss.

## Publishing A Completed Run

After a full run, publish results so they are durable and comparable over time:

- commit the complete result JSONs (every case, every framework, single + throughput) into the repo
- update the GitHub Pages benchmark section: write `docs/data/latest-cross-framework.json` and append the run to `docs/data/historical-cross-framework.json`, then run `scripts/refresh_docs_data.py` to refresh the inline preview
- the published benchmark MUST state the **benchmark date** and the **exact version/commit of every framework** (sglang commit, vllm-omni commit, lightx2v commit, trtllm-visual version) — a latest-vs-latest comparison is uninterpretable later without the dated version set
- **Re-measuring a few cells of a published round goes INTO that round, under its run id.** The page opens on the newest tab, so a supplement published as its own run hides every cell it did not re-measure: the 2026-11-02 2xB300 supplement (4 cells, c7a3e86) made the benchmark section read as four cases and the rest as deleted. Republish the round instead (8c2a8d4 is the worked example): copy the new inputs into `reports/<round>/raw/`, append them to `manifest.merge.inputs_in_order` with a `merge.replaced` entry, list the round's version-anchor input again after them (the run-level versions come from the last input), pass `DBF_REPORT_DIR=reports/<round>` plus the round's `--round`/`--round-label` and its current `--note`s (the policy block is rebuilt, not inherited), then diff every section against the previous publish so only the re-measured cells moved.

## Output Discipline

When reporting back, include:

- which result JSONs were used
- which framework versions/commits were compared
- which cases were excluded and why
- whether data is benchmarked, failed, unsupported, or supported but not run
- exact paths to generated report/image artifacts

## Install & Environment Reference

Operational knobs relocated from the README. The runner installs conflicting frameworks into isolated virtualenvs; override the specs below only when intentionally changing a tracked ref.

**Pins are time-of-report snapshots, not permanent defaults.** The install specs below (e.g. `vllm-omni==0.18.0`, a fixed `LIGHTX2V_INSTALL_SPEC` commit, `tensorrt-llm==1.3.0rc18`) capture the competitor version tracked when that report ran, for reproducing *that* run only. **A fresh complete run defaults to latest-vs-latest** (see *Default Run Configuration* above): sglang `origin/main` against competitors' newest. Override every competitor spec to latest and record the resolved versions/commits in the result artifact: `VLLM_INSTALL_SPEC=vllm` (newest), `VLLM_OMNI_INSTALL_SPEC=git+https://github.com/vllm-project/vllm-omni.git` (main HEAD), `LIGHTX2V_INSTALL_SPEC=git+https://github.com/ModelTC/LightX2V.git` (main HEAD), newest `TRTLLM_INSTALL_SPEC`. Do not silently inherit an old default pin for a fresh run — that benchmarks stale competitors against a current sglang and is unfair.

**Compile policy (no-precision-loss best perf).** The default goal is each framework's best *lossless* performance, so compile is ON: run with `DIFFUSION_BENCH_DISABLE_TORCH_COMPILE=0`. In that mode the harness does not set `TORCH_COMPILE_DISABLE`, omits vLLM-Omni's `--enforce-eager --compilation-config '{"mode":0}'`, and defaults LightX2V `use_compile=true` (a profile's `lightx2v_config.use_compile=false` still opts a specific model out if its compile path breaks). LightX2V reads only `use_compile`: until 2026-09-29 the harness wrote `compile`, so every LightX2V cell before then ran eager. **sglang is the exception and runs compile-OFF** (user directive 2026-08-25, since reaffirmed by measurement): its explicitly-fused kernels now match or beat compiler fusion, so every selected sglang profile carries `--enable-torch-compile false` and `scripts/build_benchmark_config.py` lints for it. Measured on H200 for qwen_image_2512_t2i_1024, ABAB x3, 3/3 consistent: compile-on is **37.7% slower** (eager 4.904/4.954/4.762s vs compile 6.812/6.654/6.755s). A model where compile actually wins needs a `policy_exception` with dated evidence. The competitors still run compile-on -- `DIFFUSION_BENCH_DISABLE_TORCH_COMPILE=0` only gates vLLM's `--enforce-eager` and LightX2V's compile flag, never sglang's serve_args. Compile/warmup cost is paid during warmup and excluded from measured latency. Set `DIFFUSION_BENCH_DISABLE_TORCH_COMPILE=1` only for a deliberately compile-free / eager comparison. SGLang is always launched with `--backend sglang` so it never silently benchmarks the vanilla-diffusers fallback (under `--backend auto` it falls back when `model_index.json` can't resolve — gated FLUX 403s, or `HF_HUB_OFFLINE`).

**trtllm-visual.** Installs `tensorrt-llm==1.3.0rc18` from the NVIDIA PyPI index; override `TRTLLM_INSTALL_SPEC` / `TRTLLM_PIP_EXTRA_INDEX_URL`. VisualGen (the `/v1/images/generations` path + `get_is_diffusion_model` auto-detect in `trtllm-serve`) exists **only in the 1.3.0 release candidates** — 1.2.x stable serves FLUX through the LLM engine and fails. Multi-GPU (CFG/Ulysses) is set via a `--extra_visual_gen_options` YAML, not `--tp_size`.

**LightX2V.** Pinned to the latest tracked upstream commit with LTX-2/2.3 runner support (`LIGHTX2V_INSTALL_SPEC`). **Does NOT pin transformers** (`LIGHTX2V_TRANSFORMERS_INSTALL_SPEC` is unset by default), then restores `safetensors>=0.8.0rc0`. The old `transformers<5` pin (added 2026-05-13 for an LTX model-resolution problem) silently broke flux2: transformers 4.x caps `huggingface_hub<1.0`, diffusers 0.40 requires `hub>=1.23`, so every `diffusers.pipelines.*` import raised ImportError -- and LightX2V's flux2 scheduler imports `compute_empirical_mu` / `retrieve_timesteps` / `FlowMatchEulerDiscreteScheduler` in ONE try block, so the two pipeline imports failing set the scheduler to `None` too and the server died at `NoneType.from_pretrained`, four frames from the cause. **Watch for this shape generally**: a multi-import `try/except ImportError` turns one unsatisfiable dependency into several unrelated `None`s. LightX2V pins neither transformers nor diffusers, so a harness-side pin also violates latest-vs-latest. Verified on transformers 5.17 / diffusers 0.40 / hub 1.31: flux2's scheduler resolves and all 39 runner modules import (ltx2 and wan included). H200 profiles use FA3/FlashInfer: the installer rebuilds flash-attn from source (~70 units x 4 archs; MAX_JOBS now scales to the host -- a flat 8 cost 25 min on a 240-core box, and flash-attn's setup.py picks archs from the CUDA version, so `TORCH_CUDA_ARCH_LIST` does not narrow it) then installs an FA3 artifact from the kernels repo. **The FA3 subdir is derived from the installed torch/CUDA, not pinned** -- the old hardcoded `torch28-cxx11-cu128` copied fine onto a torch 2.11+cu130 box and then died as `libcudart.so.12: cannot open shared object file`, several steps away from the cause. `LIGHTX2V_FA3_HF_SUBDIR` still pins a historical artifact; `LIGHTX2V_FLASH_ATTN3_INSTALL_SPEC` switches to a source build; also installs `sageattention` (for `sage_attn2` configs) and `hf-xet`. Single-file LTX checkpoints (LTX-2.3) get transformer metadata projected from the safetensors header into the generated config. Report LTX-2.3 LightX2V on the same 2-GPU budget as SGLang; H100 LTX profiles are hardware-specific.

**Reuse / cache.** `SGLANG_DIFFUSION_SKIP_FRAMEWORK_INSTALL=1` reuses an already-installed isolated venv. `DIFFUSION_BENCH_HF_CACHE_DIR` or `HF_HOME` redirects the HuggingFace cache when the default filesystem is small; fixed run scripts default to `/root/diffusion-bench-hf-cache/hub`. On the rx bench boxes the cache is `/cluster-storage/models` and **both** `HF_HOME` and `HUGGINGFACE_HUB_CACHE` point at it — set both, or you address `…/models/hub` instead, a different cache that can hold orphan blobs with an empty `snapshots/` and read as "nothing is cached" when hundreds of GB are. Probing it with `HF_HUB_OFFLINE=1` lies in the same direction (`IncompleteSnapshotError` for repos that resolve instantly online), so check by just downloading. On some clusters (b200-verda-k8s) that cache is **read-only and its `snapshots/` are empty** while the blobs are there -- pointing HF at it directly fails with `Could not cache non-existence of file ... Read-only` and then `Failed to download or parse model_index.json`, which reads as "nothing is cached". It is not: give HF a WRITABLE `HF_HOME`/`HF_HUB_CACHE` (e.g. `/scratch/hf`) and it materialises the snapshot there, symlinked to the shared blobs -- `du -sh` on the new dir shows kilobytes while `du -shL` shows the full 118 GB. Do that before concluding you must re-download hundreds of GB. `/cluster-storage/models/token` is a **shared** account's token — never overwrite it; supply your own through `HF_TOKEN` or the runner's `DBF_HF_TOKEN_FILE`. The gated repos (`FLUX.1-dev`, `FLUX.2-dev`, `flux-3-image-klein-base`, `ideogram-4-fp8`, `LTX-2.5-Diffusers`) need a token whose account accepted those licences, or sglang aborts at startup with `Could not get model info` (a 403 on `model_index.json`, not an sglang bug).

**Run-script env vars (targeted reruns).** `DIFFUSION_BENCH_SGLANG_EXTRA_SERVE_ARGS`; throughput: `THROUGHPUT_FRAMEWORKS`, `THROUGHPUT_CASES` / `THROUGHPUT_IMAGE_CASES` / `THROUGHPUT_VIDEO_CASES`, `IMAGE_NUM_REQUESTS` / `IMAGE_MAX_CONCURRENCY` / `VIDEO_NUM_REQUESTS` / `VIDEO_MAX_CONCURRENCY`; single-request: `SINGLE_E2E_FRAMEWORKS`, `SINGLE_E2E_CASES`, `SINGLE_E2E_SGLANG_PROFILE`; Wan video sweep: `SGLANG_VIDEO_REFRESH_PROFILE`, `RUN_SGLANG` / `RUN_VLLM_OMNI` / `RUN_LIGHTX2V`.

**Reproduction-script index.** `run_h200_single_e2e_*.sh` / `run_h200_throughput_*.sh` (+ `_common_` for the 3-framework suite), `run_h200_ltx_lightx2v_*` / `run_h100_ltx_lightx2v_*`, `run_h200_wan_vllm_omni_*`, `run_h200_video_parallelism_refresh_*`, `run_h200_cosmos3_*` (+ `probe_h200_cosmos3_*` profile probes), `run_trtllm_visual_h200.md` (runbook), `generate_h200_report_artifacts.sh`. Use `scripts/summarize_result_jsons.py runs/*.json` for a compact latency/failure table. **Moving files off a devbox:** `scripts/rxpull.sh <box> <remote> <dest>` (ssh via `rx devbox ssh-config`, per-file md5 against a manifest built on the box, empty/missing source = hard failure). Do not chunk base64 through `rx devbox run` — it produced an empty file twice and its salvage reported success on 0 bytes. `scripts/rxrun.sh` holds the tested transport-error retry predicate.
