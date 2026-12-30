# Round 2026-12-04: sglang main and v1.0.0 against vLLM-Omni 0.34.0 and 0.32.0 on the VGX v2 workloads

Status: H200 part measured (three cells: H3 1 and 2 GPUs, Wan2.2 2 GPUs). The 8xH200 and 8xB200 boxes the round was
planned on were never free: no node with 8 idle H200 or B200 GPUs came up from 2026-12-04 19:00 to the time of writing.
So no B200 cell, no 4 or 8 GPU cell and none of the original matrix is measured (marked 未测 / not measured below).

## Scope and fairness

- Box: rx devbox `r1204-h200-2`, 2x NVIDIA H200 143771 MiB, driver 595.71.05, Intel Xeon Platinum 8558P, kernel
  6.8.0-503. Every arm runs alone on the box through `scripts/run_plan_ab.sh` with a fresh server per arm.
- sglang: main `1f4259aa51` (run from a checkout) and PyPI `sglang==1.0.0` (tag `168f85b3a1d8`, a venv of its own),
  torch 2.14.1. The main arms carry one local patch, see "AdaLN memo" below; the result JSONs list it in
  `sglang_runtime.git_modified` (harness `b62ec0c`).
- vLLM-Omni: 0.34.0 (latest, on vllm 0.34.0, torch 2.15.0) with its fastest command per cell, re-derived by a sweep; and
  0.32.0 (VGX's pin) with VGX's command as written (InferenceX `a4f3824`, 2026-12-02).
- Workload: VGX v2 (InferenceX #5309). H3: 1344x768, 124 frames, 49 steps. Wan2.2 T2V A14B: 1280x720, 81 frames,
  16 fps, 40 steps. 20 fixed (prompt, seed) pairs after 1 warmup, timed on the client from submit to the MP4's last byte
  (harness `4c67a87`). Both frameworks encode with libx264 ultrafast, CRF 18. Cross-request caches off on both sides:
  sglang `--disable-conditioning-cache`; vLLM-Omni `OMNI_DIFFUSION_PROMPT_EMBED_CACHE=0`, and for H3
  `{"minimax_h3_adaln_cache": false}`.
- The lead is `vLLM-Omni / sglang - 1`, the median of the 20 per-prompt ratios (same prompt and seed on both sides).
- Precision parity checked: the VAE stays fp32 with an fp16 autocast decode on both sides, the text encoder is bf16 on
  both sides. Two real differences remain in vLLM-Omni's favour and are kept, since both are lossless: its candidates
  encode the MP4 while the VAE decodes (`preencode_mp4`), and it casts the VAE decoder's Linear weights to fp16 once
  where sglang autocasts per tile.

## Results (single request, 20 prompts, p50 seconds)

| cell | sglang main | sglang 1.0.0 | vLLM-Omni 0.34.0 fastest | vLLM-Omni 0.32.0 VGX command | sglang main lead over 0.34 / 0.32 | sglang 1.0.0 lead over 0.34 / 0.32 | main over 1.0.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| H3, 1xH200 | 263.742 | 264.245 | 271.470 (`cand-u1-full`) | 271.974 | 2.93% / 3.13% | 2.75% / 2.93% | 0.20% |
| H3, 2xH200 | 137.118 | 137.207 | 143.892 (`cand-a2`) | 148.797 | 4.88% / 8.53% | 4.73% / 8.45% | 0.07% |
| Wan2.2, 2xH200 | 390.592 | 390.901 | 402.257 (`cand-w2a` + fa3-fwd) | 405.531 (+ fa3-fwd) | 2.98% / 3.84% | 2.87% / 3.75% | 0.11% |
| H3 and Wan2.2, 4 and 8 GPUs, H200 and B200 | 未测 | 未测 | 未测 | 未测 | | | |
| original matrix (B200) | 未测 | 未测 | 未测 | 未测 | | | |

Leads and "main over 1.0.0" are paired medians over the 20 prompts (per-prompt ranges against 0.34: `sglang main` H3 1 GPU 0.6–3.3%, H3 2 GPUs 3.0–5.2%, Wan2.2 2.9–3.7%; `sglang 1.0.0` wins 60/60 paired requests with ranges H3 1 GPU 0.43–3.03%, H3 2 GPUs 2.89–5.20%, Wan2.2 2.76–3.53%). VGX publishes 149.1 s for vLLM-Omni 0.32 on H3 2xH200 (ours 148.797) and 405.96 s on Wan2.2 2xH200 (ours 405.531).

Target (lead >= 5%, ideally >= 10%): no measured cell reaches 5% against vLLM-Omni 0.34; the widest is H3 2xH200 at
4.88%. Against VGX's 0.32 command only H3 2xH200 clears 5% (8.53%). main adds 0.07-0.20% over 1.0.0.

## vLLM-Omni 0.34.0 fastest command per cell (sweep on the first 3 prompts)

| cell | VGX command | candidates | chosen |
|---|---:|---|---|
| H3, 1xH200 | 271.871 | whole-transformer compile + `preencode_mp4` 271.466; cuDNN attention 299.353 | `cand-u1-full` |
| H3, 2xH200 | 149.066 | copy-engine all-to-all (`--ulysses-a2a-permute`) 143.844; the same with cuDNN 158.25; TP2 146.597 | `cand-a2` |
| Wan2.2, 2xH200 | 405.563 (fa3-fwd) | spatial-shard VAE + device postprocess + `preencode_mp4`, static compile 402.649; VGX layout + static compile 405.080; cuDNN attention 454.097 | `cand-w2a` |

Recipe sources: H3 candidates from vllm-omni `2bfa1fa73` (2026-11-21), Wan2.2 from `62ebad2d7` (2026-09-25); profiles in
`configs/benchmark/cases/video/{minimax_h3,wan22}_vgx_v2_{1,2,4,8}gpu.json` (harness `b3699e9`). The copy-engine
all-to-all is what thinned the H3 2-GPU lead: it took vLLM-Omni's step from 2.97 to 2.88 s.

## Cells below 5%: stage split

sglang main with synchronous stage timers (`SGLANG_DIFFUSION_SYNC_STAGE_PROFILING=1`), 3 prompts; vLLM-Omni's denoise
from its progress bar (whole seconds) and its total from `[OmniTiming]`. sglang's default stage timers are asynchronous
and under-report denoise (H3 1 GPU: 254.1-254.3 against 259.45-259.67 synchronous); only synchronous numbers are quoted.

| cell | sglang e2e | sglang denoise (s/step) | decode | text | e2e - stage sum | vLLM-Omni denoise (s/step) | vLLM-Omni total | sglang needs for 5% / 10% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H3, 1xH200 | 263.57-263.79 | 259.45-259.67 (5.30) | 4.02 | 0.04-0.05 | 0.06 | mostly 266 (5.43) | 270.8-271.8 | <= 258.54 (-5.2) / <= 246.79 (-17.0) |
| H3, 2xH200 | 136.98-137.24 | 134.66-134.92 (2.75) | 2.20 | 0.06 | 0.05 | about 141 (2.87) | 143.3-144.2 | <= 137.04 (-0.08) / <= 130.81 (-6.3) |
| Wan2.2, 2xH200 | 389.63-390.87 | 387.23-388.48 (9.71) | 2.28 | 0.07 | 0.04 | 398-402 (about 10.0) | 401.2-405.0 | <= 383.10 (-7.5) / <= 365.69 (-24.9) |

In all three the DiT step carries the gap: the denoise difference against the e2e difference is 6.5-7.5 of 7.7 s
(H3 1 GPU), about 5.8 of 6.8 s (H3 2 GPUs, vLLM-Omni's mean bar 140.55 s) and 9.5-14.8 of 11.7 s (Wan2.2).
vLLM-Omni's progress bar counts whole seconds, so the time outside the loop is resolved only to about 1 s per request.
None of the three cells was under optimization when measured; one optimization task now covers all three (not
started yet), measuring with this harness and the synchronous stage timers.

## Findings

1. **AdaLN memo ignores `--disable-conditioning-cache`.** sglang main's H3 AdaLN memo (#51965, `42b495749d`, not in
   1.0.0) is reused across requests and stays on under the flag. The main arms ran a tree where the flag also turns the
   memo off (`minimax_h3/denoise_loop.py`); main as is, memo on, measured 137.084 against 137.118 (0.02%).
2. **vLLM-Omni on H200 needs fa3-fwd.** The pip install of 0.32.0 and of 0.34.0 dies at warmup with FLASH_ATTN and
   compile (dynamo cannot trace vllm's `_is_fa2_supported`). `fa3-fwd==0.0.3` is the `[dev]` extra of both; with it
   the 0.32.0 VGX command reproduces VGX's number within 0.1%, so VGX's image has it. H3 does not go through that path.
3. **Last round's vLLM-Omni H3 rows had the AdaLN cross-request cache on** (the default in both tags). The standard
   matrix keeps every lossless path on for both frameworks and is unchanged; the VGX cases turn it off on both sides.
4. **The standard Wan2.2 case did not send vLLM-Omni a flow shift**, so it ran 5.0 against sglang's 12.0. It changes
   the video, not the latency; harness `8af4d72` sends 12.0 and boundary 0.875 explicitly.

## Raw data

Committed per-prompt JSONs for all 12 reported arms (20 paired samples each in `metrics.latency_samples_s`):
`reports/round-20261204/raw/` (indexed in `reports/round-20261204/manifest.json`). Full run logs remain untracked in
`results/r1204/` (pulled with md5 checks). Plans: `run_plan_ab.sh` lines per arm
(`<arm> <framework> <case> single_e2e <gpus> <profile> [ENV=VAL ...]`), with `DBF_SGLANG_PYTHONPATH`,
`DBF_SGLANG_VENV` and `DBF_VENV_ROOT` selecting the tree or venv of each arm. `scripts/setup_round_20261204.sh`
rebuilds a box: both sglang versions, the patched main tree (`scripts/patches/sglang_h3_adaln_memo_off.patch`), and
vLLM-Omni 0.34.0 and 0.32.0 with and without fa3-fwd.
