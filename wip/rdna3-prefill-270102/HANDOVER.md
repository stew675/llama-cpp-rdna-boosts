# HANDOVER — rdna3-prefill-270102

**Current state (2027-01-02):** docs-only campaign seed.  No code has been changed, no code branch has been
created, no `patches/` artifact, block, `TODO` or release changed.  Delivery repo `main` is at the r745 post-
release record commit (`598e53bf`, release `v20-2836c22f3-r745`, base `2836c22f3`, tree
`41253b24fa0e30aa77cf01f96af8065b3056202e`, tip `f2fc15aaa`).  `~/llama.cpp` is clean on `rdna-boosts` at
`f2fc15aaa`, built at `41253b24`.

**What is settled from the seed investigation:**
* Matched 32K NemoChonk MXFP4 prefill at r745: **gfx1100 (7900 XTX, 24 GiB) ~2,470 t/s vs gfx1201 (R9700)
  ~2,826 t/s** (~14 %), not 2,500 vs 3,750.
* The old ~3,750 R9700 reading was substantially **PCIe5 x16 host-expert streaming bandwidth**; the appled-to-
  apples 24 GiB + PCIe5 x8 RDNA4 result is ~2,850 t/s.  Host staging (`moe_cache_stage_kernel`, ~2.3-2.6 s,
  156,672 MiB host copies at 32K) is ~18 % of the local profile and is worth optimizing independently.
* The remaining ~1.9 s matched kernel gap is spread across several kernels: dense Q8_0 (largest raw ms but much
  of it architectural), sparse attention partial-mask scalar path (issue #719 residual, 1.91x), gfx11 GDN
  KKT/scan (1.86x aggregate), routed MXFP4/tail tiling + `mm_ids` helper, and smaller `fwht_cuda` (6.7x on
  `<64>`), `nc_gdn_tail_prefill` (4.3x), `qsa_indexer` (2.1x).  RDNA3 is already faster on several
  elementwise/memory kernels; do not chase those.
* **Refuted experiment:** porting the PR #722 RDNA4 `mmb_q80_exact_gemm_kernel` branch wholesale to gfx1100
  regressed the kernel 2,840.5 -> 3,043.0 ms (LDS 20,480 -> 38,400 B); it was reverted and `build-rocm` rebuilt
  clean.  Do not retry the grouped-LDS layout on gfx11; test incremental old-layout changes instead.

**Read first (in order):**
1. `AGENTS.md` (policy, verification/`-lv`/device-pin/idle-box rules, WIP and delivery rules).
2. `wip/rdna3-prefill-270102/README.md` (scope, findings summary, rules).
3. `wip/rdna3-prefill-270102/MEASUREMENTS.md` (numbers, commands, profile table, failed experiment, budget).
4. `wip/rdna3-prefill-270102/PLAN.md` (stages 0-7, files, oracles, exit criteria).
5. `wip/rdna4-decode-survey/README.md` for the campaign method/purity style, and
   `archive/work/nemochonk-prefill/MEASUREMENTS.md` / `wip/rdna4-to-rdna3/` for the surrounding NemoChonk
   prefill history (note: those are closed records; do not apply their WIP code).

**First session task:** Stage 0 then Stage 1 in `PLAN.md`:
1. Confirm release/tree state and record hardware/PCIe link (`lspci -vv`) + H2D calibration in `MEASUREMENTS.md`.
2. Freeze gfx1100 NemoChonk MXFP4 text/prefill-logit anchors and rerun the 32K baseline/profile on `fingon`;
   save the kernel summary with `tools/profile_kernel_summary.py`.  Check the remote R9700 box is idle before
   any comparison (a live server or another process changes VRAM arena sizing and PCIe contention).
3. Run the existing-knob/staging sweep (`-ub`, `-ncmoe`, `-lme`, `--bimodal`, `MOE_PREFILL_*`/scheduler flags) and
   a timeline trace to decide whether Stage 6 should target fill bytes or overlap.
4. Begin Stage 2 with the two cheapest exact candidates: `fwht.cuh` DPP-XOR exchange (expected ~180 ms) and
   `nc_gdn_tail_prefill_kernel` row grouping (~170 ms).  For each: branch `wip/rdna3-prefill-270102` in
   `~/llama.cpp`, one commit per measured change, op/KLD/text oracle, 32K profile, and a `patches/` backup under
   `wip/rdna3-prefill-270102/patches/` with base/tip/tree recorded here.  Never apply WIP code to the delivery.

**Useful commands:**

```bash
# baseline prompt rate (gfx1100, cold 32K)
cd ~/llama.cpp
M=/llm/models/NemoChonk/Nano-95B-A7B-Preview/MXFP4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
P=~/llama-cpp-rdna-boosts/archive/work/nemochonk-prefill/prompts/prompt-32768.txt
HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load timeout 300 ./build-rocm/bin/llama-cli \
  -m "$M" -f "$P" -n 1 --single-turn --no-display-prompt \
  -ngl 99 -ncmoe 40 --host-experts pinned -lm dio -fa on \
  -ctk q8_0 -ctv q8_0 -b 8192 -ub 8192 -c 36864 2>&1 | grep "Prompt:"

# profile (use 10.1 rocprofv3 on fingon; 10.2 aborted during the 53GB model load)
HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load timeout 800 \
  /opt/rocm-10.1.0-gfx1100/bin/rocprofv3 --kernel-trace --output-format csv \
  -d ~/.cache/rdna-boosts/profiles/<name> -o trace -- \
  ./build-rocm/bin/llama-cli -m "$M" -f "$P" -n 1 --single-turn --no-display-prompt \
  -ngl 99 -ncmoe 40 --host-experts pinned -lm dio -fa on \
  -ctk q8_0 -ctv q8_0 -b 8192 -ub 8192 -c 36864
python3 ~/llama-cpp-rdna-boosts/wip/rdna3-prefill-270102/tools/profile_kernel_summary.py \
  ~/.cache/rdna-boosts/profiles/<name>/trace_kernel_trace.csv \
  ~/.cache/rdna-boosts/profiles/r745-soar-mxfp4-32k/trace_kernel_trace.csv
```

**Hardware/measurement traps already paid for:**
* `-lv` is per-run: text/hash arms use no `-lv`; `-lv 4` is a separate census run.
* Pin `ROCBLAS_USE_HIPBLASLT=0` for fresh-process text/KLD comparisons; pin `MOE_EXPERT_HEATMAP=load` for MoE
  text/residency reproducibility.  Note that `--host-experts` prints a deprecation warning; runme uses `-lme
  mirror`, the profile baseline uses `--host-experts pinned`, and their staging/residency lines differ.
* Do not put large KLD/profile artifacts under `/tmp` (tmpfs); use `~/.cache/rdna-boosts/`.
* Never run timing arms in parallel; keep `HIP_VISIBLE_DEVICES=0` pinned; one GPU job at a time.
* The RDNA4 runme exports `GGML_CUDA_MMB_I8=1 GGML_CUDA_MMB_I8_MIN_T=1024`; that arm is RDNA4-only.  On gfx1100
  it currently disables exact dense Q8_0/IQ/Q5_0/IQ3_S/k-quant paths (few percent) — isolate it from any A/B,
  and see PLAN Stage 2.5 for the small hygiene fix.
* `llama-cli` cold 32K prompt includes four ubatches; the first chunk is slower and chunk priming depends on
  the sidecar/heatmap and arena state.  Compare same chunk count and same pins, and report both total and
  per-chunk/staging numbers.

**Close-out rule:** when the campaign is finished (or abandoned), report the measured table to the maintainer
first; do not fold any code into `patches/` without approval.  If promoted and shipped, move this whole directory
to `archive/work/rdna3-prefill-270102/` with a `RESOLUTION.md`, remove `wip/rdna3-prefill-270102/` with no stub,
and update `wip/CAMPAIGNS.md` and `WORKLOG.md`.
