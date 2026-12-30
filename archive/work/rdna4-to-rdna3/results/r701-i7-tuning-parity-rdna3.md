# r701 — I7 tuning parity on RDNA3_0 / RDNA3_5 (session 10 + wrap-up, COMPLETE experimentally)

Date: 2026-12-30.  Delivery tree base **`v20-96585a55b-r700`** (base `96585a55b`, tree
`f2f159bce894043d547a86c224d77160bc9eef59`, derived tip `d3d092784`, 20 official + `0300` = 21
default blocks, 0 optional).  `fingon` = gfx1100 (RX 7900 XTX), `halo` = gfx1151 (Radeon 8060S),
ROCm 10.2.  **Experimental only:** nothing was folded into delivery `patches/`, `release.json`,
`WORKLOG.md`, `TODO.md`, tags, the fork branch or containers; no block/option/TODO was created.  The
only new env is the maintainer-approved campaign kill switch `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB`
(default ON; `=0` off), wired into the campaign patch below and NOT into the delivery.  Both boxes
are restored to clean r700 and rebuilt.

## Rebase and r700 re-anchoring

* Rebased the campaign branch onto `origin/main` r700 (`6bfdaaa8`; campaign tip after rebase
  `dcbe0a9a`) and pushed `origin rdna4-to-rdna3`.  Conflicts resolved keeping main's corrected I8
  notes (Path B current / retired Path A / PR #690 declined) and new `wip/CAMPAIGNS.md` rows plus
  sessions 7/8/9 progress.  No delivery artifact moved.
* **Later r701 rebase:** after `v20-96585a55b-r701` was published (`origin/main` `865654e1`, tree
  `7ed5b6cbe27d723fe8076ea728c25735cc11c617`, derived tip `4331694f2`), the campaign branch was
  rebased onto r701 with no conflicts (the former r700 session-9 anchor `dcbe0a9a` became
  `9a084159`).  All active campaign patches (`I2`, `I6`, `I7`, `I9`) pass `git apply --check` on
  the r701 tree; the validation evidence below remains from the r700 tree it measured.  Both
  `~/llama.cpp` checkouts are synced to r701 source (`4331694f2`).
* The experimental backups still apply to the r700 tree (`git apply --check` OK):
  `2026-12-30-i2-qsa-indexer-rdna3.diff`, `2026-12-30-i6-moe-plumbing-rdna3.diff`,
  `2026-12-30-i9-mmvf-vb-gfx11.diff`; no rebase needed.
* Both `~/llama.cpp` checkouts synced to r700 `d3d092784` (tree
  `f2f159bce894043d547a86c224d77160bc9eef59`), built cleanly; `check-shlib-symbols.sh` 16/16 both;
  `check-gpu-faults.sh` clean both.
* Greedy anchors re-captured on r700 (`prompts/prose-rdna-boosts.txt -n 16 --seed 42 --temp 0`, no
  `-lv`): fingon Qwen4 GSQ `97 chars sha=01bd36d716b0`, NemoChonk MXFP4/GSQ `86 chars
  sha=03538c6bf922`, Glimmer `65 chars sha=ffae1bf513fd`, Flash-Next `82 chars sha=7a8734a9f1a6`;
  halo Qwen4 GSQ `90 chars sha=705847fd24a5`, NemoChonk MXFP4/GSQ `03538c6bf922`, Glimmer
  `ffae1bf513fd`, Flash-Next `7a8734a9f1a6`.  (Clean r700 halo Nemo GSQ reads `03538c6bf922`; the
  unfurled I2 patch was what moved it to `5c2362c3baa6`.)

## I7 per-sub-item decisions (r700 file/line references re-located)

Line references are the r700 tree (`~/llama.cpp` at `d3d092784`).

### 1. `mmvf.cu` — `mul_mat_vec_f_vb` and the F16 band

* **`mul_mat_vec_f_vb` gfx11 gate:** already measured and refuted in session 9 (bit-identical text,
  halo pp flat / tg128 −0.6 %, unreachable for the eligible Flash-Next HC-up shapes because the
  fused BF16 HC up kernel serves them); instrument `2026-12-30-i9-mmvf-vb-gfx11.diff`.  Closed by
  pointer, not re-run.
* **F16 band `ne11 <= 5` vs RDNA3 `<= 3` (`mmvf.cu:1612-1616`):** **closed — no reach on the
  campaign model set.**  A GGUF tensor-type inventory of the four packs shows no F16 MUL_MAT weight
  at all: Glimmer (Q4_K/F32 only), NemoChonk MXFP4/GSQ (F32/Q8_0/BF16/MXFP4/IQ/k-quants), Qwen4
  GSQ (F32/BF16/Q8_0/k-quants/IQ), Flash-Next GSQ-IQ3_XXS (one F16 tensor only,
  `blk.1.ple_conv1d.weight` [4,10240], an SSM-conv weight, not a MUL_MAT).  The predicate is
  therefore never entered by a dense decode/verify GEMM of any model in scope.  No patch kept.

### 2. `mmvq.cu` / `mmvq.cuh` — RDNA4 per-arch table vs RDNA3

* **`MUL_MAT_ID` batch band (`mmvq.cu:291-337`):** **already tuned/guarded on r700; closed.**  The
  r700 source carries the measured decision: RDNA3_0/RDNA3_5 keep the 8-wide band
  (`mmvq_mmid_max_batch_band(..., floor_band)` with `floor_band = MMVQ_MAX_BATCH_SIZE`), because the
  extended 16-wide band loses on RDNA3_5's routed-compact MMQ path and fails
  `test-backend-ops -o MUL_MAT_ID` (23/929, all n_tokens=16) on RDNA3_0; the existing
  `GGML_CUDA_DISABLE_MMVQ_MOE_BAND` clamps RDNA4 to the same band.  Op matrix re-run on the clean
  r700 build both boxes (see validation below) passes.
* **`cat2` Q6_K mixed row concat (`mmvq.cu:1507-1535`, `:1689-1695`):** **already admitted on
  RDNA3_5; RDNA3_0 blocked by a launch-config constraint; closed.**  r700's `ggml_cuda_mmvq_cat2_ok`
  accepts RDNA4 and RDNA3_5 (`Q4_K/Q5_K/IQ4_XS + Q6_K`), excludes RDNA3_0 because its Q6_K takes
  8 warps while the listed K-quants take 1 (static_assert in `mul_mat_vec_q_ksplit_cat2`).  Reach
  measured on Flash-Next GSQ-IQ3_XXS halo (`GGML_CUDA_GDN_EPI_LOG=1`): `row_concat_cat2: iq4_xs +
  q6_K tokens 1` fires; Qwen4/NemoChonk do not reach it (I4 session-2 reach gap).  Changing RDNA3_0's
  Q6_K table to share 1 warp would regress the dense Q6_K decode anchor; no code change.
* **RDNA4 MMVQ shape tables → gfx11 retune:** one validated win and one refutation.
  * **Validated win (RDNA3_5 verify-width row-block decomposition, `ncols_dst 5..8`, non-Q8_0):**
    `mmvq-rdna-params.cuh` previously applied the multi-row row-block rule only to
    `MMVQ_PARAMETERS_RDNA4`.  Widening it to RDNA3_5 for `ncols_dst >= 5` except `Q8_0`
    (`GGML_TYPE_Q8_0` keeps 1 row; its 2-warp block was flat/slightly worse) plus admitting the
    verify-band `rpb_w` guard in `mmvq.cu:2277-2295` to `MMVQ_PARAMETERS_RDNA3_5` is a large win
    on dense k-quant batched decode at width 8 and neutral at widths 1/4.  Rows are an independent
    row-block decomposition; each row keeps its own dot product/reduction, so the result is
    bit-identical (see validation).  **Maintainer approval (2026-12-30): the kill-switch env name
    `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB`** was approved and is now wired into the patch (approval for
    the env name only, not promotion).  Patch backup:
    [`../patches/2026-12-30-i7-mmvq-rdna35-verify-rpb5-noq8.diff`](../patches/2026-12-30-i7-mmvq-rdna35-verify-rpb5-noq8.diff)
    (updated in place; sha256 `8b8518ce…`, was `1fd7aa7a…` before the env wiring).  **Wiring:**
    default ON keeps the E9c RDNA3_5 multi-row rule for `ncols_dst 5..8`, all types except Q8_0;
    `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB=0` restores the pre-E9c single-row launch for those shapes.
    The pure `constexpr __host__ __device__` `calc_rows_per_block_weight` stays device-safe (no
    `getenv` in device code): `mmvq.cu` adds a host-only helper `calc_rows_per_block_weight_host`
    that forces rows-per-block 1 when the switch is off on `MMVQ_PARAMETERS_RDNA3_5`, used by
    `calc_launch_params`, the Q4_K few-waves `rpb0`, the verify-band `rpb_w` guard, the row-concat
    matcher (`mmvq.cu:4301` / `:4348`) and the final `launch_ksplit` dispatch (which explicitly
    passes template `rows_per_block=1` so the grid and the device kernel agree; the kernel body
    reads that template argument, not the env).  RDNA4/RDNA3_0 behaviour is unchanged.  **Status:
    folded-ready — env exists in the patch and was validated both arms; NOT folded into delivery
    `patches/`, record held for the maintainer's fold decision.**
  * **Refuted (RDNA3_5 single-token `two_rows`):** adding RDNA3_5 to the single-token `two_rows`
    rule at `mmvq.cu:2308-2339` was flat/slightly negative: Qwen4 GSQ `tg1024` 55.36 vs 55.13
    E9c / 56.00 base (run spread; no gain), NemoChonk GSQ 48.24 vs 48.53/48.56 (−0.6 %), NemoChonk
    MXFP4 33.66 vs 34.04/34.03 (−1.1 %), Glimmer 14.09 vs 14.14/14.14 (−0.3 %).  Patch backup:
    `2026-12-30-i7-mmvq-rdna35-two-rows.diff` (sha256 `cada914a…`); not ported.
  * RDNA3_0's existing RDNA4-derived rows (Q4_K/Q5_K/Q6_K/IQ4_XS/Q8_0/IQ3_S/IQ3_XXS/IQ2_S row rules
    and small-M Q8_0/Q6_K short-K rules) come from earlier measured delivery tuning and are left
    untouched; the only new RDNA3_0 row we tested (`hc` Q8_0 narrow, below) regressed.

### 3. `mmq.cu` / `mmq.cuh` — J-selection rows and routes

* **Small-M dense Q8_0 J=128→64 (`mmq.cu:377`, `:719`):** widening the RDNA4 small-M rule to RDNA3
  (`E3`/`E3a`) was flat-to-negative: halo Qwen4 GSQ pp512 ~−0.5..−1.1 %, pp2048 −1.1 %
  (1290 vs 1305 t/s); NemoChonk GSQ/MXFP4 flat.  No win → **closed, not ported**; patch backup
  `2026-12-30-i7-mmq-q8j64-rdna3.diff` (sha256 `743769a0…`).
* **Few-row narrow-tile fallback (`mmq.cu:735`):** widening to RDNA3 (`E3b`) traded models: halo Qwen4
  GSQ pp512/2048 −1.3..−1.4 % (pp2048 1275–1302 vs 1293–1322 t/s), NemoChonk MXFP4 pp2048
  +0.8..1.2 %, NemoChonk GSQ flat; fingon Qwen4 pp512 −1.1 %, pp4096 +2.1 % (single-round noise).
  Mixed/no clean win → **closed, not ported**; patch backup
  `2026-12-30-i7-mmq-narrow-tile-rdna3.diff` (sha256 `f3a689c3…`).
* **Dense k-quant hipBLASLt route `mmq.cu:1153` + `mm.cu:654` BF16 compute type:** widened the
  RDNA4 r483 route predicate to RDNA3 (`E2`).  At `-ub 512` it is inert for dense prompts
  (threshold `ne11 >= 1536`); at `-ub 2048` measured:
  * gfx1100 Glimmer `pp2048` 1181–1188 (route) vs 1278 t/s (off) **−7.4 %**, `pp4096` 1174–1177 vs
    1263–1264 **−7.0 %**; Qwen4 `pp2048` −1.4 %, `pp4096` −1.4 %.
  * gfx1151 Glimmer `pp2048` 540–551 vs 471–474 t/s **+14..16 %**, `pp4096` 521–527 vs 461–464
    **+13..14 %**; Qwen4 GSQ `pp2048` 1406–1418 vs 1429–1443 (−1.0..−1.6 %), `pp4096` 1570–1583 vs
    1600–1612 (−1.7..−2.0 %), and Q4_K-only still −1.5 %; Flash-Next halo +0.5..0.9 %.
  * **Decision: blanket RDNA3 port refuted** (gfx1100 loss everywhere; gfx1151 Qwen4 loss; the
    Glimmer gfx1151 +15 % result is a shape-dependent win but `ggml_cuda_should_use_mmq()` has no
    M/K shape predicate to scope it and the blanket arm is not safe).  Not ported; patch backup
    `2026-12-30-i7-kquant-cublas-rdna3.diff` (sha256 `8a4a12f4…`).  Residual: a shape-scoped
    gfx1151 dense-Q4_K route could be re-evaluated later if a shape predicate is added.
* **`mmvq_extended_rows` excludes RDNA3_0 (`mmq.cu:1275`):** reach probe on the dense-pair matcher
  with a temporary `fprintf` (removed; source reverted) and `llama-batched-bench -npl 16`:
  Qwen4 GSQ and Glimmer produced no dense pair with `M % 128 != 0`; NemoChonk GSQ hit only
  `type=bf16 M=24 T=16` (BF16 is not quantized and never takes the MMQ dense pair).  No quantized
  reach in the campaign set → **closed as unreachable**; no patch kept.

### 4. `gated_delta_net.cu` BF16-qkv / hi-lo chunked

* Default is F32; the gfx11 BF16 chunked file serves the F32-qkv graph, while a BF16-qkv graph on
  gfx11 (`--act-type bf16`) returns from `launch_chunked` and falls back to the sequential GDN
  kernel (correct, no crash).  The exact hi/lo kernel (`gated_delta_net_chunked_hilo.cu`) is
  built from gfx12-only WMMA intrinsics (`__builtin_amdgcn_wmma_*_gfx12`) under
  `AMD_WMMA_AVAILABLE && RDNA4` and is opt-in (`GGML_CUDA_GDN_HILO=1`), never the default.
* Measured halo Qwen4 GSQ f32 vs `-at bf16` (2 rounds, q8_0 KV, ub512): pp512 768/841 vs 875/876,
  pp2048 1276/1304 vs 1314/1353, tg128 52.1/56.2 vs 55.7/56.1 t/s — the opt-in BF16 activation
  path is neutral/faster end-to-end on gfx11 despite the GDN sequential fallback.
* **Decision: closed, no port** — default f32 path unaffected, opt-in bf16 path works on RDNA3, and
  a gfx11 hi/lo kernel would need a full gfx11 WMMA fragment rewrite for an opt-in-only path
  (`TODO` #507 tracks cross-arch bf16 validation).  Record: `r701-i7-gdn-acttype-bf16-halo.txt`.

### 5. `hc-mix.cu` — `exact_nw` and `hc_pipe`

* **`hc_pipe` on RDNA3_5 (`hc-mix.cu:2777-2779`):** widening the gate to RDNA3_5 (`E4`) was
  flat/slightly worse: halo Qwen4 GSQ `tg1024` 55.69/56.55 (on) vs 55.76/56.07 (off), pp512
  772/830 vs 830/838; NemoChonk GSQ `tg1024` 48.53/48.56 vs 48.50/48.53, pp512 973/989 vs 980/980.
  **Refuted, not ported.**  Patch backup `2026-12-30-i7-hc-pipe-rdna35.diff` (sha256 `c8e936f5…`).
* **`exact_nw` retune on RDNA3_0 (`hc-mix.cu:2513-2516`, `:2785-2788`):** the defaults replay the
  unfused dense Q8_0 ksplit nwarps (`RDNA4` 1/8, `RDNA3_5` 2, `RDNA3_0` 8); retuning them alone
  would break the chain identity.  Tested the matched policy on RDNA3_0: add the hc `hc_lr`
  256/320 Q8_0 rows to the `small_m` (1-warp) band and set `exact_nw=1` for them (`E5`).  Qwen4
  GSQ fingon `tg1024` 142.8/143.2 vs 145.1/145.5 t/s **−1.5 %**, pp512 flat → **refuted**.
  RDNA3_5 `exact_nw=2` matches its Q8_0 table's measured `nwarps=2`; no separate retune needed.
  Patch backup `2026-12-30-i7-hc-exact-nw-rdna30.diff` (sha256 `6fe2f2a8…`).
* Carry from session 9 (not re-investigated): `gate-hc-fusions.sh`'s pipe census is calibrated for
  the Q8_0/IQ4_NL class (a BF16-hc class like Flash-Next has no `pipe=` field).

### 6. `norm.cu:864` narrow RMS norm — verified closed

* r700 keeps the I4/r696 one-warp narrow `RMS_NORM` default-ON for RDNA3 (`nmx_rms_norm_step6` bit
  7 is driven by `GGML_CUDA_RMS_NORM_NARROW`, default-on; `=0` is the kill switch).  Census on r700:
  Qwen4 GSQ fingon `NEMOCHONK_STEP6_RMS_NORM narrow=110 small_wide=0`, halo `narrow=150
  small_wide=0`; text anchors unchanged.  **Closed, no residual.**

### 7. `gdn-conv-store.cu:94` GDN conv/state direct store — unreachable on r700

* Relaxed the RDNA4 arch gate to RDNA3 as a reach probe (`E6`) and ran Qwen4 GSQ and NemoChonk GSQ
  on both boxes with `GGML_CUDA_CONV_DEBUG=1`.  Only `GDN_CONV_DIRECT C=8192/16896 T=2 ...` printed;
  **no `GDN_CONV_STORE` line on any model/box** (`gdn_store_match_at_concat` declines before launch).
  **Closed as unreachable on r700**, patch backup `2026-12-30-i7-gdn-store-reach-rdna3.diff`
  (sha256 `505a9c61…`, instrument only).

## Validation evidence

* **r700 clean build:** both boxes rc 0; `check-shlib-symbols.sh` 16/16 both; `check-gpu-faults.sh`
  clean both; greedy anchors above.
* **E9c (RDNA3_5 verify row-block win):**
  * `llama-batched-bench -npp 512 -ntg 128 -npl 1,4,8 -r 1`, q8_0 KV, halo, 2 rounds unless noted
    (`r701-i7-e9c-mmvq-rdna35-verify-rpb5-noq8-halo.txt`, `...-flashnext-halo.txt`):
    * Glimmer: `npl=8` TG **65.72/65.67 → 89.16/88.88 t/s (+35 %)**, total 211.7/211.1 →
      255.6/253.8 t/s (+20 %); `npl=4` 51.13/51.12 → 51.24/51.13 (flat); `npl=1` flat.
    * NemoChonk GSQ: `npl=8` TG **160.51/160.42 → 167.29/167.23 t/s (+4.2 %)**, total 478.5/479.6
      → 492.0/491.5 (+2.7 %); `npl=4` flat (127.0 → 127.1).
    * Qwen4 GSQ: `npl=8` TG 177.32/179.89 → 177.47/181.31 (+0.2..0.8 %), `npl=4` flat.
    * NemoChonk MXFP4: `npl=8` 132.1/132.6 → 131.6/131.2 (−0.3..−0.5 %, candidate effectively
      inert on its Q8_0/MXFP4 dense types; within run spread), `npl=4` flat.
    * Flash-Next GSQ-IQ3_XXS (1 round, `-ot per_layer_token_embd.*=CPU`): `npl=8` TG 102.71 →
      103.54 (+0.8 %), total 353.93 → 355.71; `npl=4` flat (81.04 → 81.03).
  * Width purity: `test-logits-width-probe` Glimmer, `P=4096 ub=512 KV=q8_0 RS=0`:
    `width_purity=PASS (worst maxdiff 0)` in both flat and boundary arms
    (`r701-i7-e9c-width-probe-glimmer.txt`).
  * Op matrix: halo `test-backend-ops -o MUL_MAT` **4132/4132 PASS**
    (`r701-i7-e9c-opmatrix-mulmat-halo.txt`).
  * Greedy text candidate vs r700 anchors: Qwen4 halo `705847fd24a5`, NemoChonk GSQ halo
    `03538c6bf922` (`r701-i7-e9c-text-anchors-halo.txt`).
  * MTP four-axis (Protocol A, halo Qwen4 GSQ, `-n 2000`, `--spec-type draft-mtp
    --spec-draft-n-max 3`, q8_0 KV, ub2048, reasoning on for R / off for P/C/K,
    `r701-i7-e9c-mtp4axis-qwen4-halo.txt`): R plain 57.7 / draft 76.1 t/s (acceptance 0.48445);
    P 56.2 / 70.5 (0.46622); C 57.4 / 85.0 (0.58223); K 61.7 / 92.4 (0.65070) — MTP exceeds plain
    on all four axes with healthy acceptance.  Candidate changes only `ncols_dst >= 5`, so the
    default n_max=3 verify band (widths 2..4) is untouched; the `npl=8` batched arm exercises
    width 8.
* **Clean r700 restore op matrix:** `test-backend-ops -o MUL_MAT_ID` on the final clean r700 build:
  **1805/1805 PASS** on both boxes (`r701-i7-opmatrix-mulmatid-{fingon,halo}.txt`); `-o MUL_MAT`
  was covered by the E9c halo run above (4132/4132).  Final clean r700 restore: both `~/llama.cpp`
  checkouts at `d3d092784` tree `f2f159bce894043d547a86c224d77160bc9eef59`, `git status` clean,
  `build-rocm` rebuilt rc 0, `check-shlib-symbols.sh` 16/16 and `check-gpu-faults.sh` clean on both.

## I7 wrap-up — approved env wiring and default/`=0` validation (2026-12-30)

Maintainer approved `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB` (default ON; `=0` off) and the patch was
updated in place (sha256 `8b8518ce94e82e8360ffbe31f9da18c90ba50a4abc4146cd56b57f532df660a4`).
Applied to clean r700 on both boxes, built (`llama-cli llama-bench llama-batched-bench
test-backend-ops test-logits-width-probe`), validated, then both boxes restored to clean r700 and
rebuilt.  Evidence `.txt` files are tracked under `results/` (`r701-i7-e9c-env-rpb-*.txt`); raw
`.log` files stay untracked.

* **halo (gfx1151) `llama-batched-bench -npp 512 -ntg 128 -npl 1,4,8`, q8_0 KV, 2 interleaved
  rounds (default, `=0`, default, `=0`):**
  * Glimmer 1.5 30B Q4_K_XL (`r701-i7-e9c-env-rpb-glimmer-halo.txt`): `npl=8` TG **89.35/89.01**
    default vs **66.10/65.63** `=0` t/s (~+35 % retained; total 256.66/254.22 vs 212.70/211.00);
    `npl=4` 51.27/51.19 vs 51.24/51.13 (flat); `npl=1` 13.96 vs 13.95/13.96 (flat).  `=0`
    restores the pre-E9c baseline exactly.
  * NemoChonk GSQ-RCO-IQ3_S (`...-nemochonk-gsq-halo.txt`): `npl=8` TG **167.47/166.31** default
    vs **160.03/160.32** `=0` (+4.5/+3.7 %; total 492.35/489.60 vs 478.98/478.48); `npl=4`
    127.04/126.25 vs 126.48/126.47 (flat); `npl=1` 46.70/46.56 vs 46.64/46.57 (flat).
* **Width purity (halo, Glimmer P=4096 ub=512 `KV=q8_0 RS=0`,
  `r701-i7-e9c-env-rpb-width-probe-glimmer.txt`):** default and `=0` both
  `width_purity=PASS (worst maxdiff 0)` in flat and boundary arms, with identical W=1..8 and
  boundary hashes (bit-identical, as expected for a row-block decomposition).
* **halo text anchors unchanged, identical in both arms (`prompts/prose-rdna-boosts.txt -n 16
  --seed 42 --temp 0`, no `-lv`):** Qwen4 GSQ `705847fd24a5`, NemoChonk GSQ `03538c6bf922`,
  Glimmer `ffae1bf513fd`, Flash-Next `7a8734a9f1a6`.
* **halo `MUL_MAT` op matrix** (`r701-i7-e9c-env-rpb-opmatrix-mulmat-halo.txt`): **4132/4132
  PASS** on the default arm.
* **fingon (gfx1100) quick check:** build rc 0; Qwen4 GSQ anchor **`01bd36d716b0`** default and
  `=0` (RDNA3_0 behaviour unchanged by the RDNA3_5-only switch).
* **Restore / final checks (both boxes):** `~/llama.cpp` at `d3d092784`, tree
  `f2f159bce894043d547a86c224d77160bc9eef59`, `git status` clean, `build-rocm` rebuilt clean r700;
  `check-shlib-symbols.sh` 16/16 both; `check-gpu-faults.sh` clean both.

## Findings / open questions carried to the maintainer

1. **E9c is folded-ready (NOT folded):** `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB` is now in the patch
   and validated default/`=0` on gfx1151 (plus RDNA3_0 quick check), so the previous env-name
   approval blocker is closed; folding remains the maintainer's decision.  The change is
   bit-identical per row and has passed width probe, op matrix, text and MTP four-axis.
2. **gfx1151 dense-Q4_K hipBLASLt route:** Glimmer `pp2048/4096` +14..16 % at `-ub 2048` while
   Qwen4 loses ~1.5 % and gfx1100 loses ~7 %; a shape-scoped gfx1151 route is a possible future
   follow-up but is not a blanket default-on change.
3. Session-9 gate findings remain as recorded: `gate-hc-fusions.sh` BF16-hc pipe-census/anchors;
   `gate-ple-conv.sh` unserved-iGPU labeling on fingon.
4. `--act-type bf16` on RDNA3 works via sequential GDN fallback; no gfx11 hi/lo kernel exists and
   none was added (opt-in, `TODO` #507).

## Patch backups (sha256)

```
8b8518ce94e82e8360ffbe31f9da18c90ba50a4abc4146cd56b57f532df660a4  2026-12-30-i7-mmvq-rdna35-verify-rpb5-noq8.diff
cada914a43fe6fb402ccbfe055f92a0c550e3b6d5e1ad1ac50a6e89b3df5beff  2026-12-30-i7-mmvq-rdna35-two-rows.diff
8a4a12f45af1d396bd91f1b09d3d5bf9e3ba620da907090ee5c4dbc3a3fc8800  2026-12-30-i7-kquant-cublas-rdna3.diff
c2c52630e396d7db5979ceced22114c52e2b95905b2062183c42294781541ee7  2026-12-30-i7-mmq-smallm-j-rdna3.diff
743769a074e589df8ed0e8a8282946ce73ded46ab2be709eb54405d898101bd0  2026-12-30-i7-mmq-q8j64-rdna3.diff
f3a689c322cb20bb8a7b404633d4108f0d133735d1809f0e762850afc45904da  2026-12-30-i7-mmq-narrow-tile-rdna3.diff
c8e936f5d25a5a565fc4d486317f9abc3800f43e00521540b6362d02332a51fd  2026-12-30-i7-hc-pipe-rdna35.diff
6fe2f2a87661f4f905ecc6fa5f7cee2ac26687e04fa6045cca3584f40c9be60f  2026-12-30-i7-hc-exact-nw-rdna30.diff
505a9c612f6da51e9cf7cf55899ab7b4b6acb0097c6d4a62b88a4e2d1295d9eb  2026-12-30-i7-gdn-store-reach-rdna3.diff
```

Raw timing/KLD/probe `.txt` records are tracked beside this file; raw `.log` files stay untracked.
