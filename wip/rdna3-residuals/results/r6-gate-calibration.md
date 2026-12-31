# R6 — gate calibration (`gate-hc-fusions.sh`, `gate-ple-conv.sh`) — CLOSED 2026-12-30

All runs on the current release tree **`1174918da9fd52e1664c9b64548d4e37985e3d44`**
(`v20-96585a55b-r707`, derived tip `41c967993`), build `build-rocm` as built on each box.
Raw per-arm logs stay untracked in `/tmp`; the gate transcripts are tracked here as
`r6-*.txt`.

## R6a — `scripts/gate-hc-fusions.sh` BF16-hc pipe census + anchor class

**What was broken (reproduced first on `halo`, r707, Flash-Next GSQ-IQ3_XXS BF16-hc):**
1. the BF16 mixer's `hc up:` INFO line (`hc-mix.cu` 2340/2523) carries no `pipe=`/`kn=`/... fields
   (only the Q8_0/IQ4_NL fused HC_MIX line at 2964 does), so `pipe_fields` read
   `- - - - - -` and the stand-down check `off_set != "0 0 0 0 0 0"` FAILed with
   `GGML_CUDA_HC_MIX_PIPE=0 reads pipe=- - - - - -` on every BF16-hc class;
2. `HC_CLASS=fusedmixer` was keyed for both `Q8_0` and `BF16` `hc_attn_down`, so a BF16-hc file
   inherited the Q8_0 default file's anchors (`2913056a7b48` / `f346d80be400`) and the reference arm
   FAILed as "moved" against an anchor that was never recorded for that class.

**Fix (`scripts/gate-hc-fusions.sh`, tooling only — no delivery patch):**
* the launch-pipelining census is graded only when the `census` line actually carries a `pipe=`
  field (`pipe_decision=1`); on a class with no pipe decision the arm prints
  `reported (mixer bf16: the up-census line has no pipe= fields -- ... only on the Q8_0/IQ4_NL
  fused HC_MIX class)` (or the no-`hc up:`-line form for a chain class) and the `pipe_off` arm is
  checked for field-set identity only (`inert`), never against `0 0 0 0 0 0`;
* the anchor class splits `Q8_0 -> fusedmixer` vs `BF16 -> fusedmixer_bf16`; `fusedmixer_bf16`
  has no built-in rows (the BF16 class measured all 10 arms byte-identical to the chain), the
  selected key is printed (`numeric-arm anchors (fusedmixer_bf16/local): none (...)`) and
  `SOFT_EXPECT=` remains the way to pin another file/state.

**Verification:**
* **fingon (gfx1100), BF16-hc Flash-Next GSQ-IQ3_XXS**, `EXTRA_ARGS='-ngl 99 -fa on -ncmoe 48
  -ot per_layer_token_embd.*=CPU --load-mode dio --lazy-mode on'`, no `SOFT_EXPECT`:
  **PASS** — all 10 arms `444 chars sha=a512ee68c4b3`, `fusedmixer_bf16/local` anchors none,
  up census `[bf16-band320]` / stand-down `[]`, pipe `reported (mixer bf16: ... no pipe= fields)`
  + `pipe_off: inert`, `pipe off text == default`, `hc_gate_mix` mode1 silent / mode2 fires,
  post+rms `279 fused=1` / off silent, GPU faults clean. Transcript `r6-hcf-fingon.txt`.
* **halo (gfx1151), same file**, `EXTRA_ARGS='-ngl 99 -fa on -ot per_layer_token_embd.*=CPU'`:
  **PASS** — all 10 arms `447 chars sha=3f049f67781c`, same censuses, GPU faults clean.
  Transcript `r6-hcf-halo.txt`.
* **soar (gfx1201, 3 devices), Q8_0 class control** (`STEW675-IQ4_NL` default model,
  `HIP_VISIBLE_DEVICES=0,1,2`, cap `EXTRA_ARGS='-ngl 99 -fa on --load-mode dio --lazy-mode on
  --lazy-size 2048 -ncmoe 48 --limit-host-experts mirror --fit off'`): **PASS** — all 10 arms
  `446 chars sha=2913056a7b48`, anchors `fusedmixer/local` enforced, up census
  `[band320-rows-exact]` / `[band320-unfused]`, pipe **`ok (no shape here matches: pipe=1, every
  sub-path 0)`** and `pipe_off: pipe=0 0 0 0 0 0`, shexp fold fires, GPU faults clean. This is
  the unmodified Q8_0 decision path still graded after the scope change. Transcript
  `r6-hcf-soar.txt`.
* **negative test** (anchor enforcement + full pipe decision branch): `Qwen4-35B-A3B-UD-IQ4_XS`
  (merged layout, `Q6_K` up, lowrank 256, 3 devices) with `SOFT_EXPECT="chain_chain=deadbeef0000"`:
  the gate **FAILs only `chain_chain`** (`the REFERENCE arm moved: 462 chars 335a519e01b0,
  anchor deadbeef0000`), every other arm `ok` (`462 335a519e01b0`), up census
  `[lowrank256-rows8]`, and the pipe arm reads **`ok [pipe=1 2 1 256 1 1]`** — so the pipe
  grading still fails a wrong decision on that class and did not go vacuous. (The Qwen4 file's
  class key is `none` because its merged layout has no `blk.0.hc_attn_down.weight`; the injected
  anchor is what exercised the reference check.)

## R6b — `scripts/gate-ple-conv.sh` unserved-iGPU labels + heatmap pin + PLE-only reference

**What was changed (`scripts/gate-ple-conv.sh`, tooling only):**
1. the device-arm enumeration now counts **served** devices from
   `llama-cli --list-devices` with `HIP_VISIBLE_DEVICES`/`ROCR_VISIBLE_DEVICES` unset (the r401
   arch filter drops an unserved card such as fingon's gfx1036 iGPU), with the old
   `/sys/class/drm/card*` count only as a fallback; the header prints `served=N`;
2. `MOE_EXPERT_HEATMAP=load` is exported (fallback only if the caller overrides it) and printed:
   gate-ple-conv does not pin the prior the way the campaign pins do, and a host-expert model with
   an unset heatmap learns/rewrites `<model>.moe-heatmap` at exit — the residency state is an
   input to greedy text (`GREEDY-PURITY.md` §89), so arms in one gate run can disagree for a
   reason unrelated to the PLE fold. Found live on fingon (the 21:36 run created a
   `.moe-heatmap` whose mtime landed on the last arm; the file was removed again to restore the
   box's prior state, and the gate now pins the freeze);
3. the reference arm is now the **PLE-only** off arm
   `GGML_CUDA_PLE_CONV_MIN_T=2147483647` (the fold declines at every T; `ple-conv.cu` only), not
   the shared `GGML_CUDA_DISABLE_CONV_FUSION=1` — see the finding below.

**Why the reference changed (the finding).** With the r707 build, Flash-Next GSQ-IQ3_XXS on
gfx1100 at `-ncmoe 48` (the gate's own shape) reads a coherent 290-char text from the default
arm and the two PLE switch arms (`GGML_CUDA_PLE_CONV_FROM_CONCAT=0`, `GGML_CUDA_PLE_CONV_MIN_T=256`
— both 290/`54048213a8d6`, so the **PLE fold is bit-identical**), while
`GGML_CUDA_DISABLE_CONV_FUSION=1` reads 296/`ed3705f2eae9` and FAILs the old gate. Isolation arms
on the same shape, one env at a time:

| arm | text |
|---|---|
| default | 290 `54048213a8d6` |
| `GGML_CUDA_PLE_CONV_FROM_CONCAT=0` | 290 `54048213a8d6` |
| `GGML_CUDA_PLE_CONV_MIN_T=256` | 290 `54048213a8d6` |
| `GGML_CUDA_DISABLE_CONV_FUSION=1` | 296 `ed3705f2eae9` |
| `GGML_CUDA_FUSE_GDN_CONV_DECODE=0` | 296 `ed3705f2eae9` |
| `GGML_CUDA_FUSE_GDN_CONV_VERIFY=0` | 296 `ed3705f2eae9` |
| `GGML_CUDA_FUSE_GDN_CONV_NORM=0` | 296 `ed3705f2eae9` |
| `GGML_CUDA_DISABLE_GDN_CONV_SNAP=1` | 290 `54048213a8d6` |
| `GGML_CUDA_FUSE_GDN_CONV_GATHER=0` / `_GATE_BETA=0` / `GGML_CUDA_FUSE_GDN_GATE=0` / `_REPLAY=0` | 290 `54048213a8d6` |

So `GGML_CUDA_DISABLE_CONV_FUSION=1` is not a PLE-only reference on a GDN-hybrid model: it also
stands down the GDN conv fold, and the GDN 1-token conv/norm fold (`GGML_CUDA_FUSE_GDN_CONV_NORM`,
which `gdn_conv_decode_ok` requires to take the decode fold) moves this greedy continuation. (The
same model on soar gfx1201 reads `296 ed3705f2eae9` in both arms; Qwen4 GSQ on fingon reads
`308 a4ba1515b39a` in all three arms — it is a near-tie flip specific to that shape/arch.)

**New finding (outside R6, reported to the maintainer, not filed as a TODO):** the GDN conv decode/norm fold is not bit-identical to its chain on a real GDN point. A decode-width
(`--ub 1`, ctx 128, chunks 4) prefill-logit A/B on **Qwen3.5-4B Q8_0, gfx1201**, tree r707,
`--ab "GGML_CUDA_FUSE_GDN_CONV_NORM=0"` (identical result for
`GGML_CUDA_FUSE_GDN_CONV_DECODE=0` and `GGML_CUDA_DISABLE_CONV_FUSION=1`) records
**mean KLD 0.000601 / same-top-p 98.810 %**, PASS only because it is under the gate's absolute
limit (0.005 / 98 %), not 0.000000 / 100.000 %. That is the carrier of the Flash-Next greedy
flip above. Whether the fold is meant to be exact (an arithmetic/contraction bug in the
`gdn-conv.cu` fused q/k norm or conv body) or a documented numeric arm is a maintainer decision;
it needs the block `0012` owner and a `gate-prefill-logits.sh` point at the decode width, not a
gate tweak. Not re-opened or changed here.

**Verification of the corrected gate:**
* **fingon** (served=1, arms `0`), Flash-Next GSQ-IQ3_XXS, `-ncmoe 48 ...`:
  **PASS** — `PLE_CONV_DIRECT C=10240 T=2 H=9 K=4 dil=3 tail_from=2`, `290 chars
  54048213a8d6` ×3 fused + ×3 reference, both r441 switches inert, GPU faults clean.
  Transcript `r6-pleconv-fingon.txt`.
* **halo** (served=1, arms `0`), same file, `-ot per_layer_token_embd.*=CPU`:
  **PASS** — `294 chars 626492b2e479` ×3 + ×3, switches inert, GPU faults clean.
  Transcript `r6-pleconv-halo.txt`.
* **negative test (vacuous-arm refusal)**: `gate-ple-conv.sh` on soar with Qwen3.5-4B Q8_0
  (a model with no PLE conv) FAILs all three served arms with
  `the default arm logged no PLE_CONV_DIRECT -- the conv fold did not fire (vacuous arm)`
  (`RC=1`), and at the same time proves the new enumeration derives the 3-device arms
  (`0,1:tensor`, `0,1,2:tensor`, `0,1,2:layer`, `served=3`) on a 3-card box.

## Notes / records
* No delivery patch, block, `release.json`, env var, CLI option or `TODO` row changed (only
  `scripts/gate-hc-fusions.sh` and `scripts/gate-ple-conv.sh` repo tooling). `scripts/validate-set.sh`
  is not owed for a tooling-only change (the patch set did not move).
* The stale parent-campaign claim `gate-ple-conv.sh` PASS both boxes `a753000294c9` was measured
  on a **degenerate** generation (`3333…`, the 82-char output on the r702 candidate build
  `a44257902` still in `/tmp/tmp.EyqKmX11BT` on fingon) — all arms agreed on a broken output, so
  the pass was vacuous; the r707 anchors are the coherent `54048213a8d6` (fingon) /
  `626492b2e479` (halo) above. Recorded for R8.
