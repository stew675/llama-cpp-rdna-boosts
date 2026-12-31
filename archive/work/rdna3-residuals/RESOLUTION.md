# rdna3-residuals — RESOLUTION (closed 2026-12-31, r707 tree)

Campaign seeded 2026-12-30 after the `rdna4-to-rdna3` promotion (`r702`) to clean up the residuals of
that campaign's RDNA3/RDNA3.5 work.  This was a **cleanup/scoping campaign**: nothing here was in
`patches/`, nothing was applied to any `llama.cpp` checkout as a delivered change, and no delivery block,
renumbering, default flip, option, env var or `TODO` row was taken.  Two validated candidates stay as
campaign backups under `patches/` for the maintainer's fold decision; all other items closed with census
evidence or accepted bounds.

## Final status (all items closed / deferred)

| id | disposition | record |
|---|---|---|
| `R1` | **candidate validated, NOT folded** — gfx1151 dense Q4_K/Q6_K hipBLASLt route scoped to RDNA3_5 + `K % 1024 == 512`: Glimmer halo +15.4 %/+14.4 %, Flash-Next +0.6/+1.1 %, Qwen4 neutral; KLD 0.000453/99.055 % PASS (control 0.000000/100.000), text identical, width probe PASS maxdiff 0, `MUL_MAT` 4132/4132. Patch `patches/2026-12-31-r1-kquant-cublas-gfx1151-shape.diff` sha256 `01c0e8f2…` (block `0006`/`0012` fold decision). | `results/r1-kquant-cublas-gfx1151-shape.md` |
| `R2a` | **CLOSED unreachable without graph reorder** — NemoChonk both packs router topk-moe folded T=1/2/4 f32, zero `SHEXP_DOWN` events (shared down not adjacent to router). | `results/r2-moe-reach-residuals.md` |
| `R2b` | **CLOSED, 2-line candidate validated, NOT folded** — gfx1100 MTP draft `blk.48.ffn_down_shexp` Q8_0 T=1 declined `small_m=1`; candidate admits it into co-launch (`0 declined`, `SHEXP_CHECK` 0 mismatches, text `7a8734a9f1a6`), no measurable timing win (host-stream noise). Patch `patches/2026-12-31-r2b-shexp-q8-small-m-co-launch.diff` sha256 `e7176406…`. | `results/r2-moe-reach-residuals.md` |
| `R2c` | **CLOSED unreached/conditional** — gfx1151 Flash-Next co-launch never arms (zero `SHEXP_DOWN` events plain and MTP-3); `nwarps=2` packing remains conditional on a gfx1151 config that arms co-launch; no code. | `results/r2-moe-reach-residuals.md` |
| `R2d` | **CLOSED with census** — cat2 reached on Flash-Next halo (`row_concat_cat2: iq4_xs + q6_K tokens 1`); qkvz Q6_K **now reached on Flash-Next fingon** (`qkvz_reorder ... tokens 2/4`, new vs parent); `glu_q8_1_mark: mmid` still unreached; F32-mix HC write+read fires (`82 fused writes, 82 with read` halo NemoChonk GSQ) vs MXFP4 BF16 mix decline (root-caused). | `results/r2-moe-reach-residuals.md` |
| `R2e` | **CLOSED not justified** — MMB MXFP4 tail/compact/up-act mode bits dead/per parent §5; no new reach. | parent `archive/work/rdna4-to-rdna3/README.md` §5 + `results/r2-moe-reach-residuals.md` |
| `R3a` | **deferred (not ported)** — gfx11 Q5_K/Q6_K Q4KW prefill breadth; scoped evidence only, no new layout-preserving idea/tested win. | `results/r3-q4kw-gfx11-breadth.md` |
| `R3b` | **CLOSED (unreachable)** — routed Q4KW gfx11 reach = 0 lines (dense mul_mat Q4_K only). | `results/r3-q4kw-gfx11-breadth.md` |
| `R3c` | **deferred (not ported)** — gfx1151 `MMQ_FEW` Q4_K `2xint2` half-warp loader gap; needs a gfx11 fragment rewrite, not a one-line port. | `results/r3-q4kw-gfx11-breadth.md` |
| `R3d` | **CLOSED (docs)** — Path A repack retired, Path B live; gfx1100/gfx1151 tile split not separately pursued. | `results/r3-q4kw-gfx11-breadth.md` |
| `R4a` | **CLOSED (not ported)** — `IQ1_M` routed reach 2 tensors of Qwen4 GSQ/XXS only; stock MMQ/MMVQ serves it; value ceiling ~0.1 %. | `results/r4a-iq1m-reach.md` |
| `R4b` | **candidate validated, NOT folded** — gfx1151 routed k-quant exact path declined for `T<1024` (ub512 neutral, ub2048 +1.1..1.2 %, exact/text green, fingon unchanged); block `0016` fold decision. | `results/r4b-routed-q4k-gfx1151-tuning.md` |
| `R5` | **CLOSED parked** — default F32 gfx11 path uses single-pass BF16 chunked kernel; exact hi/lo is RDNA4-WMMA opt-in; `TODO` #507 untouched. | `results/r5-gdn-bf16-parked.md` |
| `R6` | **CLOSED (r707)** — `gate-hc-fusions.sh` BF16-hc pipe census/anchor class fix; `gate-ple-conv.sh` served-device labels, heatmap pin, PLE-only reference; negative arms tested. Finding recorded for maintainer decision: GDN conv decode/norm fold is not bit-identical (KLD 0.000601/98.810 % ub1 Qwen3.5-4B gfx1201; coherent Flash-Next gfx1100 near-tie flip; parent ple-conv anchor was degenerate). | `results/r6-gate-calibration.md` |
| `R7` | **CLOSED** — R7a 2-device gfx1100 d64K accepted hardware bound (one served dGPU); R7c PLE host-gather gfx1100 accepted placement bound (26.8+40.9 GiB > ~57 GiB); R7b harness `harness/baseline-census.sh` + fresh baselines both boxes (all anchors reproduce parent). | `results/r7-verification-gaps.md`, `results/r7b-baselines.md` |
| `R8` | **record work DONE** — stale owed notes annotated in archived parent record; 41/41 patch artifacts sha-verified; no wip stub; only `TODO` #507 referenced (left OPEN pending maintainer). | `results/r8-record-closeout.md` |

## Open maintainer decisions (not resolved here; no delivery edits made)

1. **R1 candidate fold** (block `0006`/`0012`): validated gfx1151 predicate `K % 1024 == 512`, RDNA3_5 only;
   needs maintainer fold go-ahead (and a gfx1100 build as part of fold validation).
2. **R2b candidate fold/drop** (block `0016`/`0012` depending last-touch): exact reach admit, no measured win.
3. **R4b candidate fold** (block `0016`): validated gfx1151 `T<1024` routed k-quant gate.
4. **R6 finding** (block `0012`): GDN conv decode/norm fold non-bit-identical (fix vs record as numeric arm).
5. **R8 / `TODO` #507**: closure/re-scope decision requested from maintainer; TODO left untouched.

## Box / tree state at close

* Both `~/llama.cpp` checkouts (`fingon` gfx1100, `halo` gfx1151) restored to clean r707 tree
  `1174918da9fd52e1664c9b64548d4e37985e3d44` and rebuilt `build-rocm`; all temporary instrumentation reverted.
* `soar` (gfx1201) was not used for this session's campaign arms.
* Raw logs stayed untracked; summaries are in `results/r1-kquant-cublas-gfx1151-shape.md` and
  `results/r2-moe-reach-residuals.md`.
