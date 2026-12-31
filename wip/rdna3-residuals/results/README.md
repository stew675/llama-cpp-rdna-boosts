# rdna3-residuals — results and records

Gate transcripts / timing `.txt` summaries are tracked; raw per-arm `.log` files stay untracked
(in `/tmp` on the box that ran the arm).  Records are named `r<item>-<slug>.md`.

| file | item | what it records |
|---|---|---|
| `r6-gate-calibration.md` | `R6` (CLOSED) | `gate-hc-fusions.sh` BF16-hc pipe-census scope + anchor class split; `gate-ple-conv.sh` served-device labels, `MOE_EXPERT_HEATMAP=load` pin and PLE-only reference (`GGML_CUDA_PLE_CONV_MIN_T=2147483647`); both gates re-run on fingon + halo, Q8_0/FULL-pipe controls on soar, negative arms; new finding: GDN conv decode/norm fold reads KLD 0.000601 / 98.810 % at ub1 (not bit-identical) and is carried by the PLE gate's old shared-switch reference |
| `r6-hcf-fingon.txt`, `r6-hcf-halo.txt` | `R6` | `gate-hc-fusions.sh` PASS on the BF16-hc Flash-Next GSQ-IQ3_XXS (gfx1100 / gfx1151), all 10 arms identical per box, pipe reported/inert, up census `bf16-band320` |
| `r6-hcf-soar.txt` | `R6` | `gate-hc-fusions.sh` PASS on the Q8_0 default model, 3 devices gfx1201, anchors `fusedmixer/local` enforced, pipe `ok (no shape matches: pipe=1, every sub-path 0)` |
| `r6-pleconv-fingon.txt`, `r6-pleconv-halo.txt` | `R6` | `gate-ple-conv.sh` PASS both boxes with `served=1`, arms `0`, coherent text anchors `54048213a8d6` / `626492b2e479` |
| `r8-record-closeout.md` | `R8` (record work DONE; TODO #507 decision pending maintainer) | stale "owed/open" notes annotated in `archive/work/rdna4-to-rdna3/` `README.md`/`ITEMS.md`/`patches/README.md` (I1/I6/I3 gfx1100 Flash-Next arm, I8 repack re-measure + credit/fixtures, I4 write_read_norm, I9 model note); archive-integrity check (41/41 patch files with matching sha256 rows, no `wip/` stub, no unfiled candidate); TODO handle scan (only #507, left OPEN pending maintainer confirmation) |
| `r4a-iq1m-reach.md` | `R4a` (CLOSED, not ported) | GGUF header scan + runtime `MMB_ROUTED_EXACT_CENSUS` on gfx1100+gfx1151: `IQ1_M` is only `blk.1.ffn_{gate,up}_exps` of Qwen4 GSQ-RCO-IQ3_S/XXS (2 of 120 executed routed tensors, 1/40 GLU pairs; 0 in every other pack); stock MMQ/MMVQ serves it (`MUL_MAT_ID type_a=iq1_m` 8/8 on gfx1201/gfx1100/gfx1151), no exact/RDNA4 kernel; value ceiling <= ~0.1 % vs the whole exact path's +2.7..4.8 %; decision: not ported |
