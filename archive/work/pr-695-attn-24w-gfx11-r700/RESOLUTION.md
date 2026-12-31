# PR #695 resolution -- RDNA3_0 24-wave prefill attention staging (r704, 2026-12-30)

**Outcome:** accepted and integrated into existing block `0016` (`ggml/src/ggml-cuda/fattn-prefill-rdna3.cu` and
`tests/test-backend-ops/attention.cpp`).  No block added, renumbered or retired; no CLI option, `#define`,
environment variable or `TODO` added.  PR #695 (`@briansp2020`, branch `wip/attn-24w-gfx11-r700`) was merged into
`main` for the formal merged-PR acknowledgement, then the submission directory was moved whole here (no stub).

## What the PR proposed

`fattn-prefill-rdna3.cu` was rewritten so a gfx1100 prefill block is **24 waves** (one block per WGP on a
48-WGP card) and stages **three 32-key K/V tiles between two barriers**: each tile is dequantized once for 24
query tokens instead of 8.  The launch maps whole rounds of one 24-token block per WGP, and the remaining
tokens use rest blocks of 8/12/16/24 active waves whose other waves still stage.  Alongside: sub-tiles every
token can see skip mask work, scales/cell positions are loaded ahead of the barriers, the softmax is rearranged
to fewer instructions, and `p3_src` helpers (`expand2`, `p3_opaque`, offset-based loads) are tuned.  The
decode/verify/short-read path (`p3_decode`, `M=1`, `SPLIT`) and the applicability predicate and
`GGML_CUDA_PP_ATTN_RDNA3` / `GGML_CUDA_DEC_ATTN_RDNA3` / `GGML_CUDA_ATTN_RDNA3_IQ4NL` switches are unchanged.
The PR claimed bit-identical output (258/258 attention cases), no VRAM change and a ~4-5 % long-prompt read
improvement on a 7900 XTX (Glimmer 1.5 30B UD-Q4_K_XL, q8_0 KV).

## Independent assessment (ROCm 10.2; gfx1100 `fingon`, gfx1201 `soar`, gfx1151 `halo`)

The claims reproduce and the patch applies cleanly to the r703 tree.

- **Bit-identical.**  Two-tree `llama-perplexity --kl-divergence` against the pre-change r703 build
  (`ROCBLAS_USE_HIPBLASLT=0`, Glimmer 30B UD-Q4_K_XL, q8_0 KV, ctx 2048 chunks 1) reads **0.000000 / 100.000 %**
  at `-ub 192`, `256`, `320`, `448` and `1024` -- covering rest-block codes 8/16/24 (0/2/3), code 12 (1) and
  a whole 24-token round -- and decode/short-read ctx 512 chunks 1 at `-ub 8/16/48` reads **0.000000 / 100.000 %**
  (the ub8 record-mode self-noise is 0.000001 / 100.000 %).  The opt-in `iq4_nl` prefill arm
  (`GGML_CUDA_ATTN_RDNA3_IQ4NL=1`, ctx 2048 chunks 1 ub1024) also reads **0.000000 / 100.000 %**.
  `test-backend-ops -o FLASH_ATTN_EXT` passes **8141/8141** on gfx1100 and **8205/8205** on gfx1201 before the
  added cases; iq4_nl opt-in subset **407/407**.
- **Gate 84 / switches.**  `gate-rdna3-gqa16-attn.sh` PASS on gfx1100 with the final tree (new op-matrix cases
  **8157/8157**), width probe PASS, greedy `b5c2b418ada4`, iq4_nl default inert == `PP_ATTN_RDNA3=0`, opt-in
  width-probe hashes move, kill switches exit 0.  On gfx1151 (`halo`) and gfx1201 (`soar`) gate 84 PASS as
  inert: greedy/conv/iq4_nl hashes unchanged and both kernels compile out (`P3_RDNA3` is RDNA3_0 only).
- **Performance (gfx1100 `fingon`, interleaved `llama-bench`, `-b/-ub 2048`, q8_0 KV, `-r 3`).**
  Pre-change r703 -> patched time/throughput: `-p 2048` at depth 0 / 16K / 49K / 82K
  **1617.6 -> 1607.3 / 1762.7 -> 1720.7 / 1958.9 -> 1893.8 / 2160.8 -> 2061.0 ms**
  (**+0.6 / +2.4 / +3.4 / +4.8 % t/s**); `-p 512` at 82K **+4.2 %**, `-p 256` at 82K **+5.4 %**
  (the PR's table reports -4..-5 % time at depth, same direction; absolute times are lower on r703 than the
  PR's r697 box, so the end-to-end delta is read in the same-session pairs).  Decode throughput unchanged.
- **Scope / findings.**  The 24-wave path is gated by the existing `P3_RDNA3` (`gfx1100/1101/1102/1103`) and
  `GGML_CUDA_PP_ATTN_RDNA3` applicability, with `P3_WGP = 48` as the round size (7900 XTX/W7900); the PR
  discloses gfx1101/gfx1102 are unmeasured and could spill on gfx1102.  Only gfx1100 was validated here, as the
  repo's validated RDNA3_0 device; non-RDNA3_0 arches are inert (compiled out).  The PR's "decode path
  unchanged" is true in dispatch and verified in output (shared helpers changed inside the same arithmetic).
  The submission's logs/README are preserved in this directory.

## Adaptations made during integration

- Clarified the `P3_WGP` comment (fixed 48-block round; smaller cards schedule more rounds).
- Extended `tests/test-backend-ops/attention.cpp` (block `0016`) with prefill dispatch-width cases at
  **192, 320, 448 and 576** tokens (rest codes 8/16/24 plus one whole 24-token round) for packed and derived
  masks on both `q8_0` and `iq4_nl` (+16 op-matrix cases; gate 84's opt-in subset covers iq4_nl); the existing
  256-token (code 12) case stays.
- See `benchmarks/2026-12-30-pr695-attn-24w-gfx11.md` for the full measurement and validation record.
