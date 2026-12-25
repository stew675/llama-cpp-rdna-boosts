# PR #646 -- RESOLUTION (integrated, adapted, r638)

Integrated in release `v20-9c6a37dab-r638`, blocks `0004` + `0012` + `0014` + `0016`, not merged as a wip tree.
The contributor's patches apply textually on r630 but needed three adaptations found at review:

1. **Packed mask finite biases** -- the kernel ignored finite F16 mask values; fixed by adding the value as a
   log2-unit score bias.  Pre-fix `test-backend-ops -o FLASH_ATTN_EXT` failed 6 decode cases (`ERR 0.27..0.39`);
   post-fix 7991/7991 with 5 added prefill/derived/multi-stream cases.
2. **Decode key-part width purity** -- the submitted split halved `n_parts` from `K->ne[1]`; the padded KV extent
   boundary moved the partition with query width (`test-logits-width-probe` P=4096 boundary maxdiff 0.2251).
   Fixed at a fixed 96-part stride with only the active prefix launched/combined; width probe PASS.
3. **DFlash-2 matcher graph** -- the submitted matcher expected `CONT`/`RESHAPE` nodes removed by upstream
   #35371 on the r630+ base; rewritten for the direct-view/strided coefficient graph, bit-identical.
   Added KV-staging exclusion and `ggml_cuda_kv_is_windowed` (block 0014).

Record: `WORKLOG.md` 261225.017, `patches/README.md` 261225.017, `INVARIANTS.md` r638, gate 84
`scripts/gate-rdna3-gqa16-attn.sh`, `benchmarks/2026-12-25-pr646-rdna3-gqa16-attn-dflash-conv.md`.
