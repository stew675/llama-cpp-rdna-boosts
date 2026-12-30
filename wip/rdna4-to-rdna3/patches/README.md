# rdna4-to-rdna3 — backed-up patch artifacts

These are campaign/experimental patches, **not** delivery patches.  They are copied here so the campaign
survives across sessions and machines (the delivery set itself lives in `patches/` and is unchanged).

| file | what | status |
|---|---|---|
| `2026-12-29-q8-indexer-wmma4.diff` | one-line pilot: `lightning-indexer.cu` `k_q8` gate relaxed from RDNA4-only to `RDNA3 \|\| RDNA4` (the gfx11 WMMA4 kernel already has the `block_q8_0` branch) | **measured flat on Qwen4** (README §S2); reverted from `~/llama.cpp`, not a candidate on that evidence; kept as instrument |
| `2026-12-29-q4kw-prefill-optin.patch` | cumulative RDNA4 Q4KW WIP snapshot (Glimmer 30B, `GGML_CUDA_Q4KW=1` opt-in default OFF, RDNA4/gfx12 WMMA) — copied from `archive/work/q4kw-rdna4-general/patches/` now that Glimmer is in this campaign's scope | **WIP RDNA4-only**; gfx11 port is item `I8`; not in delivery |
| `2026-12-29-qsa3-hi-lo-prob-experiment.diff` | experimental QSA3 PV probability hi/lo F16 split (second WMMA on `p - f16(p)`) to test whether F16 softmax-weight rounding caused the greedy-text flip | **REFUTED for the text flip** (r691 investigation): op NMSE drops to the VEC floor but greedy text (`01bd36d716b0`) and wikitext KLD (`0.013728 / 94.984 %`) stay effectively unchanged; reverted from `~/llama.cpp`; kept as instrument |
| `2026-12-29-qsa3-rdna3-default-folded.diff` | folded-candidate source delta against r690/r691 `fattn-qsa3.cu` (removes the RDNA3_0 rejection, keeps `GGML_CUDA_QSA3=0`, corrected policy comment) | **folded into block `0012` and SHIPPED in `v20-96585a55b-r692`**; kept as the historical source diff (the release patch `patches/0012-*.patch` is the source of truth) |
| `2026-12-29-qsa3-rdna3-default.diff` | source diff (against the r690 release tree) flipping `GGML_CUDA_QSA3` default ON for RDNA3_0 by removing the `RDNA3_0 && qsa3_env != 1` rejection and keeping `GGML_CUDA_QSA3=0` as the kill switch | pre-fold historical snapshot; its "identical greedy text" claim did **not** reproduce on the candidate tree (default/on `97 chars sha=01bd36d716b0` vs `=0` `90 chars sha=705847fd24a5`); the family-switch KLD gate is the oracle.  Folded into block `0012` as `2026-12-29-qsa3-rdna3-default-folded.diff` and shipped in r692 |
| `2026-12-29-routed-exact-iq-gfx11.diff` | I3 pilot: `mmb.cu` routed-expert exact INT8-WMMA harness gains `IQ3_S`/`IQ3_XXS`/`Q2_0`/`IQ2_S`/`IQ2_XS`/`IQ2_XXS` (`WTYPE 3..8`) with per-type default-ON `GGML_CUDA_MMB_ROUTED_*` kill switches, plus the required pool-LIFO fix in `ggml_cuda_mul_mat_id_mmb_glu` (hoist `mmb_q80_i8_activation` before the plain pool temporaries) | **folded into block `0016` and SHIPPED in `v20-96585a55b-r692`**; kept as the campaign source diff (the release patch `patches/0016-*.patch` is the source of truth); record `../results/r692-routed-exact-iq-gfx11.md` |

sha256 of the backed-up files (2026-12-29; the superseded `qsa3-rdna3-folded-block-0012.patch` / `qsa3-rdna3-folded-release.json` snapshots were removed at the r692 release — the release `patches/` + `release.json` are the source of truth):

```
284809cd3f004df04a6c630abb71cf11bfc0e090ede67b0a99c37fc8d0c55e55  2026-12-29-q4kw-prefill-optin.patch
74eeff4d7abff36ce8d00f59ac8d515d27ef069db06e7711ebe1c509d05136cc  2026-12-29-q8-indexer-wmma4.diff
d013504c1e00555389026d99fb0a35878e47b9905a4a4a8e3f848d14d862ddcc  2026-12-29-qsa3-rdna3-default.diff
6079bb70ed5dcecd4f0e1a90d00aa2584a56a7f342b7937c75162c72566d97a9  2026-12-29-qsa3-hi-lo-prob-experiment.diff
1b213c9a754ba59ab43dd37a34bd0cad2aa471ba0a496f28b853729ea37a1577  2026-12-29-qsa3-rdna3-default-folded.diff
9ce8322f60afe8036133b3c9dd61bc318680c5a4bc6d9f5157e20f578230adcd  2026-12-29-routed-exact-iq-gfx11.diff
```

When the QSA3 diff is folded into the delivery, its delivery-level patch snapshot and the resulting release
evidence belong here too (with the delivery block patch hashes noted in `patches/README.md` and `WORKLOG.md`).
