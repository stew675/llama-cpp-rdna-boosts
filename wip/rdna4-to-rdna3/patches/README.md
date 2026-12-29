# rdna4-to-rdna3 — backed-up patch artifacts

These are campaign/experimental patches, **not** delivery patches.  They are copied here so the campaign
survives across sessions and machines (the delivery set itself lives in `patches/` and is unchanged).

| file | what | status |
|---|---|---|
| `2026-12-29-q8-indexer-wmma4.diff` | one-line pilot: `lightning-indexer.cu` `k_q8` gate relaxed from RDNA4-only to `RDNA3 \|\| RDNA4` (the gfx11 WMMA4 kernel already has the `block_q8_0` branch) | **measured flat on Qwen4** (README §S2); reverted from `~/llama.cpp`, not a candidate on that evidence; kept as instrument |
| `2026-12-29-q4kw-prefill-optin.patch` | cumulative RDNA4 Q4KW WIP snapshot (Glimmer 30B, `GGML_CUDA_Q4KW=1` opt-in default OFF, RDNA4/gfx12 WMMA) — copied from `wip/q4kw-rdna4-general/patches/` now that Glimmer is in this campaign's scope | **WIP RDNA4-only**; gfx11 port is item `I8`; not in delivery |
| `2026-12-29-qsa3-hi-lo-prob-experiment.diff` | experimental QSA3 PV probability hi/lo F16 split (second WMMA on `p - f16(p)`) to test whether F16 softmax-weight rounding caused the greedy-text flip | **REFUTED for the text flip** (r691 investigation): op NMSE drops to the VEC floor but greedy text (`01bd36d716b0`) and wikitext KLD (`0.013728 / 94.984 %`) stay effectively unchanged; reverted from `~/llama.cpp`; kept as instrument |
| `2026-12-29-qsa3-rdna3-default-folded.diff` | folded-candidate source delta against r690/r691 `fattn-qsa3.cu` (removes the RDNA3_0 rejection, keeps `GGML_CUDA_QSA3=0`, corrected policy comment) | **local branch candidate only — NOT published**; applies cleanly to both the r690 and r691 trees |
| `2026-12-29-qsa3-rdna3-folded-block-0012.patch` | snapshot of the local candidate block `0012` patch carrying the QSA3 fold (sha256 `91f23ed4...`; same bytes on the r690 and r691 bases) | backup of the folded candidate artifact, not a published patch |
| `2026-12-29-qsa3-rdna3-folded-release.json` | snapshot of the local r692 candidate `release.json` (`v20-96585a55b-r692`, candidate tree `78a5a0f94daa4931600115e300bbd6ac5aed4fea`, derived tip `36f57a32e`, 20 official + 0300) | candidate release evidence backup, not published |
| `2026-12-29-qsa3-rdna3-default.diff` | source diff (against the r690 release tree) flipping `GGML_CUDA_QSA3` default ON for RDNA3_0 by removing the `RDNA3_0 && qsa3_env != 1` rejection and keeping `GGML_CUDA_QSA3=0` as the kill switch | pre-fold historical snapshot; its "identical greedy text" claim did **not** reproduce on the candidate tree (default/on `97 chars sha=01bd36d716b0` vs `=0` `90 chars sha=705847fd24a5`); the family-switch KLD gate is the oracle.  Candidate not promoted; see `2026-12-29-qsa3-rdna3-default-folded.diff` |

sha256 of the backed-up files (2026-12-29):

```
284809cd3f004df04a6c630abb71cf11bfc0e090ede67b0a99c37fc8d0c55e55  2026-12-29-q4kw-prefill-optin.patch
74eeff4d7abff36ce8d00f59ac8d515d27ef069db06e7711ebe1c509d05136cc  2026-12-29-q8-indexer-wmma4.diff
d013504c1e00555389026d99fb0a35878e47b9905a4a4a8e3f848d14d862ddcc  2026-12-29-qsa3-rdna3-default.diff
6079bb70ed5dcecd4f0e1a90d00aa2584a56a7f342b7937c75162c72566d97a9  2026-12-29-qsa3-hi-lo-prob-experiment.diff
1b213c9a754ba59ab43dd37a34bd0cad2aa471ba0a496f28b853729ea37a1577  2026-12-29-qsa3-rdna3-default-folded.diff
91f23ed4078da6f74afe8154a97be2c4802304c7a680c880f696e7431cf22532  2026-12-29-qsa3-rdna3-folded-block-0012.patch
9b193f04d5772021f3e1980deb89db560a94fbef0e2914a72c93fc9327d8f841  2026-12-29-qsa3-rdna3-folded-release.json
```

When the QSA3 diff is folded into the delivery, its delivery-level patch snapshot and the resulting release
evidence belong here too (with the delivery block patch hashes noted in `patches/README.md` and `WORKLOG.md`).
