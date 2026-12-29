# rdna4-to-rdna3 — backed-up patch artifacts

These are campaign/experimental patches, **not** delivery patches.  They are copied here so the campaign
survives across sessions and machines (the delivery set itself lives in `patches/` and is unchanged).

| file | what | status |
|---|---|---|
| `2026-12-29-q8-indexer-wmma4.diff` | one-line pilot: `lightning-indexer.cu` `k_q8` gate relaxed from RDNA4-only to `RDNA3 \|\| RDNA4` (the gfx11 WMMA4 kernel already has the `block_q8_0` branch) | **measured flat on Qwen4** (README §S2); reverted from `~/llama.cpp`, not a candidate on that evidence; kept as instrument |
| `2026-12-29-q4kw-prefill-optin.patch` | cumulative RDNA4 Q4KW WIP snapshot (Glimmer 30B, `GGML_CUDA_Q4KW=1` opt-in default OFF, RDNA4/gfx12 WMMA) — copied from `wip/q4kw-rdna4-general/patches/` now that Glimmer is in this campaign's scope | **WIP RDNA4-only**; gfx11 port is item `I8`; not in delivery |
| `2026-12-29-qsa3-rdna3-default.diff` | source diff (against the r690 release tree) flipping `GGML_CUDA_QSA3` default ON for RDNA3_0 by removing the `RDNA3_0 && qsa3_env != 1` rejection and keeping `GGML_CUDA_QSA3=0` as the kill switch | **validated on gfx1100/gfx1151, ready to fold** (README §S1); **not yet applied to the delivery patch set** — first action of the next session (fold into block `0012`, numeric row, release flow) |

sha256 of the backed-up files (2026-12-29):

```
284809cd3f004df04a6c630abb71cf11bfc0e090ede67b0a99c37fc8d0c55e55  2026-12-29-q4kw-prefill-optin.patch
74eeff4d7abff36ce8d00f59ac8d515d27ef069db06e7711ebe1c509d05136cc  2026-12-29-q8-indexer-wmma4.diff
d013504c1e00555389026d99fb0a35878e47b9905a4a4a8e3f848d14d862ddcc  2026-12-29-qsa3-rdna3-default.diff
```

When the QSA3 diff is folded into the delivery, its delivery-level patch snapshot and the resulting release
evidence belong here too (with the delivery block patch hashes noted in `patches/README.md` and `WORKLOG.md`).
