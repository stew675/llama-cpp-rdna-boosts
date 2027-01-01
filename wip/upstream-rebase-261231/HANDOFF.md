# HANDOFF — campaign `upstream-rebase-261231`

**Updated 2027-01-01 (HOP-1..HOP-5 done).**  `carry` tip `2fa132693...` (tree `2fa132693d7562f68d0d56d7c64ad1e341dc4470`) on upstream `4943bdb97`.
HOP-1 12 commits, HOP-2 9, HOP-3 30, HOP-4 20, HOP-5 28 carried (98 of 139). Every hop: preserve PASS (0 LOST), all build rc 0, coherence `7e6229b260f6`, KLD 0.000000/100%, FA matrix pass, width probe PASS, shlib OK. Trees recorded at each hop in LEDGER.md.

**Next: HOP-6** (`4943bdb97..f8_b?` ordinals 100-112 = `f9400339c..12994e6f6`) — starts with `f9400339c` **DFly2 native drafting** (15 shared files: common/speculative.cpp, src/llama-context.*, llama-graph.*, llama-model.cpp, common/arg.cpp, src/models/*) — expect a structural stop / ping-pong re-cut there. Union with adaptive MTP; never drop delivery bucketing budget. Then 625.., mtmd Granite Docling, server, SYCL, FA accumulator overflow `12994e6f6`.
Then HOP-7 (ordinals 113-137, mostly jinja/mtmd/metal/vulkan/opencl + DFly2 quantized KV `7d9b57b78`), HOP-8 (138-139: `9965d267d` graph arenas per topology — structural stop likely — and opencl fix).

**Owed / decisions (see LEDGER.md, TODO #513):**
- 8899c4972 upstream MMVQ config refactor not adopted (delivery MMVQ kernel/config/vecdotq authoritative; only API rename adopted).
- 333ab2e26 upstream HIP WMMA mmq-few rewrite not adopted (delivery kernel+quantizer authoritative); owed A/B evaluation, TODO #513.
- 0447d8f3f fusion debug API: core API + backend proc addresses + main fusion_count labels ported; completing the full upstream label set in `ggml-cuda-try-fuse.cu` (for test-fusion CUDA.csv parity) owed, TODO #513.
- No structural re-cut performed yet: the delivery patch set is still the r722 set on `96585a55b`; carry is a union tree. First structural stop expected at HOP-6 `f9400339c` (or HOP-8 `9965d267d`).
