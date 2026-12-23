Thank you for the r595-r600 releases today. They made the rebase easy, since nothing here needed to change.

This series is the Flash-Next half of our verify-step work. Your one-launch router MUL_MAT + topk-moe fold now also takes Flash-Next's layers (512 experts, BF16 router weights, 2-4 verify tokens). On top of that, an opt-in co-launch runs the shared expert's down projection as extra blocks of that same launch. Each change is a separate commit, so you can take, test or defer any of them on its own. All three are bit-identical with their switch on or off.

Three commits on stock r600 (release `v20-6a72ead81-r600`, `rdna-boosts-all.patch` sha256 `86a9927d` on `6a72ead81`, tree `810f2dcd`; applied tree `5a560ebf`). They apply with `git am` in order on a fresh r600 tree.

| | commit | files, +/- | switch |
|---|---|---|---|
| 0001 | the fused router + topk launch pads past the gfx1201 grid stall, and RDNA4 takes it with 256 experts | 2, +34/-9 | `GGML_CUDA_ROUTER_TOPK` (`=0` off, `=2` on regardless of the RDNA4 gate) |
| 0002 | the fold takes 512 experts, BF16 router weights and 2..4 verify token columns on RDNA4 (and F32 <= 256 experts at 2..4 tokens on RDNA3_0) | 4, +203/-78 | `GGML_CUDA_ROUTER_TOPK`, `GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY` |
| 0003 | RDNA4: the shared expert's Q8_0 down projection co-launched with the router + topk launch at the verify width | 8, +932/-592 | `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN=1` (**default off**); `GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1` |

Net diff: 11 files, +1129/-639. Most of 0003's size is a move: `topk_moe_cuda`'s body goes to `topk-moe-body.inc` and its device code to `topk-moe-dev.cuh`, so that the co-launch kernel can run it. The kernel itself does not change.
- 0001: the padding block returns before its logit and the counter, and the finisher test becomes `n_experts - 1`.
- 0002: `mul_mat_vec_f`'s plain dot and multi-warp reduction move into two `__forceinline__` helpers (`ggml_cuda_mmvf_dot`, `ggml_cuda_mmvf_reduce`). `mul_mat_vec_f` itself and the router fold both call them, so the fold computes each logit with the same instructions as the unfused GEMV.
- 0003: blocks `[0, n_experts + pad)` run the router + topk body, and the rest run the down projection's ksplit body with their own block index. Neither half waits for the other. `GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1` (graphs off) reruns both standalone launches after every co-launch and compares every output word.

Each commit message gives the exact conditions and the cases it declines. The speed figures in the messages come from our fork. The numbers below are this series on stock.

**Exactness.** 2 x R9700 (gfx1201), `-sm tensor`, 0 GPU faults in every run (`logs/r9700-r594.log`). Arms: S = stock, B = stock + this series (co-launch off, the default), Bsd = B with `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN=1`, Bchk = Bsd + `GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1` + `GGML_CUDA_DISABLE_GRAPHS=1`. (A / Aoff in the log are the companion NemoChonk verify concat PR.)
- Flash-Next UD-IQ4_XS (2 GPU, `--n-cpu-moe 24`, `GGML_CUDA_SLAB_HEADROOM_MIB=4096`, MTP-3, `-c 65536`, q8_0 KV): short greedy `872c7dcddc44` and a 4.4K-token server decode `0a0622eeede1` in S, B, Bsd and Bchk.
- Check mode: 63,000 co-launches per device, 0 mismatched words in both the down output and the router output, on both devices.
- NemoChonk-Nano UD-Q4_K_XL + MTP-3: `ca65403c7529`, 158/288 in S, B and Bsd. The top-20 log-probabilities hash the same in S and Bsd (`7a970e0ee527` / `4d94e45928f9`). A 30,523-token prompt gives `7aa85de86b81`, 132/366, in S, Bsd and Bchk.
- Qwen4-35B-A3B Q4_K_M, `llama-cli` greedy, short and ~22K-token prompts, plain and MTP-3: `5be79f1bed11` / `8474808ebf1b` in S, B and Bsd.

**Results.** Flash-Next UD-IQ4_XS, same setup. Loads ran in the order S, Bsd, B, Bsd, S.

| Flash-Next UD-IQ4_XS, 2 x R9700 `-sm tensor`, MTP-3 | stock | + series (co-launch off) | + series, `SHEXP_DOWN=1` |
|---|---|---|---|
| server decode, 4.4K-token prompt, 512 tokens | 106.1 / 104.7 | 104.8 | 108.1 / 107.1 (**+2.1 %**) |
| short greedy | 95.8 / 94.1 | 94.3 | 97.6 / 96.0 (**+1.8 %**) |

On Flash-Next the gain comes from the co-launch. With it off, 0001-0002 read flat there. They are what the co-launch builds on, and in our fork 0001 gave Qwen4-35B-A3B and Qwen3.6-35B-A3B tg128 +0.5-2.5 % (numbers in its message). NemoChonk is flat with the series (MTP-3 145.7-146.0 vs 145.7 / 145.9 stock).

**Base.** The runs above used r594 (applied tree `262360a0`); the series has the same added and removed lines on r600. Of the files here, r595-r600 change only `ggml-cuda-try-fuse.cu`, in the MoE gate / up pair (the new prefill L1 hook), which the series does not touch; its hunks there only move. The series builds on r600. We can rerun on r600 if you would like the numbers there.

**Not done.** gfx1100: the RDNA3_0 verify arm in 0002 (F32 router, <= 256 experts) was measured in our fork (+0.6-1.5 % on Qwen4-35B-A3B MTP-2 / MTP-3, numbers in the message), but not rerun on this base. We are happy to run it on our 7900 XTX. NVIDIA: not built or run. If you also take the NemoChonk verify concat PR, this one applies on top of it with plain `git am`. The other order needs `git am -3` (a clean 3-way merge; both orders give the same tree). Happy to rerun anything on a later release, or to reshape it to fit your block layout. No rush on our side.
