Thank you for r443, and for taking #437 whole into r441. The merged `ssm_beta_alpha` gate / beta from #437 is what the second patch here builds on.

This is a follow-up for Qwen4-35B-A3B's GDN layers: four launch folds for decode and the MTP verify step, plus one small allocator hold they need. Each patch is bit-identical and has a `=0` switch. They apply in order on stock r443 (release v18-81a22ceb7-r443, `rdna-boosts-all.patch` on `81a22ceb7`, tree `947a2145`; applied tree `8fb2e4b4`). The runs below used tree `27244054`, which differs only in one code comment. Nothing is urgent on our side; we run them in our own build in the meantime.

**0001** (3 files, +31/-3): the GDN direct conv holds x and state until its q / k l2 norm outputs.
- The direct conv kernel can also write the q / k l2 norm pair, but only when those outputs don't overlap x or the conv state, which it is still reading. Both are dead after the CONCAT in graph order, so the allocator may place the norm outputs over them, and then the fold declines depending on the layout.
- `graph_optimize` now keeps x and state alive until the second SCALE of the pair (T < 256 only; a prefill x is large). `gdn_conv_norm_pair` is the structural part of the existing match, shared by the match and the hold.
- 0002 uses it. `GGML_CUDA_GDN_CONV_NORM_HOLD=0` turns it off.

**0002** (6 files, +341/-78): the GDN conv and the merged gate / beta rows in one launch (decode).
- On a decode step the direct conv (with its norm fold) and the merged BF16 gate / beta launch run back to back. Both read inputs that are ready once the qkvz projection has run, and neither reads the other.
- `gdn_conv_gate_beta_kernel` runs both. The first C/256 blocks run the conv body, moved unchanged into `gdn-conv-body.inc`, which `gdn_conv_direct_kernel` now includes. The next 2H blocks compute the gate / beta rows exactly as `mul_mat_vec_f<nv_bfloat16, float, 1, 256, ..., gate_beta>` does: same K loop, butterflies and epilogues.
- The rows are written at the conv, a node or two earlier than in the plain order. `graph_optimize` therefore holds the conv's inputs, its output and the CONCAT until the chain's SIGMOID, and the launch re-checks at run time that the rows don't overlap what the conv reads or writes.
- One token and BF16 gate / beta weights only; Q8_0 (UD-Q4_K_XL) keeps the existing mmvq arm. One launch fewer per GDN layer.
- `GGML_CUDA_FUSE_GDN_CONV_GATE_BETA=0` turns it off. `GGML_CUDA_GDN_EPI_LOG=1` prints one line when it launches.

**0003** (7 files, +376/-52): the GDN output gated norm from the GDN launch's last CTA per head (decode and the draft graph).
- The output gated norm (RMS_NORM per 128-wide head row, MUL by `ssm_norm`, the SIGMOID(z) gate, quantized to Q8_1 for `ssm_out`) is one `unary_gated_q8_1_norm_kernel` launch per GDN layer, right after the GDN kernel.
- Now the GDN kernel's CTAs for one (sequence, head) publish their columns: a fence, a barrier, and a per-head arrival counter that the last CTA resets. The last CTA to arrive computes that head's norm rows with the norm kernel's arithmetic (shared helpers in `gdn-norm-gate.cuh`) and writes the Q8_1 cache entry. The try-fuse arms it at the GDN node and skips the norm / gate nodes when the launch took it.
- Bit-identity needed the reduction input in the norm kernel's exact form, `tid < 128 ? x*x : 0.0f`. A plain `reduce(x*x)` compiles to a different FMA contraction and was 1 ulp off in rare rows.
- S_v 128, one sequence, 1..16 tokens, wave32. The rs_replay verify (keep_rs) form declines. One launch fewer per GDN layer.
- `GGML_CUDA_FUSE_GDN_NG=0` turns it off. `GGML_CUDA_GDN_NG_LOG=1` prints one line the first time each band takes it.

**0004** (2 files, +38/-6): the norm + gate -> Q8_1 kernel takes the merged qkvz z at a verify width.
- At an MTP verify width (T 2..16) the gated norm ran as four launches per GDN layer: `rms_norm_f32`, the SIGMOID, the MUL and `quantize_q8_1`. z is a view of the merged qkvz projection whose token stride is the whole `[q k v z]` row, so the contiguity checks declined.
- The kernel now takes z's token stride; one token reads the same address as before. The matcher accepts that strided z, and a strided-z form of the UNARY + MUL rule applies to this kernel only. Same arithmetic per row. Three launches fewer per GDN layer and verify step.
- `GGML_CUDA_GDN_NORM_GATE_ZSTRIDE=0` turns it off (contiguous z only, as before).

**0005** (1 file, +17/-5): `concat_non_cont` splits a row over several blocks when there are few rows.
- At the MTP verify width, the rs_replay conv tail is a dim-1 concat into [8192, 6]: one 256-thread block per row, so 6 blocks. On gfx1100 that took ~7.4 us per GDN layer.
- With fewer than 256 rows, each row now goes to up to 256 / rows blocks, each taking every nsplit-th 256-element slice: 1.9 us. It is a copy, so bit-identical.
- `GGML_CUDA_CONCAT_SPLIT=0` turns it off (one block per row).

**Exactness.** RX 7900 XTX (gfx1100), stock r443 vs r443 + 0001-0005 (`logs/gfx1100-r443.log`). Everything below is byte-identical, with 0 GPU faults:
- `test-logits-width-probe` (2048-token prompt, ubatch 512, widths 1..8): Qwen4-35B-A3B Q4_K_M `e9273cbe9879`, UD-Q4_K_XL `0d150f0f6f61`.
- `llama-server` greedy, two prompts each:

  | model | sky | hash table |
  |---|---|---|
  | Qwen4-35B-A3B Q4_K_M, plain decode | `ca95ad2ccbbf` | `e5450ca6ade9` |
  | Qwen4-35B-A3B UD-Q4_K_XL, MTP-2 | `1029b9bceaff` (acceptance 141/226) | `11da020b2f8e` (133/241) |
  | Qwen3.6-35B-A3B Q4_K_M, plain decode | `842e94ad16c7` | `3865b0ba1612` |

- With the logs on, the patched build shows 0002 and 0003 firing on Q4_K_M decode, and 0003 on the UD draft graph.

**Results.** RX 7900 XTX, stock r443 vs r443 + 0001-0005, same build config, arms alternating (stock, patched, patched, stock, run twice), CPU clock fixed:

| | stock r443 | + 0001-0005 |
|---|---|---|
| Qwen4 Q4_K_M `llama-bench -fa 1 -r 5` tg128 | 122.5 / 125.8 / 126.0 / 126.3 = 125.2 | 126.8 / 127.8 / 129.6 / 129.6 = 128.5 (**+2.6 %**) |
| Qwen4 UD-Q4_K_XL `llama-server` MTP-2, sky (per-load medians) | 160.6 / 159.5 / 159.2 / 159.7 | 165.5 / 161.4 / 164.5 / 161.5 (**+2.2 %**) |
| Qwen4 UD-Q4_K_XL `llama-server` MTP-2, hash table | 141.5 / 147.2 / 146.0 / 145.6 | 146.4 / 145.9 / 151.6 / 151.2 (**+2.6 %**) |

- Qwen3.6-35B-A3B tg128 was flat within its spread (stock 174-184, patched 161-188 t/s), so we don't claim anything there beyond identical text.
- The per-patch figures in the commit messages were measured on our own build (r435/r441 with our other patches), not on stock r443, and are labelled that way.

2 x R9700 (gfx1201, `-sm tensor`), stock r443 vs r443 + 0001-0005, one run per arm (`logs/r9700-r443.log`). Every hash is identical in both arms, with 0 GPU faults:

| | stock r443 | + 0001-0005 |
|---|---|---|
| Qwen4 Q4_K_M `llama-bench` tg128 | 122.58 ± 1.50 | 126.35 ± 1.38 (**+3.1 %**) |
| Qwen4 Q4_K_M `llama-cli`, short / ~22K (`d72f1e67e3a1` / `e1c004899882`) | 126.2 / 116.2 | 129.9 / 118.0 (+2.9 % / +1.5 %) |
| Qwen4 Q4_K_M `llama-cli` MTP-3, short / ~22K (same hashes) | 160.2 / 155.0 | 165.0 / 158.4 (+3.0 % / +2.2 %) |
| Qwen4 Q4_K_M server MTP-3, 512 tokens (`97e3a173925c`) | 224.5 | 233.8 (+4.1 %) |
| Flash-Next GSQ IQ3_S server MTP-3 in your pool config, 512 tokens (`c59812e33b68`) | 118.5 | 119.6 (flat, within one run's spread) |

- Also identical on the R9700: Qwen4 server MTP-3 short `51f8f0ab29f7` (acceptance 232/497 in both arms), 3K prompt `9c135e8dbcd2`, 47K prompt `8adb718a4cfd`; Flash-Next short `c74123bcb468` (257/423) and 4.4K prompt `a348a8256beb` (decode 108.2 -> 107.8, flat).
- These are single runs per arm, so take the R9700 percentages as indicative.

**Defaults.** 0002-0004 only match qwen4exp GDN shapes (merged `ssm_beta_alpha`, the merged qkvz z, S_v 128). 0001 and 0005 are general but only change memory placement or a copy's grid. All keep the arithmetic, so they're on for every arch; we measured gfx1100 and gfx1201. Each has a `=0` switch.

We're glad to rebase onto your next release, to re-run any of this on a build or settings you'd like, or to test any change you make to the patches.

**Logs.**
- `logs/gfx1100-r443.log` (+ `gdnab.sh`): stock r443 vs 0001-0005 on the 7900 XTX: firing lines, width probes, greedy hashes, tg128 and server MTP-2 rounds.
- `logs/gfx1100-r443-q36.log` (+ `q36b.sh`): the Qwen3.6 tg128 rounds.
- `logs/r9700-r443.log` (+ `r9700-g443ab.sh`): the R9700 greedy hashes and decode rates for stock r443 and 0001-0005.
