<!-- Archived: the campaign was PROMOTED into blocks 0012 / 0011 / 0001 at r437 (PR #436), so the wip/ copy is
     gone.  Taken: parts 1a + 2 + 3 (the conv fold's replay CONCAT form, x as a row view of a merged qkv+z
     projection, and the batched pending-input gathers).  Dropped at promotion: part 1b, the beta-sigmoid fold's
     second-reader relaxation -- `ggml_node_get_use_count` reads 1 for that sigmoid on this tree (the pending
     store's VIEW does not raise it), so the existing `uses == 1` fold already fires in the keep ubatch, and on
     qwen4exp the pre-sigmoid beta is a non-contiguous row view of the merged gate/beta projection, which the
     fold's own pre-check rejects in every band.  The patch file here is the submission cut against r434 and is
     kept as the record, not as an applicable artifact.  The delivery's own numbers, the drop's evidence and the
     gate record are `WORKLOG.md` 261205.008, `INVARIANTS.md` r437 and `DIAGNOSTIC.md` §44. -->

# wip/gdn-replay-decode-r434: cuda -- GDN rs_replay decode: the direct conv and the beta-sigmoid fold take the replay graph, the direct conv over a merged qkv + z projection, the pending-input gathers in one launch (bit-identical)

Thank you for merging #402 and #429, and for bringing upstream's replay engine into r417. That engine (your note in `llama-context.cpp` measures 4.5x less recurrent state than the snapshot engine it replaced) is what this patch builds on: two of our GDN decode fusions stopped matching on the replay graph after r417, and this brings them back.

This is one patch on stock r434 (`4e8c7a6b4`, tree `8e669436875a`, the `release.json` tree). It applies alone, and together with our Qwen4 decode PR (#437) in either order (`logs/apply-check.log`). Nothing is urgent on our side; we run it in our own build in the meantime.

**What we saw.** On r434, a Qwen4-35B-A3B decode step runs the GDN conv of each of its 30 GDN layers unfused: CONCAT, SSM_CONV, the q/k norm pair and the beta sigmoid as separate launches. The pending k / v / gate-beta rows are three more `k_get_rows_float` launches per layer.

There are two reasons:
- the replay graph builds the conv window as `CONT(TRANSPOSE(GET_ROWS(history, rep_cols)))` and gives the beta sigmoid a second reader (the pending-row store), so the direct conv and the sigmoid fold decline;
- Qwen4-35B-A3B merges the qkv and z projections, so the conv input is a row view of a wider GEMV output, and `gdn_conv_check` reads the view's root and declines on its width.

**The patch** (6 files, +214/-16) has three parts:

1. **The replay form.**
   - `gdn_conv_check` also accepts a CONCAT followed directly by its SSM_CONV. The CONCAT must have no other reader and must not be an output. The CONCAT branch then runs the direct conv itself.
   - On a replay op, `gated_delta_net` fuses a beta sigmoid with a second reader when that reader is the view of the beta store CPY that the cache fusion already folds into the kernel. The kernel stores the post-sigmoid beta, as the CPY would.
   - `GGML_CUDA_GDN_CONV_REPLAY=0` and `GGML_CUDA_FUSE_GDN_BETA_SIGMOID_KEEP=0` turn these off.
2. **x as a row view.** The direct conv takes x as the transposed tensor itself: a whole tensor, or a row view at offset 0 of an F32 root.
   - `gdn_conv_direct_kernel` and `gdn_concat_tail` read x with its row stride.
   - The allocator dep holds the root (`x_root`) until the conv output is written.
   - This part acts in every GDN layer of a merged-qkvz model: plain decode, verify and prefill.
3. **The pending-input gathers.** Up to four consecutive F32 GET_ROWS that share one index tensor run as one kernel, `k_get_rows_batch_f32`. It is the same plain F32 copy as `k_get_rows_float`.
   - It declines:
     - when a member is one the graph loop would defer as a GDN gather;
     - when a destination overlaps any member's source or the ids;
     - when anything but views, no-ops or empty nodes sits between members.
   - The graph loop now publishes its gather-deferral state on the context, so the matcher asks the same question for a later member. That is the one new context field, `gdn_gather_index_cur`, plus its mode.
   - `GGML_CUDA_FUSE_GET_ROWS_BATCH=0` turns it off. `GGML_CUDA_FUSE_TRACE=1` prints a census line.

**Exactness.** All three parts keep the arithmetic and its order, and every greedy comparison below is byte-identical.
- **Greedy replies, gfx1100, stock r434 vs r434 + patch** (`logs/gfx1100-r434.log`). All byte-identical, 0 GPU faults:

  | model | 2K prompt | 30K prompt | short prompt |
  |---|---|---|---|
  | Qwen4-35B-A3B UD-Q4_K_XL | `722b0a7ca2ea` | `27ee898233f1` | `1029b9bceaff` (plain, and MTP-2 with acceptance 141/226) |
  | Qwen4-35B-A3B Q4_K_M | `939eb8834e0d` | `d000f65572ef` | `ca95ad2ccbbf` |
  | Qwen3.8-27B MXFP4 | `a995e5f9cebd` | `8d17de7434f3` | |
- **Census (Qwen4 UD server, MTP-2, one 256-token reply, rocprofv3).**

  | kernel | stock | patch |
  |---|---|---|
  | `ssm_conv_f32` | 3510 | 1 |
  | `gdn_conv_direct_kernel` | 0 | 3336 plain + 173 with the norm fold |
  | `k_get_rows_float` | 19040 | 8458 |
  | `k_get_rows_batch_f32` | 0 | 3566 |
  | all launches | 199,593 | 188,895 (-5.4 %) |
- **Greedy replies, R9700** (2 x R9700, `-sm tensor`, stock r434 vs the patch; `logs/r9700-r434.log`). All byte-identical, 0 GPU faults:
  - Qwen4-35B-A3B Q4_K_M, `llama-cli`: short `d72f1e67e3a1` and ~22K `e1c004899882`, each with and without MTP;
  - the same model under `llama-server` with MTP-3: short `51f8f0ab29f7` (acceptance 232/497), 512-token decode `97e3a173925c`, 3K prompt `9c135e8dbcd2`, 47K prompt `8adb718a4cfd`;
  - Flash-Next GSQ IQ3_S in your pool config (`--n-cpu-moe 47 -lme 47 --load-mode dio --lazy-mode auto`, MTP-3): short `c74123bcb468` (257/423), 512-token decode `c59812e33b68`, 4.4K prompt `a348a8256beb`.

**Results.** RX 7900 XTX (gfx1100), stock r434 vs r434 + patch, `llama-bench -fa 1 -r 5`, warm-up then alternating arms, CPU below 45 C at the start (`logs/gfx1100-r434.log`):

| tg128 | stock r434 | + patch |
|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_XL | 111.41 / 112.94 / 113.24 = 112.53 | 116.43 / 117.64 / 117.93 = 117.33 (**+4.3 %**) |
| Qwen4-35B-A3B Q4_K_M | 97.72 / 99.01 / 99.49 = 98.74 | 101.61 / 102.51 / 102.69 = 102.27 (**+3.6 %**) |

- Launches per decode token (UD, tg32): 981 -> 890. Kernel time: 6.56 -> 6.37 ms per token.
- Server decode, UD, one 256-token reply, 2 alternating rounds:
  - plain 122.7 / 122.6 -> 128.1 / 128.2 t/s (+4.5 %);
  - MTP-2 144.3 / 150.8 -> 149.0 / 152.7 t/s (+2.2 %, noisy).

2 x R9700 (gfx1201, `-sm tensor`), stock r434 vs the patch, one run per arm (`logs/r9700-r434.log`):

| decode, t/s | stock r434 | + patch |
|---|---|---|
| Qwen4 Q4_K_M `llama-bench` tg128 | 101.72 ± 1.74 | 104.59 ± 1.69 (+2.8 %) |
| Qwen4 Q4_K_M `llama-cli`, short / ~22K | 102.2 / 95.4 | 107.1 / 99.0 (+4.8 % / +3.8 %) |
| Qwen4 Q4_K_M `llama-cli` MTP-3, short / ~22K | 131.9 / 130.5 | 137.7 / 134.8 (+4.4 % / +3.3 %) |
| Qwen4 Q4_K_M server MTP-3, 512 tokens | 186.8 | 196.8 (+5.4 %) |
| Flash-Next IQ3_S server MTP-3, 512 tokens | 116.2 | 118.9 (+2.3 %) |

- We ran Flash-Next in your pool config with IQ3_S, because our usual IQ4_XS doesn't fit the pinned pool there.
- Prefill (Flash-Next IQ3_S, 4.4K-token prompts, two runs per arm in alternating order, `logs/r9700-r434-prefill.log`): 2136 -> 2206 t/s (+3.3 %), above stock in both orders.

The per-part numbers in the commit message (Flash-Next, 2 x R9700, `-sm tensor`) were measured on our own build, not on stock r434, and are labelled that way.

**Reach.** Part 2 changes which tensor the direct conv reads for every model whose GDN conv input is a view, including prefill, where it already ran (T >= 256). On models without a merged projection, x is the same whole tensor as before. Parts 1 and 3 match only the replay graph's shapes. The kernels are plain ALU code with no arch switch, so the patch is on for every arch; each part has its `=0` switch.

We're glad to rebase onto whatever you're on, to re-run any of this on a build or settings you'd like, or to test any change you make to the patch.

**Logs.**
- `logs/gfx1100-r434.log`: stock r434 vs the patch on the 7900 XTX: greedy hashes, launches per token, tg128 rounds, server decode, and the MTP-2 kernel census.
- `logs/apply-check.log`: the patch applied alone and with the Qwen4 decode PR on stock r434, with the resulting trees.
- `logs/r9700-r434.log` (+ `r9700-pr434ab.sh`) and `logs/r9700-r434-prefill.log` (the prefill order check): the R9700 greedy hashes and decode rates and a first prefill pass for stock r434, this patch and the Qwen4 decode PR.
