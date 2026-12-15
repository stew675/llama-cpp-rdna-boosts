Thank you for shipping the Q6_K short-K mmvq and the Q6_K hc mixer in r514 (#516), and for the CONTRIBUTORS line.

This is a series of eight commits for the MTP verify step of the GDN (gated delta net) layers on the `rs_replay` path, the path Qwen4-35B-A3B and Flash-Next take with `--spec-type draft-mtp`. In each verify step of 2..4 tokens, every GDN layer runs a handful of small launches around the short conv: the transposing CONT (a contiguous copy) of the conv window, the history-row and window gathers, the tail store into the cache row, the gate / beta projection chain and its SIGMOID, the pending-input gathers, and the gated output norm. They are mostly copies, each a few microseconds. The series folds them into the window-form conv launch, your direct conv kernel reading its 3-column input window itself, and folds the norm into the GDN launch's last-CTA finisher, so on Qwen4 each of the 30 GDN layers runs one conv launch per verify step where it ran several.

Eight commits on stock r531 (release v19-8e821c729-r531, `rdna-boosts-all.patch` sha256 `95665a3d` on `8e821c729`, tree `efa0f458`; applied tree `53250d33`). Each commit is written to be bit-identical and has its own switch (default on, `=0` turns it off). The checks below run the whole series; 0004 and 0008 only fire on Flash-Next, which we measure on RDNA4 (last section). 0003-0008 check for RDNA3_0 / RDNA4 themselves. 0001 and 0002 sit under the existing conv fusion: below 256 tokens that fusion runs only on RDNA3_0 and RDNA4, but at 256+ tokens it is not limited to them. 0002 also needs a single token tile (at most 128 tokens), so only 0001 can reach other backends (see the last paragraph).

| | commit | files, +/- | switch |
|---|---|---|---|
| 0001 | the conv reads its window transposed and launches at the CONT | 4, +87/-7 | `GGML_CUDA_GDN_CONV_REPLAY_WIN` |
| 0002 | the window-form launch writes the tail store into the cache row | 6, +171/-18 | `GGML_CUDA_GDN_CONV_REPLAY_TAIL` |
| 0003 | the window-form launch reads its window from the cache row (the two gathers go) | 6, +335/-8 | `GGML_CUDA_GDN_CONV_REPLAY_ROW` |
| 0004 | the window-form launch also runs the F32 gate / beta rows and the beta SIGMOID (separate F32 `ssm_alpha` / `ssm_beta`, Flash-Next) | 6, +421/-2 | `GGML_CUDA_GDN_FRONT_GB` |
| 0005 | the gated output norm fold reaches past the replay stores at the verify width | 3, +53/-3 | `GGML_CUDA_GDN_NG_REPLAY` |
| 0006 | the window-form launch also runs the Q8_0 merged gate / beta rows (Qwen4 UD-Q4_K_XL / UD-IQ4_XS) | 6, +363/-71 | `GGML_CUDA_GDN_FRONT_Q8GB` |
| 0007 | the Q8_0 arm's launch also copies the pending-input gathers | 5, +248/-34 | `GGML_CUDA_GDN_FRONT_Q8GB_ROWS` |
| 0008 | the F32 arm's launch also copies the pending-input gathers | 4, +101/-26 | `GGML_CUDA_GDN_FRONT_GB_ROWS` |

In all, as a net diff: 12 files, +1716/-106 (the per-commit figures overlap, since later commits edit lines earlier ones add). Each commit message gives the exact conditions, the holds it adds in `graph_optimize`, and its decline cases; anything outside them launches as before. `GGML_CUDA_GDN_CONV_REPLAY_ROW_LOG=1` and `GGML_CUDA_GDN_FRONT_GB_LOG=1` print a per-graph census of what folded and the first decline reason.

**One interaction worth flagging.** An earlier version of 0001 in our own tree also launched the window form at a CONT whose layer then went to your prefill wave form (`gdn_conv_norm_wave`, more than 16 tokens on RDNA). That kernel reads the CONT's output, which the window form leaves unwritten, so with MTP on, prompts with ubatches over 16 tokens gave different text. In 0001 here the window form declines wherever `gdn_conv_norm_wave_ok` holds, `gdn_conv_win_decide` (0002) keeps that check, and `gdn_conv_norm_wave` asserts it was not handed a window-form match. Stock r531 never had this, since it needs our patch; the long-prompt check below covers it.

**Exactness.** RX 7900 XTX (gfx1100), three arms (`logs/gfx1100-r531.log`): stock r531; "on", r531 + the series; and "off", the same build with all eight switches at 0. 0 GPU faults in every run.
- `test-logits-width-probe` (2048-token prompt, ubatch 512, widths 1..8) on Unsloth UD-IQ4_XS, Unsloth UD-Q4_K_XL and ggml-org Q4_K_M: `maxdiff_vs_W8=0` on all 48 lines of every arm, and each model's probe output hashes the same in all three arms.
- `llama-server` greedy, 256 tokens, two short prompts ("why the sky is blue", "five uses of a hash table"), plain and MTP-3: the same text in all three arms, and MTP-3 gives the plain text with the same acceptance (UD-IQ4_XS 157/292 and 150/313, UD-Q4_K_XL 160/285 and 152/308).

  | | sky | hash table |
  |---|---|---|
  | UD-IQ4_XS | `8869891f525d` | `138995f7509b` |
  | UD-Q4_K_XL | `43255134aa70` | `06a43e72f075` |
  | Q4_K_M (plain; the ggml-org file has no MTP head) | `1fd5ae17f262` | `1eb7211a5b98` |

- Long prompts with MTP-3, 806 and 816 tokens, 96 tokens out (`logs/gfx1100-r531-long.log`; this is where the wave form runs): identical in all three arms, UD-Q4_K_XL `2835e8c6e1f7` / `be4e9dc3711f`, UD-IQ4_XS `dbfa5222fedd` / `4fa7bc980f3a`.
- A 2,761-token depth prompt, UD-Q4_K_XL MTP-3: identical in all three arms.
- Census (UD-IQ4_XS and UD-Q4_K_XL, MTP-3): every verify graph folds all 30 GDN layers in 0003 and in 0006, and copies all 30 gather batches (0007) in all but one graph shape; one more gather of the same op per graph declines on its shape. The prefill graphs are out of scope and decline.

**Results.** RX 7900 XTX, `llama-server -fa on -np 1 -c 4096`, MTP `--spec-type draft-mtp --spec-draft-n-max 3` with the Unsloth MTP head. Loads alternate stock, on, off, on, stock, on, off, stock; per load 2 warm-up + 4 replies of 256 tokens per prompt for MTP-3, and 1 + 3 for plain decode; CPU clock fixed. Medians of all replies per arm, t/s:

| | stock r531 | + series | + series, switches off |
|---|---|---|---|
| UD-Q4_K_XL MTP-3, sky | 176.1 | 185.5 (**+5.3 %**) | 177.3 |
| UD-Q4_K_XL MTP-3, hash table | 161.5 | 167.9 (**+4.0 %**) | 158.4 |
| UD-IQ4_XS MTP-3, sky | 185.1 | 187.4 (+1.2 %) | 183.9 |
| UD-IQ4_XS MTP-3, hash table | 169.8 | 180.2 (**+6.1 %**) | 169.1 |
| UD-Q4_K_XL plain | 136.8 | 136.0 | 136.1 |
| UD-IQ4_XS plain | 146.9 | 146.2 | 140.8 |

The UD-IQ4_XS sky "on" row varies by load (190-196 on its first load, 186-187 on the next two apart from one 195.3; the stock loads were 182-185). We ran the same check on r527 before r531 came out, with the same identity results and +4.5 / +4.6 % (UD-Q4_K_XL) and +5.0 / +5.4 % (UD-IQ4_XS) on MTP-3 (`logs/gfx1100-r527.log`). Plain decode does not reach the series. The plain rows vary by up to ~4 % between loads (the off arm's 140.8 is one; stock's own eighth load reads 140.0), which we read as load-to-load noise, not an effect of the series.

**RDNA4.** R9700 (gfx1201), the same r531 trees, built with your default cmake flags; `-c 65536`, q8_0 KV, MTP n-max 3, greedy; one load per arm in the order stock, on, on, stock, then off once and plain decode once each. Server decode t/s; the short prompt is a short question with 256 tokens out, the long one a 4.4K-token prompt with 512 out.

Qwen4-35B-A3B UD-IQ4_XS, one R9700 (`logs/r9700-r531-qwen4.log`):

| | stock | + series | off |
|---|---|---|---|
| MTP-3, short prompt | 178.4 / 182.7 | 194.5 / 194.5 (**+7.7 %**) | 182.2 |
| MTP-3, 4.4K-token prompt | 202.7 / 205.6 | 217.9 / 218.3 (**+6.8 %**) | 205.1 |
| plain decode, short / 4.4K | 116.5 / 114.0 | 116.4 / 113.9 | |

Flash-Next UD-IQ4_XS, the only model here that takes the F32 gate / beta arms (0004, 0008). It does not fit one card, so it ran on 2 x R9700 `-sm tensor` with `--n-cpu-moe 24` (`logs/r9700-r531-flashnext.log`):

| | stock | + series | off |
|---|---|---|---|
| MTP-3, short prompt | 96.0 / 95.3 | 97.1 / 98.4 (**+2.2 %**) | 98.6 |
| MTP-3, 4.4K-token prompt | 98.3 / 98.4 | 101.3 / 102.2 (**+3.5 %**) | 100.4 |
| plain decode, short / 4.4K | 68.7 / 66.9 | 68.6 / 67.0 | |

The percentages compare the means of the two loads per arm. On Flash-Next the single off load sits between the two; load-to-load noise there is about 2 %. Every arm gives the same text, for both models and both prompts, with the same draft acceptance (Qwen4 266/398, Flash-Next 272/378). For Qwen4 the two depth prompts (2,761 and 30,297 tokens) are also identical on stock, on and off. 0 GPU faults.

One thing we saw but did not chase, in case it is useful: two other Flash-Next loads with this config gave a different 4.4K-prompt text at about 43 t/s, one a stock load before this run (not in the log) and one the series census load (the last in the log), while the short prompt matched. Since it shows up on stock too, we read it as a per-load difference under `-sm tensor` rather than the series, and left those loads out of the table. We can look into it further if you would like.

Census on Flash-Next (one line per `-sm tensor` split): the F32 window-form launch takes the gate / beta chain in 5,042 split graphs, copying the gather batch in 4,970 of them, and declines as out of scope in 360 (prefill). The row form (0003) folds in the same 5,042 and declines in the rest, mostly where the window gather's readers are not the conv's. That includes the prefill graphs, and we have not broken it down further.

Not done: NVIDIA. 0001 could reach a CUDA build on batches of 256+ tokens through the existing conv fusion; we have not built or run that. Happy to rerun any of this on a later release, or to split the series if you would rather take part of it; there is no rush on our side.
