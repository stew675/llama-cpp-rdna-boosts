# PR #590 — DFlash / DFlash2 cumulative-probability draft cut (r598)

Promoted in `v20-6a72ead81-r598` (tree `a84b920ef45063157dc4101fa6fb61a766ae144c`, derived tip `68863f0af`), folded into block `0013` (`common/speculative.cpp`, +62 lines), no new block. Source: PR #590 (`@katalystnord`, resubmission of #575), archived at `archive/work/dflash-cum-cut-r593/`.

## What changed

- `LLAMA_DFLASH_P_CUM` (plain DFlash): stop when the running product of `cur_p->data[0].p` (draft sampler top-k 10, renormalized over those candidates) drops below p.
- `LLAMA_DFLASH2_P_CUM` (DFlash2, greedy drafting only): stop when the running product of the selector argmax softmax over its 16 candidates (`1 / sum_k exp(s_k - s_max)`) drops below p. With probabilistic DFlash2 drafting (`sample`) the cut does not apply and a notice logs once.
- Default `0.3` with `=0` kill switch; **default `0` under a Meta tensor split** (`-sm tensor` / `-sm relaxed-tensor`): a variable draft length re-plans the target Meta graph every step, which cost -15..-25 % on 2/3-GPU Qwen3.8+DFlash2 and -42 % on 3-GPU Qwen3.6+plain DFlash against cut off. An explicit env value still overrides.

## Measurements (final tree, interleaved arms, greedy seed 42)

gfx1201 / ROCm 10.2, 1 GPU unless stated; prompts `code-python`, `code-reasoning-mixed`, `reasoning`, `prose-rdna-boosts`, 512 tokens, `-c 16384 -ctk q8_0 -ctv q8_0`, `-reasoning off`:

| model + drafter | arm | result |
|---|---|---|
| Qwen3.8-27B GSQ-RCO IQ3_S + DFlash2-Q4_K_M `n_max 7` | cut off -> default | text identical to `none` on all 4 prompts; **+5.2 %** mean (off ~97.8, default ~102.9 t/s) |
| Qwen3.6-35B-A3B UD-Q4_K_M + DFlash2-Q8_0 `n_max 7` | cut off -> default | text identical to `none`; **+2.2 %** mean (220.2 -> 225.0 t/s) |
| Qwen3.6-35B-A3B UD-Q4_K_M + plain DFlash-Q8_0 `n_max 7` | cut off -> default | text identical to `none`; **+10.6 %** on mixed prompt (145.3 -> 160.7 t/s) |
| same, `n_max 15` | cut off -> default | **+33 %** mixed prompt (103.4 -> 137.7 t/s); text differs across widths as documented |
| Glimmer-30B UD-Q4_K_XL + dflash-Q4_K_M `n_max 15` | cut off -> default | **+3.9 %** mean (168.1 -> 174.7 t/s) |
| Qwen3.8-27B + DFlash2, 3 GPU `-sm tensor` | default vs off | default is cut off (`0` under Meta split): **102.9 vs 102.5 t/s**; `none == off == default` text |
| Qwen3.6-35B-A3B + plain DFlash, 3 GPU `-sm tensor` | default vs off | **183.0 vs 183.1 t/s**; text identical; `-lv 4` off `graph reallocs 2/2`, pre-adaptation default `48/32` |
| Qwen3.8-27B + DFlash2, 3 GPU `-sm layer` | cut off -> default | **+0.5..+5.6 %** across the four prompts, text identical |
| gfx1100 `fingon`, Qwen3.8 + DFlash2 `n_max 7` | cut off -> default | text identical; **+9.8..10.2 %** |
| gfx1100 `fingon`, Qwen3.6 + plain DFlash | cut off -> default | `n_max 7` **+6.9 %** (`167.1 -> 178.7 t/s`); `n_max 15` **+55 %** (`103.6 -> 161.1 t/s`); n7 text identical |
| gfx1151 `halo`, Glimmer + DFlash2 `n_max 7` | cut off -> default | text identical; **+3.0..3.4 %** (`29.8 -> 30.7 t/s`) |
| gfx1151 `halo`, Qwen3.6 + plain DFlash | cut off -> default | `n_max 7` **+15.6 %**; `n_max 15` **+37.7 %**; Qwen3.6 MoE text moves across draft arms on this box (pre-existing host/width class) |

## Gates on tree `a84b920ef45063157dc4101fa6fb61a766ae144c` (derived tip `68863f0af`)

`validate-set.sh` PASS; whole-set `all` build rc 0; `check-shlib-symbols` 16/16; `check-gen-docs` OK; `check-offline-tests` PASS (4 environment-exempt); `check-credit.sh` PASS; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0/bf16 3-device tensor); coherence 4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU, 3-GPU tensor, and `halo`), `fingon` 9B `116 chars sha=0fcee4c7c9cb`; MTP four-axis Protocol A Qwen3.6-35B-A3B 3-GPU tensor `-n 3000` `none == draft-mtp` (R `9006 de3917b3f897` acc 0.77951, P `5899 5ebbf4de141c` 0.76598, C `12865 34decbea5e17` 0.88875, K `2173 b99f18798b64` 0.98148); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 31.85 / 138.17 / 223.69 t/s); cross-arch carrier builds `fingon`/`halo` rc 0; GPU journal clean (pre-existing 2026-12-20 23:16 fault aside).
