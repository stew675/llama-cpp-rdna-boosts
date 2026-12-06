Thank you for `--spec-draft-mtp-vocab`, and for taking #437 whole into r441. The compact draft head is a nice idea: on a single 7900 XTX it gives Qwen4-35B-A3B MTP-2 decode +4-6 % on English and code, with unchanged acceptance.

While measuring it, we noticed that decode is 19-28 % slower on Chinese and Russian text with the subset on, so we wrote a small follow-up in case it's useful. Nothing is urgent on our side: we don't use the flag in our own deployment, so we aren't waiting on this. Please take any part of it, change it, or leave it, whichever suits you.

**What we saw.** Qwen4's BPE ids below ~98K are English and code. The Chinese words sit at ~98K-148K, and Cyrillic, kana and hangul above that. With N = 98304 or 65535, the drafter can't propose those tokens, so far fewer drafts are accepted on such text (acc = accepted / drafted tokens). The text is unchanged, as the greedy verify decides it; only the speed drops:

| prompt (MTP-2, stock r443, N = 98304, vs full vocab) | 7900 XTX | 2x R9700 -sm tensor |
|---|---|---|
| Chinese | -27.5 % (acc 95/317 vs 142/223) | -28 % |
| Russian | -19.2 % (acc 87/334 vs 124/261) | -28 % |

At N = 65535 the Chinese prompt was -43 % on the 7900 XTX (acc 31/445). That one was measured on our own r435-based build with the flag set by hand, not on stock r443.

**The patch** (`wip/mtp-vocab-fallback-r443/0001-...patch`, 5 files, +90/-3). It applies on stock r443 (release v18-81a22ceb7-r443, `rdna-boosts-all.patch` on `81a22ceb7`, tree `947a2145`):
- Before each draft, the MTP drafter counts how many of the last 64 tokens of the sequence are outside the subset. The window is the slot's tokens so far plus the token the target just produced. At 8 or more, that request drafts with the full head; at 2 or fewer, it goes back to the subset.
- The switch is one new call, `llama_set_mtp_draft_full()`. It makes the context's graph params carry no subset pointer. `can_reuse` already compares that pointer, so a flip rebuilds the draft graph once. No model graph changes.
- `LLAMA_MTP_VOCAB_FALLBACK=0` turns it off. The `--spec-draft-mtp-vocab` help text mentions it.

**Results.** All figures are vs full vocab on the same build and GPU: Qwen4-35B-A3B, MTP-2, N = 98304, stock r443 + the patch, 2 rounds. Output shas were identical across all arms for every prompt, with no GPU faults or errors in any run.

| prompt | 7900 XTX: fallback off | 7900 XTX: fallback on | 2x R9700: fallback off | 2x R9700: fallback on |
|---|---|---|---|---|
| sky (English) | +5.7 % | +4.5 % | ±0 | ±0 |
| hash table (English) | +4.6 % | +4.8 % | ±0 | ±0 |
| code (Python) | +4.2 % | +2.0 % | ±0 | ±0 |
| Chinese | -27.5 % | -2.8 % | -28 % | ±0 |
| Russian | -19.2 % | -1.1 % | -28 % | ±0 |
| Chinese question + C++ code | -26.2 % | -3.1 % | -17 % | ±0 |

On the 7900 XTX the arms ran in a fixed order (full, off, on), so differences of 1-3 points between columns can be ordering or thermal noise. That covers the English gap between "off" and "on" and the small remaining non-English loss with the fallback on. To check that the fallback costs nothing when it never switches, we also alternated on and off for 4 rounds on the code and sky prompts. On was +1.0 % (code) and +2.0 % (sky) relative to off, within noise, with identical acceptance. On the R9700 every cell was within ±0.3 % of full vocab except the three fallback-off losses.

With the fallback on, every Chinese, Russian or mixed request switched to the full head once, on its first draft, because its prompt tail was already outside the subset. No English or code request switched.

Two smaller notes, offered as data:
- **N = 98304 vs 65535:** on the 7900 XTX, 65535 loses some English acceptance. Sky was 132/244 at N = 65535 vs 141/226 at N = 98304, both with the fallback on; speed -0.5 % vs +4.5 % against full vocab. 98304 may be the better suggestion for Qwen4.
- **2x R9700 -sm tensor:** the subset gives no measurable English gain there. We think it's because backend sampling is refused under tensor split, so the draft top-k runs on the CPU over the full logits row. The fallback still removes the non-English loss.

The scripts and logs are in `wip/mtp-vocab-fallback-r443/logs/`. We're happy to run other prompts, languages or settings if that helps.
