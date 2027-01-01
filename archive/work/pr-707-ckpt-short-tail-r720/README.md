Thank you for all the work on the context checkpoints; they are what makes long agent chats usable on the recurrent models. This is a small opt-in for their cost on short prompts. It is off by default, because it changes the output text of many chat turns (details below).

**What happens.** On recurrent and hybrid models the server stops 4 tokens before the end of every prompt to take a checkpoint, so the last 4 tokens run as a pass of their own. For a long prompt that hardly shows. For a short one it is about half of the prompt time.

**The change.** With `LLAMA_CKPT_SHORT_TAIL=64`, when a prompt batch starts with at most 64 tokens left, they run in one pass and that checkpoint is skipped. That covers short prompts, and also longer ones whose last user message is short, because the server already starts a new batch there. A later request that needs to go back uses the checkpoint from before, at most 64 tokens earlier, and reads those tokens again in a pass it runs anyway. One file, +12/-1. The number is the limit; unset or 0 keeps the current behaviour.

**Results.** 2x R9700 (gfx1201), Linux, ROCm 10.2, legacy pool, `-sm tensor`, MTP n-max 3, q8_0 KV, `-c 131072 -kvu`. Prompt time in ms.

Fresh prompts, median of 9 after a warm-up:

| new tokens | Nano: stock r713 | `=64` | Qwen4-35B-A3B Q4_K_M: stock r713 | `=64` |
|---|---|---|---|---|
| 6-7 | 82 | 39 | 72 | 33 |
| 21-25 | 88-91 | 43-51 | 85 | 46-53 |
| 32-33 | 95 | 54 | 91 | 53 |
| 84-89 (over the limit) | 106 | 107 | 92 | 96 |
| 1,344-1,409 (over the limit) | 301 | 296 | 239 | 239 |

Two chats of several thousand tokens, 12 one-line follow-ups in all, replies of up to 700 tokens:

| | Nano: stock r713 | `=64` | Qwen4: stock r713 | `=64` |
|---|---|---|---|---|
| mean per follow-up | 130 | 113 | 207 | 173 |

On Nano 5 of the 12 follow-ups were within the limit and took 69-81 ms instead of 119-131. The others took about as long as before or up to 15 ms longer, because they also read the tokens of the short turns before them again.

**Worth knowing**
- **Text changes.** The tokens run as one chunk instead of two, so the last bits differ and greedy text can move. In the chat test most replies differed from stock at some point: 10 of 14 on Nano, 12 of 14 on Qwen4, and once one reply differs, so does the history of the turns after it. In a short single-prompt test the new text is exactly what stock gives with `--ctx-checkpoints 0`, on both models. With the default, all 14 chat replies and the single-prompt text match stock on both models. I have not measured quality; it is a change of how the same tokens are split, like a different `-ub`.
- One thing I could not explain: a 3.8K-token greedy prompt on Nano, where the change should not apply, gave a different text once in 48 runs with the switch on, and never in 48 runs on stock. I repeated the same sequence and could not get it again.
- The tables were measured on the same patch with 64 as the default. I repeated both tests on this version with `=64`: the same texts, and times within a few ms.
- Not run on RDNA3, on NVIDIA, with images, or with the VMM pool. A batch that contains an image keeps the current behaviour.

The commit is on r713, tree `9a1316a342a0` -> `03137aabcf01`. No GPU faults in any run. It also applies to r714 without changes (tree `d8d48964f843` -> `1eb4ada5a2e9`); I have not built or run it there. Scripts and logs are in `logs/`. Nothing urgent on our side.
