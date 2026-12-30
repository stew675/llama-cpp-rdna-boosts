Thanks for merging #685 so quickly, and for the whole-ubatch rule from #538: it keeps our overlapped runs equal to the solo ones. This is a small server patch for a side effect of that rule which we noticed while watching a coding agent on NemoChonk-Nano.

**What we saw.** A prompt of a recurrent / hybrid model that continues past the current step takes whole ubatches only. When more prompts are waiting than the step has whole ubatches (two are enough at `-b` = `-ub`), each fair share is rounded up to one ubatch, and the lowest slots get them every step. A short follow-up on a higher slot then waits for the whole cold prompt of a lower slot.

**The change.** In that case the ubatches go to the prompts with the fewest tokens left, and a prompt that got nothing for 4 steps in a row goes first, so a long one keeps moving. These cases keep the current fair share: steps with room for every prompt, steps with less than one whole ubatch free (for example `-b` = `-ub` while another slot is writing), and steps where a request is paused because the KV cache was full. Non-recurrent models are not affected. `LLAMA_SERVER_PREFILL_SHORT_FIRST=0` turns it off.

One commit, only `tools/server/server-context.cpp`, +55 lines. It applies to r692 (tree `527906a1f311`) and gives tree `5126fd33699f`. r693 has the same `server-context.cpp`, so the patch applies there too (tree `dafba2b961ce`); the runs below are on r692.

**Time to first token.** Stock r692 against r692 + patch, 2x R9700, `-sm tensor`, ROCm 10.2, NemoChonk-Nano-95B-A7B UD-Q4_K_XL with the MTP head (n-max 3), q8_0 KV, `-c 262144 -np 4 -kvu -ub 2048`. One run each:

| | stock, `-b 2048` | patch, `-b 2048` | stock, `-b 4096` | patch, `-b 4096` |
|---|---|---|---|---|
| 1.6K follow-up on slot 3, 3 s into a 100K cold prompt on slot 0 | 19.2 s | 0.9 s | 2.0 s | 2.0 s |
| the same with the slots swapped | 1.4 s | 0.9 s | 1.8 s | 1.8 s |
| new 10K prompt on slot 3, 3 s into a 100K cold prompt on slot 0 | 19.3 s | 2.4 s | 4.7 s | 4.7 s |
| two 100K cold prompts, 1 s apart (slot 0 / slot 1) | 20.4 / 39.7 s | 24.8 / 40.2 s | 40.2 / 39.9 s | 40.2 / 40.0 s |
| 60K prompt on slot 0, a constant stream of 5K prompts on the other three | 13.3 s | 50.5 s | 28.6 s | 44.1 s |
| the same with the 60K prompt on slot 3 | 154.2 s (*) | 50.4 s | 60.3 s | 42.8 s |

(*) The stream stops after 150 s; the 60K prompt only finished after that.

The 100K cold prompt next to the follow-up takes the same time as before (22.0 s against 21.9 s, 22.6 s with the slots swapped).

**Checks**
- A 100K greedy prompt that runs alone gives the same text on stock and patch, at `-b 2048` and at `-b 4096`.
- Paused requests: a 64K pool with two-reply requests (`n_cmpl` 2) next to two clients that send prompts all the time. All 32 requests completed on both builds, with one pause per run, so this case is only lightly covered.
- No faults, aborts or empty batches in any run.

**Worth knowing**
- A long prompt on a low slot loses its accidental priority. Under a constant stream of short prompts it takes longer than on stock (13.3 -> 50.5 s at `-b 2048`, 28.6 -> 44.1 s at `-b 4096`), and the first of two equal cold prompts finishes about 4 s later at `-b 2048`. We also tried a limit of 16 steps instead of 4: the 10K prompt then took 2.0 s instead of 2.4 s, but the 60K prompt took 146 s, so 4 looked like the better balance.
- `-b` at twice `-ub` already avoids the stall with two waiting prompts, so that is an alternative to the patch if you prefer to leave the code alone.
- We only measured NemoChonk-Nano on two R9700s. The runs use `LLAMA_SERVER_PREFILL_DUTY=32`, `LLAMA_SERVER_KV_ADMIT_RESERVE=16384` and `GGML_CUDA_AR_SPIN_TIMEOUT_MS=20000`, as our server does.

The log and both test scripts are in `logs/`. Nothing urgent on our side, and I'm happy to test another ordering or limit if you would like a different balance.
