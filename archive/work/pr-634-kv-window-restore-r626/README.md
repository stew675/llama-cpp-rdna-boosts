Thanks for the kv_region range guard. It refuses a write outside the mapped extent instead of letting it fault the GPU, and its message asks for a reproduction. Here is a reproduction, and a change that addresses it, offered in case it's useful.

**Repro on stock r626** (release `v20-6a72ead81-r626`, tree `fda7ab6baf6a`; r618 behaves the same): 7900 XTX, ROCm 10.1, Qwen4-35B-A3B UD-IQ4_XS, `llama-server -fa on -ctk q8_0 -ctv q8_0 -c 262144 -np 2 --kv-unified --kv-window 196608`, MTP n-max 2 with `--spec-draft-kv-window 16384` (with `LLAMA_MTP_SPARSE=0`, which r626 no longer needs after #632; kept so the r618 and r626 runs match), `--cache-ram 8192`. Two conversations of 145,680 and 104,169 tokens, then both continued at the same time (two rounds of 600-token greedy replies). When the first conversation's slot is restored while the second is generating, the guard refuses 21 writes ("a write outside the KV region's mapped extent; refusing the access"). In our run the request continued with those cells unwritten, and the client saw no error:

| reply | stock r626 | r626 + this change |
|---|---|---|
| second conversation, round 1 / 2 | `89bf4a6cfe0a` / `89bf4a6cfe0a` | same |
| first conversation (restored), round 1 | `13be04494ad3`, stops at 398 of 600 tokens | `fe92d2bfef64`, 600 tokens |
| first conversation, round 2 | `b75255d8293c` | `8e16f3228601` |
| refused writes | 21 | 0 |

We have no independent reference for what these replies should be. The data shows that stock refuses the writes and its restored conversation's replies differ from the patched build's, while the second conversation's replies are identical in both. Run one request at a time, the same two conversations give no refused writes on stock, and its outputs match the patched build's.

**Cause, as we read it.** `state_read_data` decides each write's backing from the current spill boundary, but only `apply()` advances that boundary. So a restore writes every restored cell past the window into new VRAM, and once the pools have taken the free memory between batches, that VRAM isn't available.

**The commit** (4 files, +202/−9):
- `state_read_data` slides the window to the restored extent before it writes, as the next batch's `apply()` would.
- `init_tensor` commits the window's steady VRAM footprint up front (W + 512 cells + one VMM map unit, clamped to the stream extent) instead of growing into it at run time.
- The KV staging scratches and a one-unit slide reserve per device are taken when the window is committed. `vmm_map` still tries its quarantine hold (the recently freed pages it keeps) first and spends the reserve only when that or a device `cuMemCreate` fails.
- A write below a tensor's spill boundary marks the KV stage mirror dirty, so a restore can't leave the mirror serving pre-restore bytes. That flag covers every tensor, so a slide that finds it set refreshes the whole mirror once (which clears it) and then fills incrementally, instead of letting one tensor's fill clear it. An incremental fill also starts no higher than what the mirror actually holds.

**Exactness.** Greedy text with `--kv-window 8192` is byte-identical to stock r626 at `-c 24576` (2 slots, conversation switches) and at `-c 40960` (1 slot, so each switch restores from the RAM prompt cache, then a 10.7K-token prefill on the restored conversation), with `LLAMA_KV_STAGE` on and off and with `LLAMA_KV_STAGE_VERIFY` on. 0 GPU faults in every run.

**Base.** Applies cleanly with `git am` on stock r626 (applied tree `86be50d84c57`), where everything above was measured. The same tests on r618 (`aab9723465`) gave the same results, with the same hashes in the concurrent repro; the r618 patch differs only in line offsets. Logs for both are in `logs/`.

Two notes for completeness:
- The one-unit slide reserve (4 MiB by default) stays allocated for the life of the process once a window has been committed on a device.
- On a multi-device split the prefill pad is larger than the 512 cells the commit counts, so the up-front commit may be below the steady footprint there. We have not tested a multi-GPU split.

Nothing urgent on our side. Happy to run other shapes, a multi-GPU split, or a different model if that would help, or to reshape the commit to fit your block layout.
