# sched: optional, less waiting between GPUs with `-sm layer` (prompts 19-22 % faster on 2x R9700, off by default)

Thanks for merging #688, #689 and #692 so quickly, and for the detailed reply on #690. Here is something from our branch that may be useful for `-sm layer`. **It touches a wait you added on purpose, so it is off by default, and I can't test the case you added it for (3 GPUs).**

**What it does.** When a new ubatch's graph is laid out, `ggml_backend_sched_alloc_splits()` waits for every GPU, even if no buffer grows. With `-sm layer`, GPU 0 therefore can't start ubatch N+1 until GPU 1 has finished N. `GGML_SCHED_DEFER_ALLOC_SYNC=1` skips that wait when no buffer grows. `-sm tensor` is unchanged; there I measured only about 0.5 %.

**Your comment about memory faults on 3x R9700.** From reading the code, I think this is a way they could happen: `-sm layer` with everything in VRAM runs with pipeline parallelism, so several graphs are in flight. The new layout can put an input copy on memory an older graph still reads, and the blocking uploads in `ggml_backend_sched_copy_input()` only wait for the event of the current copy slot, which doesn't cover that graph. So with the switch on, those two uploads wait for the whole backend instead. I have not reproduced the fault, so I can't say this is what you saw.

**Speed.** r701, 2x R9700, ROCm 10.2, Flash-Next IQ3_XXS all in VRAM, `-sm layer -ub 2048 -b 2048 -c 131072`, one slot. Each value is the mean of two runs, order off / on / on / off:

| prompt | off | on | |
|---|---|---|---|
| 8K | 2589 t/s | 3075 t/s | +19 % |
| 31K | 4034 t/s | 4929 t/s | +22 % |
| 100K | 4308 t/s | 5199 t/s | +21 % |

Decode was 1-2 % slower with it on (70.1 -> 68.8 t/s at 8K). The greedy text (256 tokens) was identical in all runs, with no faults.

**Not tested:** 3 GPUs, other models, several slots, and experts in RAM with `-sm layer`.

If you have time to try it on the 3-GPU machine, that would tell us the most; if it faults there, please just close this. The commit is on r701, tree `7ed5b6cbe27d` -> `d67560650b18`, and only changes `ggml-backend.cpp`. The raw numbers are in `logs/speed.txt`.

Nothing urgent on our side.
