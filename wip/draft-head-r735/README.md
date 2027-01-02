Thank you for the NemoChonk work in the release, and for keeping the MTP draft path fast through so many changes. With the trunk as quick as it is now, the draft file's own output head stood out in our traces. Offering this in case it's useful; nothing here is urgent for us.

**What we saw.** The separate NemoChonk MTP draft file brings its own Q8_0 `output.weight` (3072 x 262144). Every draft pass reads all of it, which took about 675 us per pass on 2x R9700 in our r720 build, at the memory limit. With `--spec-draft-n-max 3` that is three reads per step.

**What the patch does.** `LLAMA_NC_DRAFT_HEAD=q4_K` (or `q3_K`, `q5_K`, `q6_K`) requantizes that one tensor in memory while the draft file is loaded. Unset, which is the default, nothing changes. The trunk verifies every draft with its own head, so the smaller head affects which tokens are proposed, not which are accepted.

- `llama_model_loader` gets a small `convert_on_load(name, type)` for 2-D tensors. A context with a converted tensor is not backed by the file mapping.
- `nemochonk.cpp` calls it for the separate draft file only. Another value logs a warning and is ignored.
- Four files, +97 / -2. The GGUF on disk is not touched.

**Results.** r735 + patch, the same binary with the switch off and on. 2x R9700 (gfx1201), ROCm 10.2, UD-Q4_K_XL with the Q8_0 MTP file, `-sm tensor`, q8_0 KV, `--spec-draft-n-max 3`. One server start each:

| | off | `q4_K` | change |
|---|---|---|---|
| 10 prompts x 500 tokens, greedy | 120.3 t/s | 131.0 t/s | +8.9 % |
| the same prompts, default sampling, 3 seeds | 115.2 t/s | 123.4 t/s | +7.1 % |
| time per step, greedy / sampled | 17.53 / 17.78 ms | 16.19 / 16.64 ms | -7.6 / -6.4 % |
| drafts accepted, greedy / sampled | 37.3 / 35.2 % | 37.7 / 35.4 % | |
| 256 tokens after an 89K prompt, greedy | 188.0 t/s | 194.4 t/s | +3.4 % |
| VRAM per GPU after loading | 31,119 MiB | 30,927 MiB | -192 MiB |

- **Greedy text is identical** for the ten prompts and the 89K prompt. Sampled runs differ in text, so time per step is the better comparison there.
- On our r720 build (the release plus our own patches) the same test gave about +5 %, so we'd expect the gain to vary somewhat. There, `q3_K` was about 1 % faster than `q4_K`, and `q5_K` / `q6_K` gained less.
- Loading took 33 s instead of 30 s.
- With `-ngld 0` (draft on the CPU) the option loads and runs, and a 4K prompt gives the same greedy text.
- 15 of 15 tool-call runs with the switch off and on; no GPU faults.

**Not covered.** RDNA3, one GPU, and other architectures: the loader function is general, but only NemoChonk calls it. Requantizing from Q8_0 loses a little more than quantizing from the original weights would; a draft file with a Q4_K head would do the same job without this patch, if you'd rather point people to that.

**Reproduce**

```
LLAMA_NC_DRAFT_HEAD=q4_K llama-server -m NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf -ngl 99 -sm tensor -fa on \
  -c 393216 -np 4 -kvu -ctk q8_0 -ctv q8_0 -ub 2048 -b 4096 --spec-type draft-mtp \
  -md mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf -ngld 99 -ctkd q8_0 -ctvd q8_0 --spec-draft-n-max 3
```

One commit on r735, tree `df48f0f919c5` -> `ad9054da588d`. Logs are in `logs/`. If you'd prefer another name for the switch, or a command-line option, we're glad to change it, and to test anything else that would help.
