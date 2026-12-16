# 2026-12-16 — issue #547: `-b == -ub` continuing-prompt progress and the stray scheduler copy

**Build/tree:** `v20-8e821c729-r545`, tree `263860adbb3ed340387c919573c44a448387682d` on gfx1201 / ROCm 10.2.
Pre-fix comparison binary: saved r544 tree before the two fixes.

## 27B reporter shape

Qwen3.8-27B UD-Q4_K_XL, `-np 2 -sm tensor -c 32768 -b 4096 -ub 4096 -t 8 --spec-type draft-mtp
--spec-draft-n-max 3`, `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`.  Slot 0 decodes 500 tokens; 1 s
later slot 1 sends a 9901-token prompt.

| arm | slot 1 fair-share rows | slot 1 TTFT | slot 1 done | slot 0 decode end | overlap |
|---|---|---:|---:|---:|---|
| pre-fix (r544) | `budget = 0, added = 0, batch = 4 / 4096` on every contended step (17+ rows) | 8.88 s | 8.92 s | 4.32 s | no |
| fixed (r545) | `budget = 4092, added = 4092, batch = 4096 / 4096` (then 1713/4 tail) | 7.07 s | 8.13 s | 9.81 s (under load) | yes |

## Gate shape (`gate-prefill-progress.sh`, `Qwen3.5-4B-Q8_0`, 1 GPU)

`-np 2 -c 32768 -b 2048 -ub 2048`, decoder 800 tokens, prompt ~7514 tokens, prompt starts 1 s after decode.

| arm | contended prompt steps | progressed (`budget > 0 && added > 0`) | prompt done / decoder end |
|---|---:|---:|---|
| pre-fix (`--self-test`) | 101 | 0 | 8.59 s / 7.69 s |
| fixed | 5 | 5 | 2.63 s / 8.77 s |

## Scheduler copy fix

`ggml_backend_sched_copy_input` no longer repeats `ggml_backend_tensor_copy(input, input_cpy)` after the
user-input branch.  `gate-two-lane-prefill.sh` (the only UI/API path that enables `async_inputs`) reads the
same engaged text `86b7f9b5aa80` across default and `-tlp` and passes 15/15; coherence 4B Q8_0 reads
`111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`.
