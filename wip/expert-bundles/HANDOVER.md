# HANDOVER — expert-bundles

**Current state (2027-01-01, session-01-baseline):** Stage 0 baseline is established on `radix` (1 x R9700,
gfx1201, ROCm 10.2.0, 93 GiB RAM), code tree `d4d3a0e23` / `8ac8d684` (no code change; `patches/` still has no
campaign commits).

Baseline of record (all in [`MEASUREMENTS.md`](MEASUREMENTS.md) §1–§2):
* Model: NemoChonk MXFP4 (`-ngl 99 -ncmoe 40 -lme mirror --load-mode dio --lazy-mode off --bimodal on`,
  `-c 16384 -b 8192 -ub 8192 -fa auto -ctk/-ctv q8_0 -t 15 -Cr 1-15 --cpu-strict 1`), pinned
  `HIP_VISIBLE_DEVICES=0`, `MOE_EXPERT_HEATMAP=load` (heatmap sha256 `14b2fca5…`), `ROCBLAS_USE_HIPBLASLT=0`,
  plus runme env `LLAMA_MTP_INGEST_TAIL=8192 GGML_CUDA_MMB_I8=1 GGML_CUDA_MMB_I8_MIN_T=1024`.
* Prompt for anchors: `archive/work/nemochonk-followup/prompts/prompt-8192.txt` (8,206 prompt tokens incl.
  BOS) with `--ignore-eos -n 1024` (without `--ignore-eos` the model stops at 363 tokens).
* Prefill (batched-bench, no draft): pp512 1325–1356 t/s, pp2048 2210–2435 t/s, **pp8192 3996–4367 t/s**
  (3 reps); llama-cli prompt footer with draft layout is ~2530–2565 t/s.
* Decode (llama-cli, 1024 generated tokens, 3 reps): plain **62.4–62.5 t/s**, MTP-3 **104.7–104.9 t/s**;
  both hash **4423 chars sha=8bfdf91d3633**; MTP-3 acceptance **0.68594 (688/1003), mean len 3.05**.
* Server runme arm (ctx 16384, `/completion` 1024 tokens): prompt 2661.7 t/s, generation 75.27 t/s,
  acceptance 0.42708, MoE arena h 0.9399, arena 19214.2 MiB.
* Prefill-logit base: `~/.cache/rdna-boosts/gates/prefill-logit-gfx1201-NemoChonk-MXFP4-campaign-baseline-r726.kld`
  (PPL 6.5293, ctx 8192/chunks 1/ub 8192/q8_0, sha256 `a5dbcff4…`), self-compare KLD −0.000000 / 100.000 %.
* Census (`-lv 4`): plain arena 21687.8 MiB (47.5 %), h=0.9371, 56.14 MiB/token, bimodal 9 complete layers;
  MTP-3 arena 19188.8 MiB (42.0 %), h=0.9570, 38.40 MiB/token, bimodal 6 complete layers; host L2 mirror
  45696.0 MiB pinned h=1.0000; submirror hits/repairs present; split-after-down 28; coalesced span and
  parallel decode wave lines are absent (0) on this full-mirror pinned shape.
* Trace: full decode trace captured at
  `/home/stew675/eb-baseline/nemochonk-mtp-1024-dm0.trace` (19,072 records, 18,984 D + 88 P, 58 tables incl.
  2 draft tables) **with `GGML_MOE_DEVREMAP=0 GGML_MOE_DEVREMAP_SUBMIRROR=0`** — the default devremap path
  bypasses the decode trace hook (default trace had only 144 records: 88 P + 56 D from one pass).  Unique
  experts/table: 10.00 at T=1, 17.86 at T=2, 26.03 at T=4 (raw 40); mean 1.538 rows/unique expert; adjacent
  run mean 1.054 (almost all isolated).  Preliminary trace replay: shipped h 0.9359 (logged 0.9571), static
  0.9687, quota 0.9388 and −4.6 % MiB/token.

No campaign code was changed; no measurement-only census change was required.  Raw logs are in
`/home/stew675/eb-baseline/`.

**Next step:** Stage 1 of [`PLAN.md`](PLAN.md): existing-knob A/Bs on the 8192-token prefill / 1024-token
generation baseline (dedup, pool sizing, arena sizing, CPU-miss pool opt-in with its numeric caveat, arena/
`-lme` spill sweep defining full-fit/partial/disk-backed regimes), finish the trace analysis (per-miss
adjacent runs, per-table up/down residency divergence, row-count distribution), and write a
go/no-go/order recommendation for Stages 2–6 in `MEASUREMENTS.md` §3.  Keep text arms free of `-lv 4`,
pin the heatmap/ROCm/device, and run one timing arm at a time on an idle box.

## Cold-start prompt for the next session

Paste this to start a new session:

> Continue the `expert-bundles` campaign in `/home/stew675/llama-cpp-rdna-boosts` (delivery repo, branch
> `wip/expert-bundles`) and `/home/stew675/llama.cpp` (code repo, branch `wip/expert-bundles`). Read
> `wip/expert-bundles/README.md`, `wip/expert-bundles/PLAN.md`, `wip/expert-bundles/MEASUREMENTS.md` and
> `wip/expert-bundles/HANDOVER.md` first, then follow `AGENTS.md` (including the `-lv`, timeout,
> `llama-cli --single-turn`, device-pin and benchmark rules). Stage 0 baseline is complete; this session's
> task is **Stage 1: cheap policy experiments and trace analysis** on `/llm/models/NemoChonk/Nano-95B-A7B-Preview/MXFP4/runme`
> and the Stage 0 baseline: run the existing-knob A/Bs (`MOE_EXPERT_CACHE_DEDUP=1`, `MOE_HOST_POOL_SIZING=1`,
> `MOE_EXPERT_CACHE_SIZING=0`, `MOE_CPU_MISS_POOL=auto` with its numeric caveat, arena/`-lme` spill sweep),
> complete the trace analysis from the Stage 0 trace (`/home/stew675/eb-baseline/nemochonk-mtp-1024-dm0.trace`;
> note the default devremap path bypasses the decode trace hook), fill `MEASUREMENTS.md` §3 with a clear
> go/no-go recommendation and stage order, update `HANDOVER.md`, then run
> `wip/expert-bundles/backup-session.sh session-02-stage1` from the delivery repo and verify the push.
> Keep prefills at 8192 tokens and generations at 1024 tokens, pin `HIP_VISIBLE_DEVICES`,
> `MOE_EXPERT_HEATMAP=load` and `ROCBLAS_USE_HIPBLASLT=0`, and keep text arms free of `-lv 4`.
