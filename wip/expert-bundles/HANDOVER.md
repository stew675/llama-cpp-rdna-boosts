# HANDOVER — expert-bundles

**Current state (2027-01-01, session 0):** campaign seeded.  Delivery branch `wip/expert-bundles` created from
`main` at `39d89f57`; code branch `wip/expert-bundles` created in `~/llama.cpp` from the release tree
`rdna-boosts` (`8ac8d684755bd1f192c350e31b86b8ed9e7dd20c`, release `v20-2836c22f3-r726`).  Nothing implemented
yet; `patches/` is empty until the first session runs `backup-session.sh`.

**Next step:** Stage 0 (baseline) of [`PLAN.md`](PLAN.md): build, record environment/tree, measure NemoChonk
MXFP4 prefill + decode (plain and MTP-3) + hashes + KLD base + `-lv 4` census + routing trace, fill in
[`MEASUREMENTS.md`](MEASUREMENTS.md), commit, back up with `backup-session.sh`, push, update this file.

## Cold-start prompt for the next session

Paste this to start a new session:

> Continue the `expert-bundles` campaign in `/home/stew675/llama-cpp-rdna-boosts` (delivery repo, branch
> `wip/expert-bundles`) and `/home/stew675/llama.cpp` (code repo, branch `wip/expert-bundles`). Read
> `wip/expert-bundles/README.md`, `wip/expert-bundles/PLAN.md`, `wip/expert-bundles/MEASUREMENTS.md` and
> `wip/expert-bundles/HANDOVER.md` first, then follow `AGENTS.md` (including the `-lv`, timeout,
> `llama-cli --single-turn`, device-pin and benchmark rules). This session's task is **Stage 0: establish the
> baseline** on `/llm/models/NemoChonk/Nano-95B-A7B-Preview/MXFP4/runme` (prefill and decode, plain and MTP-3,
> greedy hashes, prefill-logit base, `-lv 4` expert-cache/span/wave census, and a `MOE_EXPERT_TRACE` capture)
> and fill `MEASUREMENTS.md`. Do not change delivery code or `patches/` unless a measurement-only census is
> missing; keep the default path untouched. Use the `runme` command as the basis (its old Qwen comment is
> stale: `-ncmoe 40 -lme mirror` is intended; the model is NemoChonk MXFP4, 28 MoE layers, 56 expert tables,
> 512 experts, top-10, 1.59375 MiB per expert slice). Pin `HIP_VISIBLE_DEVICES`, use `MOE_EXPERT_HEATMAP=load`
> for MoE arms, and keep text arms free of `-lv 4`. When done: commit in `~/llama.cpp` if changed, update
> `MEASUREMENTS.md` and `HANDOVER.md`, then run
> `wip/expert-bundles/backup-session.sh session-01-baseline` from the delivery repo (it backs up the patch
> set, commits and pushes the campaign branch; verify the push succeeded). Report the baseline numbers,
> anything that failed/owed, and the next step.
