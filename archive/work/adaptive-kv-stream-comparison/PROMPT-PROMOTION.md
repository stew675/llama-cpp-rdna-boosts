# PROMPT — start the promotion session with this

Paste the block below as the first message of a fresh session in `~/llama-cpp-rdna-boosts/`.

---

Promote the overlapped KV stage campaign into the delivery (release **r420**) and land its record on `main`.

**Read first, in this order:** `archive/work/adaptive-kv-stream-comparison/HANDOVER-PROMOTION.md` (the brief — state,
decisions, what to strip, owed gates, cut/release order), then `archive/work/adaptive-kv-stream-comparison/gpu-multi/README.md`
(the multi-GPU record and the selection rule), then `PROGRESS.md` §S2-S4, then `AGENTS.md` (*Before you change
anything*, *Report findings before shipping*, *Pushing policy*) and `MANIFESTS.md` → *Release gates*.

**State, verified 2026-12-04** (re-verify before acting, cheaply):
- fork `~/llama.cpp`: branch `wip/adaptive-kv-stage`, one commit `efb76c06f` on the r419 tip `e5406151c`, clean;
  `git diff e5406151c HEAD | sha256sum` must be `2d1cad73db67ec3a…`, which is
  `archive/work/adaptive-kv-stream-comparison/overlapped-kv-stage.patch`; that patch's tree is `6d133374c9b4…`.
- delivery repo: branch `wip/adaptive-kv-stage`, clean, **29+ commits ahead / 5 behind** `origin/main`; main's
  release is `v18-81a22ceb7-r419`; the campaign is cut against that same r419.

**Do it in two tracks, in this order.**

*Track B first (low risk, unblocks everything else):* rebase `wip/adaptive-kv-stage` onto `origin/main`, resolve the
single expected conflict in `wip/CAMPAIGNS.md` (keep main's archive rows verbatim, re-apply the branch's two
campaign-row edits), verify the docs-only obligations (`AGENTS.md` → *Verify*: links/anchors resolve, every live
`wip/` directory still has its row), then merge onto `main` **without squashing the record commits** and push.
`wip/host-memory-unification/` is new to main and is *opened, not promoted* — say so in the merge message.

*Track A (the promotion):* **stop and ask the maintainer the four open decisions before cutting anything** — they
are listed in `HANDOVER-PROMOTION.md` §1: **D1 is already DECIDED and implemented** (the loader adapter is on by
default for a windowed run only — keep it, and give it its `DIAGNOSTIC.md` row and one `-lm dio` windowed gate
arm); still open are (D2) whether the exact-but-slower tensor-split fan-out ships at all, (D3) S3-b, and (D4) the
window's cost message. None of them is a gate outcome. Then: strip `LLAMA_KV_STAGE_META_TRY` and the
`begin` range-scan probe, keep the two multi-device fixes (per-device events, per-region layer registry), fold the
change into block `0014` (+`0012` only if D1 says so), and run the full ladder from `HANDOVER-PROMOTION.md` §3/§5 —
`gate-prefill-logits.sh` including a **multi-device** `--ab "LLAMA_KV_STAGE=0"`, `gate-kv-residency.sh`,
`gate-kv-admit.sh`, `check-offline-tests.sh`, the `all` build at the tip, `check-shlib-symbols.sh` on both VMM
configurations, `validate-set.sh`, `check-gpu-faults.sh` over every quoted log. Then `make-patches.sh`,
`make-release.sh`, `fork-refresh.sh --build --gates --push`, tag r420, push the delivery, and confirm the worker's
container tags **resolve** (`build-containers.sh --verify-only`).

**Rules that are not negotiable:** never push to upstream llama.cpp (only this repo and `git@github.com:stew675/llama.cpp.git`);
report findings and open questions to the maintainer *before* any delivery-affecting commit or tag; a block change
is the maintainer's decision; every new env var owes a `DIAGNOSTIC.md` §17.0 row in the same change; the two new
engineering facts (staging is disabled iff an all-reduce is active; a row-split KV's in-place read is per-card
parallel) go in `INVARIANTS.md` **appended**, with the release record in `WORKLOG.md` only.

**Measurement hazards from the session that produced this** (one-line form; full text in
`HANDOVER-PROMOTION.md` §6): a build piped into `grep` reports `grep`'s status (use `gpu-multi/build.sh`); `-n 64`
is steady state for the dense 27B and **`-n 2000` for Flash-Next**; this box's lanes are x8/x4/x8 whatever
`LnkSta` says; a windowed run uses devices 0,2 only; never two arms at once; `chmod 444` the `.moe-heatmap`.

**Done means:** r420 tagged and pushed, the fork's `rdna-boosts` tip reads back as `release.json.tip`, container
tags resolve, `validate-set.sh` green on CI, the campaign moved **whole** to
`archive/work/adaptive-kv-stream-comparison/` with its `wip/CAMPAIGNS.md` row removed and the dated records'
`wip/` paths fixed (no redirect stub), and every owed item either done or recorded as an open `TODO` with a
number.
