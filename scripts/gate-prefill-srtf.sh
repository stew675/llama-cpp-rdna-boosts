#!/usr/bin/env bash
# Completion-first (SRTF) server prefill scheduler opt-in gate (`LLAMA_SERVER_PREFILL_SRTF`, block 0016/0019).
#
# WHY THIS EXISTS
#   LLAMA_SERVER_PREFILL_SRTF=1 selects completion-first (shortest-remaining-time-first) prompt budgeting,
#   a completion-step duty exemption and an actual-fill starvation guard (see tools/server/server-prefill-plan.h).
#   It is OPT-IN, default OFF: the existing max-min fair share, short-prompt-first recurrent ordering and duty
#   cycle remain the default scheduler, and every existing server scheduler gate keeps its arm unchanged.
#
# WHAT IT CHECKS (arms on one binary, -np 2, one GPU, -b/-ub 2048 --kv-unified)
#   arm `default`  unset                         census srtf=off, solo greedy text == `off`
#   arm `off`      LLAMA_SERVER_PREFILL_SRTF=0 + SHORT_FIRST=0  legacy scheduler (reference; SHORT_FIRST is
#                  pinned off to isolate the SRTF mechanism on a recurrent/hybrid model)
#   arm `on`       LLAMA_SERVER_PREFILL_SRTF=1   completion-first scheduler
#   arm `on_skip`  SRTF=1 + SRTF_SKIP_TAIL=1 + SRTF_STARVE=2  census only (opt-in tail skip / starve clamp)
#   HARD * default == off solo text (short and long) and census `srtf = off` -- the opt-in is OFF by default.
#   HARD * single-request solo short/long text identical across default/off/on (single-slot oracle).
#   HARD * overlapped long+short: `on` short TTFT >= 1.5x sooner than `off`, short finishes before the long
#          prompt's first token, short text solo == overlapped == across arms.
#   HARD * starvation arm: on `on`, a long prompt under a continuous stream of short prompts finishes within
#          8x its solo time and reads one greedy hash; stream replies non-empty.
#   HARD * each arm's startup census states `srtf`, `starve`, `skip_tail` as requested; no abort/assert;
#          `scripts/check-gpu-faults.sh` clean over the run (unless `--no-faults`).
#   `--self-test` forces the `on` arm to SRTF=0 and requires the short-TTFT mechanism check to FAIL.
#
# Usage: ./gate-prefill-srtf.sh [--server PATH] [--model PATH] [--gpu 0] [--port 18470]
#                               [--ctx 65536] [--long-tokens 16384] [--short-tokens 600]
#                               [--stream-tokens 1500] [--delay 0.25] [--gen 12]
#                               [--no-faults] [--keep] [--self-test]
# Exit: 0 pass, 1 fail, 2 usage/prerequisite error.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$HERE/gate-prefill-srtf.py" "$@"
