#!/usr/bin/env bash
# Mixed-slot prefill progress gate for `-b == -ub` (block 16, issue #547).
#
# WHY THIS EXISTS
#   r540's whole-ubatch prompt alignment on a hybrid/recurrent model (`model_recurrent`) computed the
#   prompt budget as `min(want, (room / n_ubatch) * n_ubatch)`.  With `-b 4096 -ub 4096` another slot's
#   decode/verify rows leave `room < n_ubatch`, so the whole-ubatch budget was 0 on every step and a
#   continuing prompt did not progress at all while the other slot decoded.  The fix falls back to the
#   room that is left when the whole-ubatch budget is 0.
#
# WHAT IT CHECKS  (one hybrid/recurrent server, `-np 2`, pinned slots, `-b == -ub`)
#   HARD  a continuing prompt (`prompt_n > n_batch`) overlaps the decoder;
#   HARD  the `-lv 5` fair-share census has contended prompt steps AND at least one with `budget > 0`
#         and `added > 0` (pre-fix prints budget 0 / added 0 on every contended step);
#   HARD  the prompt finishes while the decoder is still generating and at least one decoder token arrives
#         after the prompt's first generated token;
#   HARD  no abort/assert and `scripts/check-gpu-faults.sh --since` clean.
#   `--self-test` requires the build under test to be the PRE-FIX artifact and requires the HARD checks
#   to fail; run it against a saved pre-fix binary before trusting a green run.
#
# Usage:
#   ./gate-prefill-progress.sh [--quick] [--keep] [--self-test] [--server PATH] [--model PATH]
#                              [--gpu 0] [--b N] [--ub N] [--dec-n N] [--prompt-tokens N]
#                              [--server-args "..."] [--spec-args "..."]
# Exit: 0 = pass (or self-test correctly rejected), 1 = fail, 2 = usage/prerequisite error.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$HERE/gate-prefill-progress.py" "$@"
