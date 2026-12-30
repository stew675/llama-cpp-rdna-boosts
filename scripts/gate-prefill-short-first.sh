#!/usr/bin/env bash
# Short-prompt-first recurrent prefill gate (`LLAMA_SERVER_PREFILL_SHORT_FIRST`, block 0016).
#
# WHY THIS EXISTS
#   A recurrent / hybrid model's continuing prompt takes whole ubatches only (issue #538), so a step with
#   `-b == -ub` has room for exactly ONE whole ubatch.  With two prompts waiting, the max-min fair share
#   rounded each share up to one whole ubatch and the lowest slot took every step: a short follow-up on a
#   higher slot waited for the ENTIRE cold prompt of a lower slot (measured 19.2 s -> 0.9 s on NemoChonk in
#   contributor PR #687's logs; 1.7 s -> 0.5 s on the 4B gate arm).  Since r694 the ubatches go to the prompt
#   with the fewest tokens left (SRPT), and a prompt that got nothing for 4 steps in a row is promoted so a
#   long prompt under a stream of short ones still makes progress.  The non-recurrent path is unaffected,
#   and `LLAMA_SERVER_PREFILL_SHORT_FIRST=0` restores the old fair share.
#
# WHAT IT CHECKS (two arms on one binary, -np 2, one hybrid/recurrent model, -b/-ub 2048 --kv-unified)
#   arm `base`     LLAMA_SERVER_PREFILL_SHORT_FIRST=0  (the pre-r694 fair share)
#   arm `default`  unset (default ON)
#   HARD  * non-vacuity: in `base` the long cold prompt is still prefilling when the short prompt arrives
#   HARD  * short TTFT: default's short first token arrives >= 2x sooner than base's, and the short request
#           finishes before the long prompt emits its first token
#   HARD  * text purity: the short request's greedy text is byte-identical solo vs overlapped and across
#           both arms; the long request's first tokens agree across both arms
#   HARD  * no starvation: on the default arm a 16k-token prompt under a continuous stream of 1.5k-token
#           prompts on the other slot still finishes (within 8x its solo time) and reads one greedy hash
#           with its solo run
#   HARD  * each arm's startup census states `short_first = off` / `short_first = on`
#   HARD  * no abort/assert, and `scripts/check-gpu-faults.sh --since` clean (unless `--no-faults`)
#   `--self-test` sets the default arm to the kill switch (the pre-r694 policy on both arms) and requires
#   the short-TTFT HARD check to FAIL: a gate that cannot reject the old ordering is not a gate.
#
# Usage: ./gate-prefill-short-first.sh [--server PATH] [--model PATH] [--gpu 0] [--port 18460]
#                                      [--ctx 65536] [--long-tokens 16384] [--short-tokens 600]
#                                      [--stream-tokens 1500] [--delay 0.25] [--gen 12]
#                                      [--no-faults] [--keep] [--self-test]
# Exit: 0 = pass (or self-test correctly rejected), 1 = fail, 2 = usage/prerequisite error.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$HERE/gate-prefill-short-first.py" "$@"
