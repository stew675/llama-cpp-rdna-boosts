# issue #547 — multi-slot parallel operations: `-b == -ub` prompt progress and a leftover scheduler copy

**Status: CLOSED (r545, 2026-12-16).**  Folded into existing blocks `0016` (server prompt progress), `0019`
(the stray scheduler input copy), and `0012` (deterministic test-model seed); release
`v20-8e821c729-r545`, tree `263860adbb3ed340387c919573c44a448387682d`, tip `5c0a68813`.  The record is
`WORKLOG.md` 261216.005/.006 and `INVARIANTS.md` r545.

## Reporter's findings (@briansp2020, quoted in the issue from #538)

1. **`-b == -ub` prompt starvation.**  With `-b 4096 -ub 4096`, another slot's decode/verify rows leave
   `room < n_ubatch`, so r540's whole-ubatch prompt budget `(room / n_ubatch) * n_ubatch` was **0 on every
   contended step**.  A continuing prompt made no progress until the decoder finished.
2. **Leftover copy in `ggml_backend_sched_copy_input`.**  Block 0019's async/sync user-input branch added a
   copy in the sync `else` but left the r534 `ggml_backend_tensor_copy(input, input_cpy)` after the branch.
   The sync arm (the default) copied twice; the async arm also ran a blocking copy after enqueuing
   `ggml_backend_tensor_set_async`.

## Reproduced (gfx1201, ROCm 10.2)

* 27B UD-Q4_K_XL, `-np 2 -sm tensor -c 32768 -b 4096 -ub 4096 --spec-type draft-mtp --spec-draft-n-max 3`:
  slot 1's 9901-token prompt read `fair share: budget = 0, added = 0, batch = 4 / 4096` on every contended
  step, TTFT **8.88 s**; slot 0's 500-token decode ended at 4.32 s.
* `Qwen3.5-4B-Q8_0`, `-np 2 -c 32768 -b 2048 -ub 2048` (gate defaults): pre-fix 101 contended prompt steps,
  **0 progressed**, prompt finished at 8.59 s while the decoder ended at 7.69 s.
* Two `check-offline-tests.sh` runs exposed the existing `test-generate-models` random-seed flake:
  `test-llama-context` (`kimi-k3-moe.gguf` replay nmse 0.000206) and `test-recurrent-state-depth`
  (`n_rs_seq=8` max diff 1.12504e-05); both passed on the next draw before the seed fix.

## Fix

* **Block `0016`, `tools/server/server-context.cpp`**: when `whole_room = (room / n_ubatch) * n_ubatch` is 0,
  fall back to `std::min(n_prompt_budget, room)` (the reporter's local fallback); when one whole ubatch or
  more fits, the r540 whole-ubatch alignment is unchanged.  This trades solo ubatch segmentation for progress
  only in the `room < n_ubatch` case, as the reporter noted.
* **Block `0019`, `ggml/src/ggml-backend.cpp`**: remove the unconditional copy after the user-input
  `if/else` (both arms already copy/enqueue their own).
* **Block `0012`, `tests/CMakeLists.txt`**: `test-generate-models` passes `-s 1` to `test-llama-archs`, so
  the generated fixtures are deterministic (`check-offline-tests.sh` now passes with only the four
  environment exemptions).

## Gate and results

`scripts/gate-prefill-progress.sh` (gate 72) pins the `-b == -ub` shape and asserts:
the prompt spans multiple steps; the `-lv 5` census has contended prompt steps with `budget > 0` and
`added > 0`; the prompt finishes while the decoder is still generating; decode tokens continue after the
prompt's first token; no abort/GPU fault.  `--self-test` against a saved pre-fix server rejects it on the
three progress checks.

* Fixed gate: **PASS 7/7** (4B, 5 contended steps all progressed, prompt done 2.63 s vs decoder end 8.77 s).
* Pre-fix `--self-test`: rejected (101 contended steps, 0 progressed, prompt done 8.59 s vs decoder end
  7.69 s).
* Reporter-shaped 27B fixed run: `budget = 4092, added = 4092, batch = 4096 / 4096`, TTFT 7.07 s, prompt
  done 8.13 s while decoder ran to 9.81 s.
* `gate-two-lane-prefill.sh` **PASS 15/15** (engaged text `86b7f9b5aa80`, GPU journal clean).
* Other release gates: `validate-set.sh` OK, `all` build clean, `check-shlib-symbols` 16/16,
  `check-gen-docs` ok, `check-offline-tests` PASS, `gate-prefill-fairness`/`duty`/`park-idle-slots`/
  `ckpt-reuse`/`kv-admit`/`cache-ram --quick`/`server-text-reuse` PASS, `gate-prefill-logits` 0.000017 /
  99.922 %, coherence 4B Q8_0 `7e6229b260f6` (1 GPU and 3-GPU tensor), 27B `d45e2221805a`, GPU journal clean; cross-arch `gate-prefill-progress.sh` PASS 7/7 on gfx1151 (`halo`, 4B) and gfx1100 (`fingon`, 9B).

## Records

`WORKLOG.md` 261216.005; `patches/README.md` 261216.005; `INVARIANTS.md` r545; `CONTRIBUTORS.md` (issue
#547); `MANIFESTS.md` gate 72; `scripts/README.md`; `benchmarks/2026-12-16-issue-547-mixed-slot-prefill.md`.
