# RESOLUTION — promoted into block `0002` at r479 (`v19-8e821c729-r479`)

**Outcome: PROMOTED, with two additions by this repo.**  The submission (this directory's `README.md` and
`0001-win32-wddm-ar-single-chunk-smart-flush.patch`) was merged as its own commit (`9c930bcd`, author
`yikuaier <445078388@qq.com>`, PR #473), then folded into the delivery as an amendment to **block `0002`** — the
block the submission names, and the block that already carries r466's multi-chunk half of the same fix.

## What shipped

The two hunks as submitted, unmodified:

1. `ggml_cuda_ar_pipeline` gains a Windows-only per-shape warmup table (`win32_warm[16]`, `win32_warm_n`,
   `win32_last_ne`);
2. the `#ifdef _WIN32` queueing site at the end of a chunked all-reduce stops being multi-chunk-only: it also
   queues every rank at a **prefill-sized** shape (`ne > 65536`), at a **shape transition** (`ne != win32_last_ne`),
   and at the **first 256 AR calls of each small shape** — so steady-state decode and <= 6-token MTP verify batches
   stay flush-free.  The r466 condition is a strict subset of the new one, so the multi-chunk case cannot regress.

Plus two additions of ours, both inside the same `#ifdef _WIN32` regions:

* **`GGML_CUDA_AR_WIN32_FLUSH=0`** restores the r466 rule *exactly* (a multi-chunk AR queues the ranks and nothing
  else), read once at pipeline init.  This is the A/B arm for the policy above, and the only way to grade it on the
  one platform that compiles it;
* **the flush census**: `-lv 4` names the policy once at init and prints
  `Windows WDDM queueing: policy=heuristic, N flush(es) over M AR call(s), K small shape(s) tracked` at teardown.
  The shape history is a heuristic, so two arms that both silently stopped flushing read the same text; the census
  is the non-vacuity check, exactly as it is for every fusion in this delivery.

Neither addition changes the arithmetic, and neither is reachable on Linux (`DIAGNOSTIC.md` §6).

## What this change does and does not cover

The submission is titled a deadlock fix and its measurements support that **on the window it targets**.  The
invariant a spin barrier needs is *every rank's launches are submitted before the host can block*
(`INVARIANTS.md` r466 item 2); r466 establishes it at graph end and at the top of `ggml_backend_meta_synchronize`,
and this change establishes it at the shape boundaries above.  It does **not** establish it at the blocking site,
so a mid-graph block on one rank in flush-free steady state is still uncovered.  The mechanism-level answer is to
flush where the block happens (the compute pool's allocation path, the synchronous copies), which is a follow-up
and is recorded as such in `INVARIANTS.md` r479 item 2.  The `65536` / `256` / `16` constants are sized for
`n_embd = 5120` (13 tokens = 66 560, verified against `Qwen3.8-27B`, arch `qwen35`, `embedding_length 5120`,
`block_count 65`); a run with more than 16 distinct small shapes reverts to flushing every call for the shapes it
cannot track — the safe direction, visible in the census, at the ~36 % that flushing everything costs.

## What was measured here (gfx1201, ROCm 10.2) — and what cannot be

**Nothing on this box compiles the change.**  The two hunks plus the additions are 100 % inside `#ifdef _WIN32`, so
the evidence this repo can produce is neutrality plus compilation of the Windows branch:

* the translation unit's **preprocessed token stream is identical** before and after, in **both** the host and the
  device pass; the only difference that reaches the compiler is `__LINE__`, i.e. the line number this TU's
  `CUDA_CHECK`/`GGML_ASSERT` messages print, shifted by the lines inserted above each of the 102 sites
  (masking the file name and that number makes the two preprocessed outputs byte equal);
* the object file's `.text` confirms it: every host-code difference is a `movl $0xNNN, %ecx/%esi` immediate (a
  relocated line-number argument and nothing else);
* `clang -D_WIN32 -U__linux__ -fsyntax-only` on the patched TU: **0 errors, 0 diagnostics from this file**, which
  is the only compile check available for the Windows branch without an MSVC/Windows-HIP host;
* the whole set builds at the tip (`~/bin/build-llama-rocm`, the `all` profile).

The submission's own Windows numbers (76.9x on the reported first-prompt stall, `0` AR warnings, bit-identical
greedy sha256 against a copy-engine reference, and the neutrality arms on 1 GPU, `-sm layer`, `-np 2`) are theirs
and are in the `README.md` in this directory.  No Windows host exists in this repo's validation set, which is the
same evidence model r466 shipped under (`INVARIANTS.md` r466 item 5).

Record: `WORKLOG.md` 261211.004; `INVARIANTS.md` r479; `patches/README.md` block `0002`; `DIAGNOSTIC.md` §6;
`CONTRIBUTORS.md` (@zhq445078388, co-author).
