# PR #634 — windowed KV slot restore at the VRAM limit (r631, block 0014)

## Submission and assessment

Contributor PR #634 (`@briansp2020`, base r626) reported that with `--kv-window`, restoring a long
slot/state while two deep conversations share a full card refuses writes ("a write outside the KV
region's mapped extent; refusing the access") and changes the restored replies.  Their diagnosis is
correct: `state_read_data` decides each write's backing from the current spill boundary, which only a
batch's `apply()` advanced, so a restore wrote every restored cell into new VRAM after the pools/slab
had taken the free bytes; `init_tensor` committed only W cells though the graph's padded `n_kv` and
map-unit rounding make the steady span `ceil((W+pad)*nb1/unit)+1` units; a slide at the limit also
needs the quarantine hold and new physical to coexist (a one-unit slide reserve); and the stage mirror
must be invalidated by restore writes (r630 already covers region writes).

The submission is accepted, with these adaptations:
* `state_read_data` calls the current `grow_regions(n_kv, n_kv_used, first_written)` signature with the
  default `first_written`, after computing the parked-aware used extent over all streams.
* The steady window commit takes the real graph pad from the existing `LLAMA_KV_N_PAD_MIN` and
  `LLAMA_KV_N_PAD_PREFILL` (default 8192 on a multi-device split), clamped to each tensor's own stream
  extent.  (The submission's fixed 512-cell pad covered the single-GPU shape only.)
* The one-unit slide reserve is refcounted per device and released with the last windowed region; the
  submission kept it for process life.
* The submission's `kv_region_stage_note_write` helper was dropped as redundant with r630's region-write
  invalidation; `<atomic>/<mutex>` are added in block 0014 and block 0016 keeps `<set>/<utility>`.
* The `LLAMA_KV_REGION_DEBUG` grow line logs a slide when `mapped_host` changes even if the mapped total
  does not (a pre-committed flip), so the window gate's `of which host` census is not vacuous.
* Gate coverage added to `scripts/gate-kv-residency.sh` (window-restore arms).

## Repro and fix on this box (Linux gfx1201 / ROCm 10.2, 1 x R9700)

`llama-server -m Qwen3.5-4B-Q8_0.gguf -ngl 99 -fit off -c 32768 --kv-window 8192 -ctk q8_0 -ctv q8_0
-fa on -b 2048 -ub 512 -np 1 --cache-ram 0 --slot-save-path ... -lv 4`; save a 24 392-token slot in one
server; in a fresh server warm + erase, start a ctypes HIP holder leaving 64 MiB free, restore slot 0,
then send the saved prompt + a question with `cache_prompt:true`.

| arm | refused writes / error lines | restore time | reference prompt_n/sha | restored prompt_n/sha |
|---|---:|---:|---|---|
| stock r630 (`bin-r630`) | 14 / 28 | 5.20 s | n/a (restore broken) | n/a |
| r631 (this change) | **0 / 0** | **0.18 s** | 24392 / `605ada875848` | 19 / `605ada875848` |

The gate's `rrestore` arm asserts the same under `RESTORE_RESERVE_MIB=64`: holder held 27 546 MiB,
restored 24 392 tokens, 0 refused writes/map failures, restored request evaluated 19 tokens (cache hit)
and greedy hash `605ada875848` equals the no-window fresh-prefill reference.

## Gate evidence (tree `42078957f5d2e2ed31a034f92b5c5f887795e000`, tip derived `a83ac4f17`)

* `scripts/gate-kv-residency.sh --window-only` **PASS** gfx1201: selftest, window arms
  `wref == wres == wspill be904e86f248` (wspill host 64 MiB), restore arm PASS (above), stage arms
  `sref == shsa == ship 865b41ce941e`, sstale request 1 `10cb3f2e2d08` / request 2 `840dcf2d9f8c`
  ref == stage, `staged N>0`, `faults 0`, `bad 0`, GPU journal clean.
* `scripts/gate-kv-window-split.sh` **PASS** (3-device small `057ea27b1009`, 2-device 27B
  `7a7430617465`, uneven split, MTP acceptance `0.40476`, `big2` c=1048576, single-device and fit arms;
  padded multi-device commit fits all arms, GPU journal clean).
* `scripts/validate-set.sh` PASS; whole-set `all` build rc 0; `check-gen-docs.sh` PASS;
  `check-shlib-symbols.sh` 16/16; `test-kv-cache` PASS; canonical `gate-prefill-logits.sh`
  **0.000000 / 100.000 %**; coherence Qwen3.5-4B Q8_0 3-GPU tensor `100 chars sha=1c5d32ac537d (A/B equal to r630)`.
* Cross-arch: gfx1100 (`fingon`) build rc 0, `test-kv-cache` PASS, coherence 9B `116 chars sha=0fcee4c7c9cb`,
  `gate-kv-residency.sh --window-only` PASS with `MODEL_WIN=Qwen3.5-9B-Q8_0` (restore held 15 732 MiB,
  restored 24 392 tokens, ref == restored `6cdf9720a759`, 0 refused writes); gfx1151 (`halo`) build rc 0,
  `test-kv-cache` PASS, coherence 4B `111 chars sha=7e6229b260f6`.
