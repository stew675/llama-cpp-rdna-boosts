# utilities — measurement and reporting tools

Tools that measure or report on this stack. **Nothing here is part of the delivery set** in `patches/`,
nothing here is applied by `scripts/apply-all.sh`, and nothing here is covered by the release gates.
They are consumer- and maintainer-facing diagnostics: they read, they measure, they write a report, and
they change nothing.

| tool | what it answers |
|---|---|
| [`storage-oracle/`](storage-oracle/) | Given a model file, which `--load-mode`/`--lazy-mode` should you use on the device that file lives on — and which configurations should you avoid? Measures the file (band map, cold per-page latency for `O_DIRECT`/buffered/`mmap`, sequential throughput, idle-gap wake cost, cold reads under a stream, page-cache residency, RAM/`RLIMIT_MEMLOCK` budget), writes a markdown report with the measurement behind every verdict, and can verify the prediction against `llama-cli` head-to-head. |
| [`model-scan/`](model-scan/) | Does a model file carry data its loader never reads (an appended payload, non-zero padding, encoded metadata), and does its chat template carry a shell command — **before** the model is loaded? A standalone pre-flight check ported from contributor PR #419 -- the delivery also carries the same checks in-engine since r469 (block `0018`; opt-in with `--model-scan` / `--chat-template-scan` since r472) -- with the tail read bounded at 1 MiB, the promotion's four metadata rules, and the template half as an explicitly-labelled static lint. Exit-code verdict, `--json`, a whole-tree `--corpus`, and `scan-then-run` as a wrapper. |
| [`h2d-latency/`](h2d-latency/) | What the host->device path costs in **microseconds** at the sizes a model actually moves (4 KiB to 512 MiB, pageable and pinned), plus the 4-byte round-trip latency floor. The delivery's own calibration reports one number, bandwidth at 512 MiB; the staged fill issues ~11 000 DMAs of ~1.9 MB per 8192-token ubatch and the gather reads ~0.5 MB per expert, so the 64 KiB and 1 MiB rows are what separate two boxes with similar bandwidth (issue #368). One file, `hipcc`, no model, no root. |
| [`ballast/`](ballast/) | Hold host RAM or GPU VRAM to emulate a smaller box or card: `ballast` allocates and `mlock`s a chosen (fractional) GiB of host RAM outside the target cgroup (e.g. 31 / 32.4 GiB on the 93 GiB box for a 59 GiB field box), and `gpu-ballast` holds a fixed GiB or `--leave-free <GiB>` on one HIP device (pin with `HIP_VISIBLE_DEVICES` or `-d`, re-touches on driver eviction, frees on SIGINT/SIGTERM). Used by the 56 GiB rig and `scripts/gate-host-read-transport.sh --with-starve`. |
| [`mtp-vocab-oracle/`](mtp-vocab-oracle/) | Given a GGUF model and a device count, what should `--spec-draft-mtp-vocab` be — or should there be no subset? Reads the LM head's rows/quant/bytes per row, the tokenizer merge-order guard and r623 script buckets, a `d2t`-trimmed head's mapped ids, and prints candidate `N` values with script coverage/fallback risk, subset MiB mirrored per device, per-device MiB saved and the `N * n_devices < head rows` width rule. Reproduces the campaign optimum (`N=98304` on one device for Qwen4-35B-A3B, no subset at three) and says `UNKNOWN` rather than guessing on a file it cannot analyse; read-only, no model load, no root. |

Adding a tool here:

- it must be read-only (measure, never tune or apply), need no root, and leave the machine as it found it;
- it must print the numbers it decided from, and say `UNKNOWN` rather than guess when it cannot measure;
- it gets its own sub-directory with a `README.md`; a committed example output is welcome
  (`storage-oracle/EXAMPLE-REPORT.md`);
- if what it measures turns out to matter to the delivery, the *finding* goes to `INVARIANTS.md` and the
  dated record to `WORKLOG.md` — the tool stays here.
