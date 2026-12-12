# win32-wddm-moe-cache-defaults-r493 — PROMOTED (r493, contributor PR #484)

**Status: landed.**  The submission in this directory is the record of what was reviewed, not something to apply.
The shipped content is in blocks `0001`, `0007` and `0008` (`patches/`), the engineering facts are `INVARIANTS.md`
r493 item 1-4, and the dated narrative is `WORKLOG.md` 261212.001.

| file | what it is |
|---|---|
| `SUBMISSION.md` | the contributor's campaign README from PR #484, **verbatim** (it names the r491 baseline and their Windows arms; both are theirs and unchanged) |
| `0001-win32-wddm-moe-cache-slab-and-shared-aperture-cap.patch.AS-SUBMITTED` | the patch the PR carried, verbatim and **never applied** — the delivery's tree is the one under `patches/` |
| `RESOLUTION.md` | what shipped, what the review changed, and why |

The contributor's own Windows arms are recorded as **theirs** (Windows 11, 2 x R9700 32 GiB, 64 GiB host, ROCm
10.0): the three-arm ablation (slab crash 11.8 s / pool crash 26.3 s / default pass 17.4 s), the bit-exact greedy
parity against a manual reference, and the 2-GPU regression check.  Nothing in this repo can build or run the
change, so the evidence model is the r479 one: the preprocessor proves Linux neutrality, and the behavioural
arms are the contributor's.

**Why it was promoted anyway:** the crash is reachable out of the box on Windows (`-ncmoe 48`, the delivery's own
default path for a host-offloaded MoE), it is a hard process death rather than a slow path, and the two changes
that carry the fix are the platform's own figures -- no tuning guess enters the delivery (the 70 % default is the
measured margin, see `RESOLUTION.md`).
