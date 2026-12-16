# LEDGER — one row per hop

The record of the climb. A hop is closed only when its row is complete (`PROCEDURE.md` §8).

**Policy: the gate ladder runs at the end of EVERY hop.** Every PASS is recorded against the TREE
(`scripts/gate-evidence.sh record --tree <tree>`), so a later release re-runs only what the tree owes.

**Columns.** `guard` = `preserve.py`'s verdict (`PASS` / `LOST:n`). `coherence` = the same-seed greedy text
hash versus the previous hop's tree, or `MOVED` + the gate that sanctioned it. `re-cut` = `–` (no structural
stop) / `set==carry` / a defect reference. `gates` = the spine gates this hop ran.

| hop | carry range | commits | carry tree | guard | build | coherence | re-cut | gates | status |
|---|---|---|---|---|---|---|---|---|---|
| **HOP-0** | baseline `5c0a68813` (r545) | – | `263860ad` | PASS | ok (`all`) | `1c5d32ac537d` (4B Q8_0 3-GPU baseline) | – | baseline only | **DONE** 2026-12-16 |
| **HOP-1** | `8e821c729..f45516e90` | 20 | – | – | – | – | – | – | **NEXT** |
| **HOP-2** | `f45516e90..8b8662c37` | 25 | – | – | – | – | – | – | |
| **HOP-3** | `8b8662c37..f98f290aa` | 30 | – | – | – | – | – | – | |
| **HOP-4** | `f98f290aa..482857768` | 30 | – | – | – | – | – | – | |
| **HOP-5** | `482857768..757b728aa` | 35 | – | – | – | – | – | – | |
| **HOP-6** | `757b728aa..e578dffa8` | 35 | – | – | – | – | – | – | |
| **HOP-7** | `e578dffa8..e68935ee8` | 35 | – | – | – | – | – | – | |
| **HOP-8** | `e68935ee8..f6b187654` | 30 | – | – | – | – | – | – | |
| **HOP-9** | `f6b187654..f5b4584c7` | 25 | – | – | – | – | – | – | |
| **HOP-10** | `f5b4584c7..c873d177e` | 35 | – | – | – | – | REQUIRED | – | |
| **HOP-11** | `c873d177e..191ce2bbe` | 30 | – | – | – | – | – | – | |
| **HOP-12** | `191ce2bbe..c4b6890f8` | 18 | – | – | – | – | REQUIRED | – | |

---

## HOP-0 — baseline (r545, `5c0a68813`)

| item | value |
|---|---|
| delivery release | `v20-8e821c729-r545` |
| delivery base / tip / tree | `8e821c729` / `5c0a68813` / `263860adbb3ed340387c919573c44a448387682d` |
| blocks | 21 default = 20 official (`0000`–`0019`) + temporary `0300`; optional none |
| new upstream snapshot | `c4b6890f8` (`origin/master`, 2026-12-16) |
| delta to carry | 348 commits, 1 535 files, +243 228 / −36 857 |
| shared files / collision commits | 146 / 201 |
| wholesale-merge conflicts | 53 content + 2 modify/delete (`fusion.cu`, `fusion.cuh`) |
| delivery repo branch | `rebase-261216` (keep `main` stable; merge at the end) |
| `~/llama.cpp` at open | branch `rdna-boosts`, tip `5c0a68813`, working tree clean |

**Baseline verification (2026-12-16, gfx1201 / ROCm 10.2):**
- `~/llama.cpp` `master` ff'd to `origin/master` `c4b6890f8`; `rebase-261216/up` = snapshot;
  `rebase-261216/carry` = `5c0a68813` (tree `263860ad`); working tree clean.
- `~/bin/build-llama-rocm` (the `all` profile) — **ok** (warm, exit 0).
- coherence (same-seed greedy, 4B Q8_0, `HIP_VISIBLE_DEVICES=0,1,2 -sm tensor`, seed 42, temp 0) — `1c5d32ac537d`.
- `wip/upstream-rebase-261216/tools/preserve.py --before 8e821c729 5c0a68813 --after 8e821c729 5c0a68813`
  — **PASS** (7 733 FA instances, 1 187 added files, 19 CLI options, 196 `#define`s, 615 env vars; 24
  pre-existing unreachable tile instances reported as dead weight, unchanged).
- `scripts/check-gpu-faults.sh --log` — clean.
