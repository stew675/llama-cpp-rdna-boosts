# LEDGER — one row per hop

The record of the climb. A hop is closed only when its row is complete (`PROCEDURE.md` §8).

**Policy: the gate ladder runs at the end of EVERY hop.** Every PASS is recorded against the TREE
(`scripts/gate-evidence.sh record --tree <tree>`), so a later release re-runs only what the tree owes.

**Columns.** `guard` = `preserve.py`'s verdict (`PASS` / `LOST:n`). `coherence` = the same-seed greedy text
hash versus the previous hop's tree, or `MOVED` + the gate that sanctioned it. `re-cut` = `–` (no structural
stop) / `set==carry` / a defect reference. `gates` = the spine gates this hop ran.

| hop | carry range | commits | carry tree | guard | build | coherence | re-cut | gates | status |
|---|---|---|---|---|---|---|---|---|---|
| **HOP-0** | baseline `fe15904dd` (r578) | – | `a3a3593e` | pending | pending | pending (4B Q8_0 3-GPU baseline) | – | baseline only | **OPENED** 2026-12-20 |
| **HOP-1** | `c4b6890f8..4e3b93a46` | 15 | — | — | — | — | – | — | **PENDING** |
| **HOP-2** | `4e3b93a46..b8d32bd4f` | 15 | — | — | — | — | – | — | **PENDING** |
| **HOP-3** | `b8d32bd4f..be2804a4b` | 15 | — | — | — | — | – | — | **PENDING** |
| **HOP-4** | `be2804a4b..f6caa9ecb` | 15 | — | — | — | — | – | — | **PENDING** |
| **HOP-5** | `f6caa9ecb..611fd6b58` | 15 | — | — | — | — | – | — | **PENDING** |
| **HOP-6** | `611fd6b58..3fc1b0741` | 8 | — | — | — | — | – | — | **PENDING** |
| **HOP-7** | `3fc1b0741..e3f4539a8` | 7 | — | — | — | — | **REQUIRED** | — | **PENDING** |
| **HOP-8** | `e3f4539a8..58a8fd55d` | 15 | — | — | — | — | check | — | **PENDING** |
| **HOP-9** | `58a8fd55d..b1c080690` | 15 | — | — | — | — | – | — | **PENDING** |
| **HOP-10** | `b1c080690..67c5ad3dd` | 15 | — | — | — | — | – | — | **PENDING** |
| **HOP-11** | `67c5ad3dd..1e74fb875` | 15 | — | — | — | — | – | — | **PENDING** |
| **HOP-12** | `1e74fb875..18e1bd7e5` | 15 | — | — | — | — | **REQUIRED (final)** | — | **PENDING** |

---

## HOP-0 — baseline (r578, `fe15904dd`)

| item | value |
|---|---|
| delivery release | `v20-c4b6890f8-r578` |
| delivery base / tip / tree | `c4b6890f8` / `fe15904dd` / `a3a3593e124da0a268aa9204b3b6b0159d003837` |
| blocks | 21 default = 20 official (`0000`–`0019`) + temporary `0300`; optional none |
| new upstream snapshot | `18e1bd7e5` (`origin/master`, 2026-12-20, `18e1bd7e513971330432b4d0f5b217cf5237dbc1`) |
| delta to carry | 165 commits, 688 files, +59 594 / −28 654 |
| shared files / collision commits | 108 / 99 |
| wholesale-merge conflicts | 30 = 29 content + 1 modify/delete (`tests/test-backend-ops.cpp`) |
| delivery repo branch | `rebase-261220` (keep `main` stable; merge at the end) |
| `~/llama.cpp` at open | branch `rdna-boosts`, tip `fe15904dd`, working tree clean |

**Setup done at open (2026-12-20):**
- fetched `origin/master` (`c4b6890f8..18e1bd7e5`, 165 commits), ff'd local `master` to `18e1bd7e5`;
- created `rebase-261220/up` = `18e1bd7e5` (pristine snapshot) and `rebase-261220/carry` = `fe15904dd`
  (the r578 delivery tree, clean); `rdna-boosts` untouched at `fe15904dd`;
- generated `CONFLICT-MAP.tsv` (108 shared files), `HOP-PLAN.tsv` (165 commits, 12 hops),
  `work/wholesale-merge-conflicts.txt` (30 conflicts) with `tools/scope.py`.

**Baseline verification still owed at the start of the first HOP-1 session:**
- `~/bin/build-llama-rocm` (the `all` profile) on `rebase-261220/carry` at `fe15904dd` — record the build
  result and the coherence hash (`llama-cli` 4B Q8_0, `HIP_VISIBLE_DEVICES=0,1,2 -sm tensor`, seed 42,
  temp 0, no `-lv`, hashed with `scripts/extract-generated.py`);
- `tools/preserve.py --before c4b6890f8 fe15904dd --after c4b6890f8 fe15904dd` (run from `~/llama.cpp`) to
  record the delivery's owned-surface baseline.

---

## HOP-1 … HOP-12 — carry notes

*(Appended per session. Record: range, carried commits/skips, per-file conflicts and resolution class, guard
verdict, build result, coherence hash, gates and evidence records, re-cut set/carry tree and checksum checks,
and any decision or owed measurement.)*
