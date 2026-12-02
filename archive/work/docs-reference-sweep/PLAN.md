# PLAN — the `INVARIANTS.md` reference audit + condense (triage and decision register)

`TODO` **#420**, campaign README §3 step 1.  Written after the inventory re-run and used as the decision register
for the edits; the outcome columns are what the shipped pass did.

## Inventory (re-measured 2026-12-02, before the edits)

| class | measured | the campaign README said |
|---|---|---|
| size | **5 546 lines, 130 `## rNNN` headings** (47 of them `-wip`), trailing r409 | 5 546 lines / 96 records — the line count was right, the record count was not |
| `patches/README.md` block pointers | **36** (3 layer-numbered, 4 the two-arm server, the rest pre-r383 feature numbers) | 36 |
| gate ids | 14 distinct; every one resolves once the numbered list, the table rows and the `**Gate N**` paragraphs are all read — **except `48` used for the offline-tests gate**, which is gate 49 | 7 "do not exist" (mostly a parse artefact of the numbered list) |
| `rNNN` with no own heading | 42 as measured; **20 of them were full facts folded as bullets** (`r331`-`r337` under r329; `r360`-`r367` under r359; `r376`-`r381` under r359/r375) | 42 |
| moved paths | `wip/host-pool-speed` → `archive/work/host-pool-speed`; `scripts/ui-dist-cache.sh` retired | same |
| `§` pointers | all resolve (against GREEDY-PURITY's headings + index rows, and ENV/DIAG's headings) | all clean |

## Decision register

| item | decision |
|---|---|
| 36 `patches/README.md` block pointers | retarget to `archive/docs/patch-notes-history.md` (r382 block section); headers that are prescriptive name the current layer (`0000`-`0017`), and "block 17" always names the thing (the two-arm server / TQ `0009` / optional `0101` / `0017`) |
| `r331`, `r332`, `r334`, `r335`, `r336`, `r337` (bullets under r329) | **promote** each to its own `## rNNN` record — each carried rules of its own, and `r336` carried seven |
| `r360`-`r367` (bullets under r359) | **promote** to their own records; `r362`'s two bullets and `r367`'s two bullets stay one record each (same revision, one subject each) |
| `r376` (×2), `r377`, `r378` (×2), `r379`, `r380`, `r381` (×2) (bullets) | **promote** to records; the two `r376` findings and the two `r378` findings share one record apiece |
| the four `## r400` headings | **one `## r400` record with four numbered facts** (one record per revision; nothing is renumbered) |
| `r300` (no record anywhere) | leave as a provenance label (`r300's b ≈ 196 ms`, `r300/r301's cap`); the fact is carried in `r301`'s record and in `WORKLOG.md` 261116.007 |
| `r330` (absent) | nothing cites it as a pointer; leave absent — no fact to recover |
| other pre-`r299` `rNNN` (35) | provenance labels inside a record (`r284's near-tie`, `default since r273`, `from r294 to r336`); kept as labels, per the campaign's rule.  The one dead *pointer* (`the r289 review`) is now ``WORKLOG.md` r289 review` |
| `gate 48` (offline tests, r374) | **corrected to gate 49** (`Gate 48` is the r371 shexp-down gate); the r371 record keeps 48 |
| `wip/host-pool-speed` | retargeted to `archive/work/host-pool-speed` |
| `scripts/ui-dist-cache.sh` | the path-shaped pointer removed; the fact ("the mirror was retired") kept as ``ui-dist-cache.sh`` |
| condense | every record to point form: changed thing, numbered facts with their measurements, one `Record:` line; narration that `WORKLOG.md` already holds is dropped; no measured token lost (checked mechanically) |

## Outcome

| measure | before | after |
|---|---:|---:|
| lines | 5 546 | **1 706** (-69 %) |
| records | 130 | **149** (20 promotions, four r400 headings collapsed into one revision record) |
| `Record:` lines | mixed (several records had none) | **149 = one per record** |
| measured tokens (numbers + hashes) | — | **0 missing** (`check-facts.py --whole` against the pre-pass file) |
| verifier (§4) | — | **all six counts 0**; record-shape violations 0 (`verify-invariants.py`) |
