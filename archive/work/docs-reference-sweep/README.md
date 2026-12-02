# docs-reference-sweep — `INVARIANTS.md` reference audit + condense

**Status: DONE (2026-12-02, `WORKLOG.md` 261202.015).**  Part 1 (`GREEDY-PURITY.md`) is `WORKLOG.md` 261202.014.
This campaign is `TODO` **#420** (closed; the number stays as a handle).  Nothing here is in `patches/`; it is
documentation maintenance and no gate moves.  **Outcome:** `INVARIANTS.md` 5 546 -> **1 706** lines, 130 -> **149**
records (no revision renumbered; 20 bullets promoted to records, four `r400` headings collapsed into one revision
record), every measured number/hash preserved (`check-facts.py --whole` reads zero missing), and the six counts of
§4 read **0** (`verify-invariants.py`).  The triage/decision register is [`PLAN.md`](PLAN.md).

**One line.**  `INVARIANTS.md` is the engineering-facts contract, but it has drifted into essays with dead
pointers: fix the pointers (find the fact's home, else delete the pointer) and cut it back to sharp point form.

---

## 1. Why (measured, 2026-12-02 — do not re-derive)

The rulebook pass found the same disease in `GREEDY-PURITY.md` and fixed it there: block numbers were added,
removed, merged and **reused** over the set's history, so a bare number no longer names one thing.  `INVARIANTS.md`
has the same problem plus three of its own:

| what | measured |
|---|---|
| size | **5 546 lines, 130 `## rNNN` headings** (47 `-wip`; 121 distinct tags), `r293`-`r409` — most records are multi-paragraph narratives.  *(The initial count of 96 was wrong; re-measured before the pass.)* |
| oldest record | **`r299`** at the top of the file (records are roughly newest-first, then appended); everything cited below `r299` has **no record anywhere in the repo** |
| `patches/README.md` block pointers | **36** — 3 already name a layer (`0001`, `0006`, `0014`), 4 are "block 17" (the two-arm server, withdrawn), the rest are **pre-r383 feature-block numbers** whose notes moved to `archive/docs/patch-notes-history.md` at the r383 restructure |
| `MANIFESTS.md` gate ids | 14 distinct; **`1b`, `28`, `36`, `37`, `40`, `43` and a bare `5`** do not appear as `gate N` in `MANIFESTS.md` |
| `rNNN` mentions with no record | **42**: 35 predate the oldest record (`r102`..`r292` — their facts are only in `archive/worklog/` and `archive/docs/patch-notes-history.md`); `r300` and `r330` are **absent entirely**; `r331`, `r332`, `r334`-`r337` exist only as tagged bullets **inside the `r329` record** |
| record SHAPE | not one record per revision: the `r329` record carries six other revisions' facts as bullets (`(r331`, `(r332`, `(r334`-`(r337`), and the 5546 lines are mostly mechanism narration that `WORKLOG.md` already holds |
| moved paths | `wip/host-pool-speed` → `archive/work/host-pool-speed`; `scripts/ui-dist-cache.sh` no longer exists |
| already clean | 22 `GREEDY-PURITY.md` § pointers and 21 `ENVIRONMENT.md`/`DIAGNOSTIC.md` § pointers all resolve; no missing `benchmarks/` or `archive/` path beyond the two above (`common/`, `ggml/`, `src/`, `tests/`, `tools/` paths are the **fork's** and are expected to be absent here) |

The rulebook's own six dead `INVARIANTS.md` `rNNN` pointers (`r218` `r221` `r268` `r269` `r270` `r282`) were
**removed** in 261202.014 by exactly the rule this campaign applies — nothing was lost, because the entry itself
plus its `WORKLOG.md`/`benchmarks/`/archive record still carries the finding.

## 2. The contract this file must end up keeping

* **One record per revision**, tagged `## rNNN`, the tag stable forever (dozens of docs cite `INVARIANTS.md` rNNN).
  Never renumber, never merge two revisions into one record, never delete a record whose facts exist nowhere else.
* **Point form.**  A record is: the changed thing, the numbered facts a future change must respect (one fact per
  line, each with its measurement), and one `Record:` line naming `WORKLOG.md` + the `benchmarks/`/archive record.
  The narrative — how it was found, the false trails, the box state — belongs to `WORKLOG.md` and `benchmarks/`,
  not here.
* **No fact may be dropped, only relocated.**  Before deleting a sentence, confirm its content is already in
  `WORKLOG.md`/the `benchmarks/` record/`patches/README.md`; if it is not, it stays (shortened) or it moves to the
  record this file points at.  **Numbers and hashes are the point of the file** — keep every measured value.
* **A pointer either resolves or is not written.**  Block numbers resolve per `GREEDY-PURITY.md`'s *Block
  numbering* note (r383 layers current; r288-r382 feature blocks map to layers, and their per-feature notes are in
  `archive/docs/patch-notes-history.md`); "block 17" is never written bare.

## 3. Order of work (each step is independently reviewable)

1. **Triage, no edits.**  Re-run the inventory above (it is four greps) and write the finding list into this
   campaign's `PLAN.md` with one line per item: `fix → <target>` or `delete → <why>`.
2. **Pointers first** (they are objectively wrong, and cheap): block notes → the archive's r382 sections (or the
   current layer, where the record is prescriptive); "block 17" → optional `0101` / the two-arm server /
   the TQ block `0009` / today's `0017`, whichever the record means; gate ids → confirm against the gate script's
   own header **before** editing, then point at the gate that exists; moved paths → the `archive/work/` home.
3. **`rNNN` mentions.**  Three outcomes only: absorbed (point at the record that absorbed it), elsewhere (say
   "`WORKLOG.md` rNNN" / the archive), or gone (delete the clause — and if the clause carried a *fact* rather than a
   pointer, keep a one-line fact for it instead, with no record number).  A fact folded into **another** record's
   body (`r331`-`r337` under `r329`) either gets its own `## rNNN` record — the cheaper answer when it has rules of
   its own, which `r336` does — or is attributed to the record that carries it.
   **Do not touch** an intra-record revision mention that carries the record's own provenance ("from r294 to r336")
   — that is a label, not a pointer.
4. **Condense, record by record.**  Rewrite each record to point form.  Keep: the rule, each numbered fact, every
   measured number/hash, the `Record:` line.  Drop: restated context, "why this matters" paragraphs, mechanism
   narration already in `WORKLOG.md`, repeated gate lists (name the gate once).
5. **Verify, then record.**  One `WORKLOG.md` entry with the before/after line count and the per-class counts
   (pointers fixed / removed / kept-as-labels), plus `TODO` #420 closed.

## 4. Verification (build it, keep it in `archive/work/docs-reference-sweep/`)

A script, not a by-hand pass, asserting for `INVARIANTS.md`:

* every `GREEDY-PURITY.md` §N resolves to a rulebook row or heading (119 rows + 98 headings today);
* every `ENVIRONMENT.md`/`DIAGNOSTIC.md` §N resolves to a heading in that file;
* every `gate N` names a gate that exists in `MANIFESTS.md` or a `scripts/gate-*.sh`;
* every `patches/README.md` block id is either a current layer (`0000`-`0017`, `0300`, `0100`, `0101`) or an
  explicit r382 mapping;
* every `rNNN` cited is either a `## rNNN` heading, described inside a record, or explicitly attributed to
  `WORKLOG.md`/the archive;
* every `archive/`, `benchmarks/`, `scripts/`, `wip/`, `optional/` path exists;
* every record matches the point-form shape: a `## rNNN` heading, at least one numbered fact, exactly one
  `Record:` line.

Report the six counts.  **Done when all six read zero** (or every non-zero is a recorded, deliberate exception) and
the file is materially shorter.

## 5. Kickoff prompt (paste this into the new session)

> Session brief — audit and condense `INVARIANTS.md` (read `archive/work/docs-reference-sweep/README.md` first, then
> `TODO.md` #420).
>
> Context: `GREEDY-PURITY.md` was swept on 2026-12-02 (`WORKLOG.md` 261202.014) — index repaired, duplicate `§87`
> split as `§87`/`§87b`, one row corrected against its own entry, and every block pointer re-derived for the r383
> LAYER numbering, with the resolution rule stated in the rulebook's *Block numbering* note.  `INVARIANTS.md` is
> the same job on a bigger file, plus a condense pass.
>
> What is already measured (do not re-derive, see §1 of the campaign README): 5 546 lines / 96 records, oldest
> `r299`, and one record (`r329`) already carrying six other revisions' facts as bullets; 36 `patches/README.md`
> block pointers (3 layer-numbered, 4 = the two-arm server); 7 gate ids that do not exist; 42 `rNNN` mentions with
> no record of their own (35 pre-`r299`, `r300`/`r330` absent, `r331`-`r337` folded into `r329`); 2 moved paths; the
> `§` pointers are all clean.
>
> Do, in this order: (1) triage only, into `archive/work/docs-reference-sweep/PLAN.md`; (2) fix the pointers — a block note
> pre-r383 points at `archive/docs/patch-notes-history.md`'s r382 section (or the current layer where the text is
> prescriptive), "block 17" is never left bare, a gate id is confirmed against the gate script before it is
> written, a moved campaign points at its `archive/work/` home; (3) resolve every `rNNN` mention — absorbed by a
> record, attributed to `WORKLOG.md`/`archive`, or deleted with its clause (keep the *fact* as one line if the
> clause carried a fact, not a pointer), and leave intra-record provenance labels alone; (4) condense every record
> to point form — the changed thing, the numbered facts with their measurements, one `Record:` line — moving
> narration to `WORKLOG.md` only where it is already there, and **dropping no number or hash**; (5) build the
> verifier in §4 of the campaign README and get its six counts to zero.
>
> Rules that are not negotiable: never renumber or merge a `rNNN`; never delete a record whose facts are not
> recorded elsewhere; keep the file terse — it is sharp point form, not essays (target: well under half its
> current length, with no fact lost); do not add new facts; no patch, block, `release.json` or gate change; report
> findings before committing, and put the before/after counts in one `WORKLOG.md` entry that closes `TODO` #420.
