# work/ — per-hop scratch

Scratch space for one hop's artefacts: the `git merge-tree` conflict dump (`hop-<N>-conflicts.txt`), the
`preserve.py` output, A/B records and census logs quoted in a `LEDGER.md` row.

**Nothing here is part of the delivery and nothing here is a record.** A result that matters is written into
`LEDGER.md` (the number) and, if it outlives the campaign, `TODO.md` or `INVARIANTS.md` (the fact). This
directory may be emptied at any hop boundary.

Do **not** put a large artefact here. A prefill-logit KLD base is 1-5 GiB and `/tmp` is tmpfs on every box
here; gate bases go to `~/.cache/rdna-boosts/gates` (the gate's own default).
