# `qwen4-pr33626` — the Qwen4 model family, as TEMPORARY delivery block `0301`

**Status: BUILT AND SMOKE-VALIDATED here; NOT yet in `patches/`.**  Held in `beta/` because the block has to be
cut against the tree the next release produces (the r420 re-base from the other development box), and this cut is
against **r419**'s tree.  The promotion (a block `0301` in `patches/`, `release.json` re-cut, docs) happens once
r420 is on `main`.

* 2026-12-03 — candidate cut against the r419 tree (`release.json.tree` = `d8332fad33…`), built, run on the R9700,
  neutrality-checked against the release tip.  Findings in *What is owed* below, none blocking.

## What it is

Upstream [`ggml-org/llama.cpp` PR #33626](https://github.com/ggml-org/llama.cpp/pull/33626) (`model: qwen4`,
squashed upstream as `74e7f44650e264c311e777cd894e24f9847dc050`, merged 2026-12-03).  It is what makes a Qwen4
checkpoint loadable and chattable at all:

| file | what it adds |
|---|---|
| `src/llama-vocab.cpp` | the `tokenizer.ggml.pre = "qwen4"` pre-tokenizer: QWEN35's pre-type with `ignore_merges` (Qwen4 hashes like Qwen3.5 but is tiktoken-encoded) |
| `src/models/qwen4exp.cpp` | the 40-layer `LLM_TYPE_35B_A3B` arch type, the dense (`n_expert == 0`) FFN path (tensor creation and graph builder), and the `n_ff / max(n_expert_used, 1)` guard |
| `models/templates/Qwen4-35B-A3B.jinja` | the Qwen4 chat template |
| `common/parsers/qwen3-coder.cpp` | Qwen4's compact `<think>…</think>` layout (no separators, detected by probing the template) and the `<|im_start|>tool` tool-response role |
| `tools/server/server-common.cpp` | `reasoning_effort: "off"` as a second spelling of `"none"` |
| `conversion/`, `gguf-py/` | the `Qwen4{,Moe}For{CausalLM,ConditionalGeneration}` registrations, the `tokenizer-compat/` vocab location, the `qwen4` pre-tokenizer inference, the dense `FFN_GATE/UP/DOWN` tensors |
| `tests/test-chat.cpp` | 145 lines of template/parser cases for the above |

## Why a block, and why TEMPORARY

The delivery's fork point (`release.json.base`) predates the upstream merge, so without this the set cannot load a
Qwen4 checkpoint at all — the release tip fails with
`error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'`.  Waiting for the weekly re-base is not
acceptable for this model.

`0300`-`0399` is the delivery's temporary range: a `03xx` block **is** in the default apply, is **not** counted in
`v<N>`, and is **deleted at the next upstream re-base** — which is exactly the lifetime this change wants, because
after the re-base upstream carries all of it.  So the overlay is one commit on top of the 19-block set, and its
removal later is `rm patches/0301-*.patch` plus a re-cut, with nothing else to unwind.

## The patch

`qwen4-pr33626.patch` — sha256 `7cf2c2840b9bd4b9ba419d462dafd3304379b9dbf8a88023c79705c9e2bb4125`, one commit,
9 files, **+462 / −17**.

Applied on the r419 default tree it produces tree **`687f847924a6ea567880d453f2229f2da0c7a06f`** (verified from a
fresh clone at `release.json.base` through `scripts/apply-all.sh --include-beta`, strict `git am`).

The commit is **authored by the PR's author** (`Xuan-Son Nguyen <son@huggingface.co>`) with upstream's
`Co-authored-by:` trailers preserved, per the credit policy: the block is whole-cloth their work.  The delivery's
contribution is the back-port below, recorded in the commit message.

## Back-port

The delivery tree is 102 upstream commits behind the PR's own base (`45b896262`), and block `0010` restructures
`src/models/qwen4exp.cpp` into a model class with sequence parallelism and a shared-loop MTP head.  Everything
except that one file 3-way merges cleanly.  Two adaptations there:

1. **the dense branch falls through to the MTP head** instead of `return`ing early.  Upstream creates the nextn
   tensors *outside* its `load_block`, so upstream's `return` is safe there; in this tree the MTP head is created
   further down the same loop, so a verbatim `return` would silently drop it for a dense Qwen4 file with an MTP
   block.
2. `n_ff_exp` keeps this tree's `std::max<int64_t>(n_expert_used, 1)` guard (same fix, already-present form).

## What is owed (findings, 2026-12-03 — none blocking)

1. **The dense path is untested.**  Every Qwen4 checkpoint here is the 35B-A3B MoE (`n_expert = 256`); there is no
   dense Qwen4 file on this box, so only the MoE path is exercised.  The dense path is the PR's code apart from
   adaptation 1 above.  Owed: a dense Qwen4 smoke run when a file exists.
2. **`reasoning_effort: "off"` is not exercised.**  The 2-line server change is ported verbatim; no arm in the
   checklist below reaches it except through the server's OAI endpoint.
3. **An upstream nit, not a delivery one:** the dense branch's tensor creation uses `hparams.n_ff(il)` while the
   graph builder calls `build_ffn(...)` with the same widths — consistent, but only reachable on a dense file, so
   it is read, not tested.
4. **First shape to print the expert-cache floor WARN.**  The 35B-A3B at `-ncmoe 40` on one card sizes the auto
   expert-cache arena at 5482.5 MiB against a 5875.2 MiB floor
   (`MOE_EXPERT_CACHE_MIN_MIB=0`, `_MIN_RES_PCT=18` of 32640.0 MiB host experts), so every load prints
   `alloc_all_locked: auto arena … is below the floor … continuing with the small arena`.  The run is correct and
   the message is the delivery's own (block 08/09), not the overlay's; it is recorded here because this is the
   first model shape on this box where the default floor sits above the auto arena.  A `TODO.md` row for the
   floor rule is the maintainer's call, not this block's.

## Promotion (the resumption, after r420 is on `main`)

**First, the question that decides everything: is r420's `release.json.base` at or after `74e7f4465`?**  If the
re-base that produced r420 was taken from upstream after 2026-12-03, upstream already carries every line of this
candidate and **block `0301` must not be created** -- the re-base alone gives the model, and this directory is
deleted.  Only if the base still predates the merge does the overlay get cut.

Then, mechanically:

1. Re-cut against **r420's** tree (never against r419's): clean checkout at r420's `release.json.base`, the
   default set applied strictly, then `git cherry-pick -n 74e7f44650e264c311e777cd894e24f9847dc050` and resolve
   `src/models/qwen4exp.cpp` exactly as this cut did (the two adaptations in *Back-port* above -- the file will
   have moved again with r420, so re-read it, do not paste).
2. Commit as `0301`, `--author` preserved, subject `rdna-boosts: block 0301: TEMPORARY: …`; `git format-patch` it
   into `patches/`; `scripts/make-release.sh` to refresh `release.json` (`n_temporary` 1 -> 2, `n_default`
   19 -> 20 here, plus the new `0301` sha256, `.tip` and `.tree`).
3. `scripts/validate-set.sh`; `scripts/check-offline-tests.sh` (gate 49 -- the patch changes a runtime vocab
   policy and adds upstream test cases); and the arm ladder in this directory's `BETA-TESTING.md` again, on the
   r420 build.
4. Docs in the same change: the `0301` section in `patches/README.md`, a `CONTRIBUTORS.md` row
   (`author` -- the patch's `From:` is the PR author's), the `beta/` one-liners in `AGENTS.md` and
   `patches/README.md` that still say the directory is empty, a `WORKLOG.md` entry, and this directory
   **deleted** (no stub -- it is promoted, not finished-with).
5. The fork's `rdna-boosts` branch is a release-time action (`scripts/fork-refresh.sh`), and a release commit,
   tag or push is the maintainer's decision, not this pass's.

## Verification performed (r419 tree + this patch)

| check | result |
|---|---|
| strict `git am` on a fresh `release.json.base` checkout, `--include-beta` | applies; tree `687f847924a6…` |
| build (`all`, ROCm 10.2, gfx1201) | clean |
| `test-chat` | **all tests passed**, including the 145 new Qwen4 cases |
| Qwen4 35B-A3B Q8_0, `-ngl 99 -ncmoe 40`, 1 × R9700 | **loads and generates**; 77.9 / 55.2 t/s prompt/gen |
| same-seed greedy text, 2 runs | byte-identical: 226 chars, `sha=51c2fa2b7338` |
| MTP draft head (`-md mtp-…-Q8_0.gguf`) | loads and generates; 53.6 / 40.1 t/s |
| **neutrality**: Qwen3.5-4B Q8_0, release tip vs release tip + this patch (both `ROCBLAS_USE_HIPBLASLT=0`) | **byte-identical**: 147 chars, `sha=b065f37593b3` |
| the release tip **without** the patch, same model | fails: `unknown pre-tokenizer type: 'qwen4'` |
| `scripts/check-gpu-faults.sh` over every arm | clean |

Not run here, owed by the promotion: `scripts/validate-set.sh` and `scripts/gate-optional-build.sh` (gate 47) on
the re-cut tree, and `scripts/check-offline-tests.sh` (gate 49 — the patch changes a runtime vocab policy and adds
upstream test cases; `test-chat` passes standalone, which is the substantive half).
