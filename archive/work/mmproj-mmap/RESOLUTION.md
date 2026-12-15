# PR #511 — resolved: PROMOTED into block `0018` at r534

The submission (`beta/mmproj-mmap/` in PR #511, `@ioctlLR` / Andrew Ward, one of seven beta candidates from one
RDNA4 box, tracking issue #506) was assessed, **accepted** and folded at release `v19-8e821c729-r534`
(`base 8e821c729`, default tree `28373e3bb6b358620b86332fab63cfcd2ca73aef`, tip `beb7a4736`, optional tree
`bf3fa224786d590b3a35b372faeeedcb38c7da32`).  The PR was **merged** to record the contributor's commits in
`main` (merge commit `9be8634c4`) and the beta directory then retired here.

| what | where |
|---|---|
| the block note | `patches/README.md` 261215.013 amendment + block `0018` |
| the kill switch / mechanism | `DIAGNOSTIC.md` §60 (`MTMD_MMAP`) |
| the catalogue row | `ENVIRONMENT.md` §60 |
| the measured record | `benchmarks/2026-12-15-pr511-mmproj-mmap.md` |
| the contributor | `CONTRIBUTORS.md` (@ioctlLR, PR #511, `register`) |
| the engineering facts | `INVARIANTS.md` r534 |
| the gate | `scripts/gate-mtmd-mmap.sh` (gate 69), `MANIFESTS.md`, `scripts/README.md` |
| the upstream candidate | `upstream/mmproj-mmap/` |
| the archived submission | this directory (`README.md`, `BETA-TESTING.md`, `mmproj-mmap.patch.AS-SUBMITTED`) |

## What was submitted

One patch (`tools/mtmd/mtmd-model.cpp` +96/-3, `tools/mtmd/mtmd-model.h` +2), sha256
`02019337f837b88cda865256f3a636d398aabbee46916263a7509956cf47f53f`: with the projector on the CPU
(`--no-mmproj-offload`), map the mmproj file (`mmap(PROT_READ + PROT_WRITE, MAP_PRIVATE)`) and point a CPU
host-pointer buffer at the tensor span instead of reading the weights into anonymous memory; default ON where
it applies, `MTMD_MMAP=0` restores the read path.

## Assessment

The submitted code is sound and its headline claim reproduces on gfx1201 / ROCm 10.2 with the numbers matched:
on `Qwen3.5-4B-Q8_0` + a 642 MiB `mmproj-F16`, the mapping line reads 641.26 MiB, the server's RssAnon drops
`1 525 168 -> 868 512 kB` (-641.3 MiB = the mapped size) and RssFile rises `927 668 -> 1 584 268 kB`, the greedy
reply is byte-identical and encode time unchanged (8587.9 vs 8565.8 ms).  The patch applies cleanly on r513, r533,
r534 and (dry-run) unadulterated `8e821c729`; its README sha256 matches.

**One real defect, in the path the submission marked "Not run": the misalignment fallback aborted.**  The
submitted code called `ggml_backend_dev_buffer_from_host_ptr(dev, base + lo, ...)` before checking alignment, and
`ggml_backend_cpu_buffer_from_ptr()` asserts `(uintptr_t)ptr % TENSOR_ALIGNMENT == 0` (32).  A legal GGUF with
`general.alignment=16` and its data section 16 mod 32 (a rewrite of `mmproj-F16.gguf`, data offset 18032) died
in `ggml_backend_cpu_buffer_from_ptr` <- `load_tensors` with exit 134 instead of falling back.  Reproduced; fixed
in the fold.

## What the fold changed

* **Alignment before buffer creation:** `align = ggml_backend_buft_get_alignment(buft)`; every tensor's absolute
  offset is rejected in the first pass (`it->second % align != 0`), and `(uintptr_t)(base + lo) % align` is
  re-checked after the mmap — both before `ggml_backend_dev_buffer_from_host_ptr`.  The misaligned fixture now
  loads through the read path with the same text.
* **Progress completion:** the mapped path calls `progress_callback(1.0f, ...)` (and honours a `false` return
  as the read loop does); the submitted mapped path returned without a call, so the server's mmproj load
  progress stayed at 0.
* **DBG line:** the mapped arm logs its own `mapped N tensors` line instead of the shared "no_alloc is set" one.
* Docs (`DIAGNOSTIC.md` §60, `ENVIRONMENT.md` §60, `INVARIANTS.md` r534, `patches/README.md` block `0018` +
  261215.013 amendment), the new gate `scripts/gate-mtmd-mmap.sh` (gate 69), the `upstream/mmproj-mmap/`
  candidate, and the `optional` `0100` re-cut on the new default tree.

## Gate result (tree `28373e3bb6b358620b86332fab63cfcd2ca73aef`)

`scripts/gate-mtmd-mmap.sh` (gate 69) **PASS**: default maps 641.26 MiB, `MTMD_MMAP=0` does not, greedy text
`9e2be0712272` across arms, peak RssAnon drop 656 636 kB vs 656 650 kB mapped with RssFile +656 788 kB, the
misaligned GGUF loads via the read path with the same text, and the submitted pre-correction build fails it
(exit 134).  Full release ladder: `benchmarks/2026-12-15-pr511-mmproj-mmap.md`.
