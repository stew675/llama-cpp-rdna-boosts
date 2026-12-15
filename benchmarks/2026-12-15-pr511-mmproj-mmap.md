# PR #511 promotion measurements — the CPU multimodal-projector file mapping (`MTMD_MMAP`, r534)

Contributor PR #511 (`@ioctlLR`, Andrew Ward), beta candidate `beta/mmproj-mmap/`, merged at delivery commit
`9be8634c4` and folded into block `0018` at r534.  Submission archived at `archive/work/mmproj-mmap/`; the
upstream candidate is `upstream/mmproj-mmap/`.

**Trees.**  Base `8e821c729`; r533 default tree `c50a7e49690ba89bce74975834285ee070f22d6b` (tip `e243ee075`);
r534 default tree `28373e3bb6b358620b86332fab63cfcd2ca73aef` (tip `beb7a4736`, release `v19-8e821c729-r534`);
r534 optional `0100` tree `bf3fa224786d590b3a35b372faeeedcb38c7da32` (sha256 `fa2f5c0a...`).

**Submitted patch.**  sha256 `02019337f837b88cda865256f3a636d398aabbee46916263a7509956cf47f53f` (matches the
submission's README); applies cleanly (`git am --whitespace=error`) on the r513 tip, on r533 and on r534, and with
`patch -p1 --dry-run` on unadulterated `8e821c729` (one-line offset).

**Box / build.**  1 x Radeon AI PRO R9700 (gfx1201, 32 GiB), Ryzen 7 9800X3D, 93 GiB RAM, ROCm 10.2.0-gfx120X,
whole-set `all` build at tree `28373e3bb6b358620b86332fab63cfcd2ca73aef`.

## Memory and text (server arm, submitted mapping code at r533)

`llama-server` at `Qwen3.5-4B-Q8_0` + `mmproj-F16.gguf` (642 MiB), `--no-mmproj-offload`, `-c 4096 -ngl 99 -t 8
--parallel 1`, one 1280x720 screenshot request (`prompt_n` 1991, 48 tokens, `temperature 0`, `seed 42`):

| arm | RssAnon | RssFile | prompt_ms | predicted_ms | reply |
|---|---:|---:|---:|---:|---|
| default (`MTMD_MMAP` unset; mapped) | 868 512 kB | 1 584 268 kB | 8587.9 | 444.3 | identical |
| `MTMD_MMAP=0` (read path) | 1 525 168 kB | 927 668 kB | 8565.8 | 443.6 | identical |

RssAnon **-641.3 MiB**, RssFile **+641.3 MiB** = the **641.26 MiB** the `mtmd_map_cpu_weights:` line reports for
the tensor span; RssAnon did not move across the image request (no write into the mapping).  The reply was
byte-identical across the arms.

## Gate 69 (`scripts/gate-mtmd-mmap.sh`) on the r534 build

`Qwen3.5-4B-Q8_0` + `mmproj-F16.gguf`, image `prompts/gate/cublas-residency-page.png`, 48 greedy tokens:

* default `-lv 4`: `641.26 MiB of CPU weights mapped from the file`; `MTMD_MMAP=0`: no mapping line;
* greedy text `9e2be0712272` on default, `MTMD_MMAP=0` and the misaligned-fixture arm;
* peak RssAnon: default `502 664 kB`, `MTMD_MMAP=0` `1 159 300 kB` (**drop 656 636 kB**; mapped 656 650 kB =
  **-641.2 MiB**); peak RssFile: `1 580 624` vs `923 836 kB` (**rise 656 788 kB**);
* misaligned fixture (`general.alignment=16`, `data_off=18032` = 16 mod 32, 298 tensors): **loads through the
  read path** (exit 0, no mapping line, same text);
* negative control (`BUGGY_CLI` = the submitted pre-correction build) on the same fixture: **exit 134**,
  `ggml_backend_cpu_buffer_from_ptr` <- `load_tensors` (`(uintptr_t)ptr % TENSOR_ALIGNMENT == 0` assertion).

## The misalignment defect (found here, corrected in the fold)

The submission marked the misalignment fallback **"Not run"**.  It did not fall back: it aborted.  The
submitted `mtmd_map_cpu_weights()` created the CPU host-pointer buffer (`ggml_backend_dev_buffer_from_host_ptr`,
which calls `ggml_backend_cpu_buffer_from_ptr(ptr, size)`) **before** checking alignment, and that function
asserts a 32-byte-aligned pointer.  A legal GGUF with `general.alignment=16` whose data section is 16 mod 32 (a
rewrite of `mmproj-F16.gguf`: data offset 18032) therefore died with exit 134 instead of reading.

Fold correction: `align = ggml_backend_buft_get_alignment(buft)` is read first, every tensor's absolute offset
is rejected in the first pass (`it->second % align != 0`), and `(uintptr_t)(base + lo) % align != 0` is re-checked
after the mmap -- all before the buffer is created.  Two smaller corrections: the mapped path calls
`progress_callback(1.0f, ...)` (the read loop drives it to 1.0; the submitted mapped path left the server's
mmproj load progress at 0) and logs its own mapped DBG line instead of the "no_alloc is set" one.

## Release ladder on tree `28373e3bb6b358620b86332fab63cfcd2ca73aef`

* `scripts/validate-set.sh` **OK** (strict apply/tree, optional strict apply/tree, rung reconciliation **0
  unexplained / 0 loss / 1 new env `MTMD_MMAP`**, closure **11** baseline, block syntax **76** baseline, credit
  0 debt 147 rows, Windows portability / system headers / tree hygiene OK);
* whole-set `all` build clean; `scripts/check-shlib-symbols.sh` **16/16**;
* `scripts/gate-mtmd-mmap.sh` (gate 69) **PASS** (arms above, including the `BUGGY_CLI` negative control);
* `scripts/gate-optional-build.sh` (gate 47) **PASS** on optional tree
  `bf3fa224786d590b3a35b372faeeedcb38c7da32` (`all`, 16/16 shlibs);
* `scripts/check-offline-tests.sh` **PASS** (4 environment-exempt; 1 stale-cache refresh on
  `test-quant-type-selection`; includes the mtmd test suite on the CPU build);
* `scripts/check-gen-docs.sh` ok (manual generator run on the tree: no drift; no option moved);
* `scripts/check-windows-paths.sh` safe (6313 paths); `scripts/check-windows-portability.sh` **OK** (1375 files
  scanned, the POSIX mmap block is inside `#if defined(__linux__) || defined(__APPLE__)`);
* coherence (Qwen3.5-4B Q8_0, 1 device, `-c 4096 -n 24`, seed 42, no `-lv`): **111 chars
  sha=7e6229b260f6** == r533;
* canonical `scripts/gate-prefill-logits.sh` (Qwen3.8-27B-Q8_0, wikitext, ctx 512, 40 chunks, base recorded
  from the r533 build `e243ee075`: PPL 5.9325, sha256 `ce8bb26f...`): r534 **mean KLD 0.000000 / same top-p
  100.000 %**;
* `scripts/check-gpu-faults.sh` clean over the gate windows.

## Not run here

* Cold first image after the page cache dropped the mmproj file (both arms fault it from disk; no timing claim);
* macOS (the other OS the `#if` admits) and a GPU-offloaded projector (different buffer type, inert by design);
* the contributor's Windows/gfx1201 ROCm 10.1 arms remain theirs;
* a build of the upstream candidate on unadulterated `8e821c729` (only `patch --dry-run` clean).
