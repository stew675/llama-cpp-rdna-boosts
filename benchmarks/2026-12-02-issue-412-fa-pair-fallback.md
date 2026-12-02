# The FA pair set is a depth gate: issue #412's "TG regression at 100k+"

Date: 2026-12-02 (r404). Box: 2 x R9700 (gfx1201, 32 GiB each, the x8 pair `HIP_VISIBLE_DEVICES=0,2`),
Ryzen 9950X3D, ROCm 10.2.0 (`/opt/rocm-10.2.0-gfx120X`), no `ROCBLAS_USE_HIPBLASLT` override needed
(`llama-bench` is one process per arm and the arms below are compared within one line, `INVARIANTS.md` §44).
Model `/llm/models/Qwen3.8/27B/Q4_K_M/Qwen3.8-27B-UD-Q4_K_M.gguf` (qwen35, 65 layers, GQA 6, head 256,
15.32 GiB), the reporter's model.

## 1. The report

[Issue #412](https://github.com/stew675/llama-cpp-rdna-boosts/issues/412): a fresh build of r403 (`81a22ceb7`
base) against a two-day-old build of r383 (`919794500` base) went from **70-100 t/s to 40-70 t/s at 100k+
prompt tokens**, "older builds ran faster TG wise too", suspected VRAM change, no config supplied.  The
maintainer's own observation on the same hardware class: "the speedup from tensor split just wasn't as I would
have expected", good through r383.

## 2. What actually changed between r383 and r403, and what it costs

r401 cut `GGML_CUDA_FA_QUANTS`' **source default** from nine diagonal pairs to five (`q5_1`, `q8_0`, `bf16`,
`f16`, `f8_e4m3`) for the container images' per-arch library size (`INVARIANTS.md` r401).  A KV cache of
`q4_0`, `q4_1`, `q5_0` or `iq4_nl` then has **no compiled instance**, and the dispatchers stage both operands
to f16 for that op — on every layer, at every step.  Both builds say so, or not:

```
r403: W ggml_cuda_flash_attn_ext_tile:   no FlashAttention tile kernel compiled for K/V type q4_0, converting K and V to f16 instead (slow). Add "q4_0-q4_0" to GGML_CUDA_FA_QUANTS to compile it.
r403: W ggml_cuda_flash_attn_ext_mma_f16: no FlashAttention MMA kernel compiled for K/V types q4_0-q4_0, converting K and V to f16 instead (slow). ...
r383: (no such line -- the native q4_0 instances exist)
```

## 3. The measurement

`llama-bench -m <27B Q4_K_M> -ngl 99 -sm tensor -fa on -ctk <kv> -ctv <kv> -p 512 -n 128 -d 0,32768,98304 -r 2
-t 8`, one arm at a time.  r383 = `~/llama-scratch` at 919794500 + the r383 patch set, `build-r383`
(FA_QUANTS = the r383 nine-pair default); r403 = `~/llama.cpp` `build-rocm` at r403's tree (the five-pair
default).

`tg128` (t/s):

| KV | depth | r383 | r403 | delta |
|---|---:|---:|---:|---:|
| f16 | d0 | 51.27 | 51.01 | -0.5 % |
| f16 | d32768 | 45.18 | 45.10 | -0.2 % |
| f16 | d98304 | 38.68 | 38.72 | +0.1 % |
| q8_0 | d0 | 50.80 | 50.48 | -0.6 % |
| q8_0 | d32768 | 46.93 | 46.72 | -0.4 % |
| q8_0 | d98304 | 42.51 | 42.14 | -0.9 % |
| **q4_0** | d0 | 50.98 | 50.10 | -1.7 % |
| **q4_0** | d32768 | **45.93** | **41.24** | **-10.2 %** |
| **q4_0** | d98304 | **41.47** | **32.16** | **-22.4 %** |

`pp512` (t/s) — flat, so the loss is decode-only:

| KV | depth | r383 | r403 |
|---|---:|---:|---:|
| f16 | d0 / d32768 / d98304 | 2099.4 / 1432.6 / 934.1 | 2104.8 / 1400.4 / 903.3 |
| q8_0 | d0 / d32768 / d98304 | 2102.3 / 1431.2 / 923.2 | 2092.8 / 1426.7 / 922.2 |
| q4_0 | d0 / d32768 / d98304 | 2085.4 / 1430.0 / 928.9 | 2093.7 / 1399.9 / 884.3 |

Readings:

* **The class is "a KV-type-specific decode loss that grows with depth".**  Short context hides it (-1.7 % at
  d0), which is why a coherence gate, a text hash and a `tg128` at d0 all stay green.
* **q4_0 with its pair compiled beats f16 at depth** (41.47 against 38.68 at d98304) — the native read is
  the win.  Dropping the pair gave up an advantage, it did not trade one: accuracy and VRAM are identical.
* The single-prompt figure in the issue's own arm reads the same way: a 104 940-token prompt on this shape
  measures 1233 t/s prefill / 31.2 t/s decode at `-c 114688` on r403 with a q4_0 cache, and 38.3 t/s with
  f16 — the reporter's "40-70" range.

## 4. Why the fix is the DEFAULT, not a build flag

A consumer who passes `-ctk q4_0 -ctv q4_0` made a legitimate choice (it is the cache type that fits a 100k+
context beside a 27B model on 16 GiB cards), and a source build is where that choice is served.  The container
is the constrained side: each `libggml-hip-<arch>.so` carries every instance and the x86-64 link floor allows
4-5 arches per library, where nine pairs cost 422 HIP TUs against 267 (`INVARIANTS.md` r401).  So r404 restores
the nine-pair default in `ggml/CMakeLists.txt` (block 0000, plus the `docs/build.md` row in 0017) and pins the
five-pair set in `.devops/rdna-rocm.Dockerfile` (`FA_QUANTS_IMAGE`), with `CONTAINERS.md` stating the image
fallback and `README.md` pointing at it.

`INVARIANTS.md` r404 carries the rule and the one-run recognition signal.
