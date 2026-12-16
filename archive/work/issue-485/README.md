# issue #485 — mmproj FFN padding + Q8_0 recipe (`mmproj-q8-pad.py`)

**Status: CLOSED (r496, 2026-12-12); recipe archived 2026-12-16.**  The delivery fix for issue #485 is block
`0001` (r496): `GGML_CUDA_CUBLAS_WS_MIB` / `GGML_CUDA_ROCBLAS_DEVMEM_MIB` bound the per-context cuBLAS
residency (`WORKLOG.md` 261212.007, `INVARIANTS.md` r496, `scripts/gate-cublas-residency.sh`).  This directory is
the **model-side companion recipe**, supplied by @sigmaSd in
<https://github.com/stew675/llama-cpp-rdna-boosts/issues/485#issuecomment-7655112550> (gist:
<https://gist.github.com/sigmaSd/717808395ba66ee8e0bbb96d8b04947e>).  **It is not a delivery patch**: nothing
here is in `patches/`, nothing applies it to the fork, and no release gate reads it.

## What it does

`mmproj-q8-pad.py` takes an F16 vision-projector (mmproj) GGUF and writes a Q8_0 one.  On the Qwen4-35B-A3B
mmproj the ViT FFN is 4304 wide (not a multiple of 32), so `ffn_down` cannot be Q8_0 and stays F16:

- `ffn_up.weight` (and `ffn_up.bias` if present): append 16 zero output rows;
- `ffn_down.weight`: append 16 zero input columns;
- `clip.vision.feed_forward_length`: `4304` -> `4320`.

`GELU(0) = 0`, so the zero padding contributes nothing; the other FFN half then has a 32-multiple row width
and can be quantized to Q8_0 too.  Patch/position embeddings stay F16.  Every other F16 2D tensor with a
32-multiple row width is converted to Q8_0 as well.

The archived script is the reporter's gist **verbatim**:

- `mmproj-q8-pad.py` sha256
  `2fd42e2a0f79eaa873040eedde545bf4028b6825792d50c57742b8175ada0360`
- Requires the `gguf` package (`pip install gguf`, or `PYTHONPATH=~/llama.cpp/gguf-py`):
  `python3 mmproj-q8-pad.py mmproj-F16.gguf mmproj-Q8_0-pad.gguf`

## Checked here (gfx1201, ROCm 10.2, Qwen4-35B-A3B)

Input `/llm/models/Qwen4/35B-A3B/Q8_0/mmproj-F16.gguf`:

| file | bytes | notes |
|---|---:|---|
| `mmproj-F16.gguf` (input) | 899 283 200 | 112 F16 tensors (110 2D + 2 patch-embedding) |
| stock `mmproj-…-Q8_0.gguf` | 614 194 208 | 83 Q8_0; `ffn_down` stays F16 (27 tensors) |
| `mmproj-q8-pad.py` output | 486 209 984 | 110 Q8_0; sha256 `572b38191dccc4447c0f940c479762e8dd82e5febb8aac78dd4d5bdea2d75c75` |

Script output line: `110 matrices to q8_0, ffn width 4304 -> 4320`.  Checks on the output:

- The appended padding values are exactly zero; the Q8_0 tensor bytes match `gguf.quants.quantize()` of the
  padded data, and the metadata differs from the input only in `clip.vision.feed_forward_length`;
  all other 27 fields are preserved.
- It loads and runs in the delivery build (Qwen4-35B-A3B Q4_K_M, 2× R9700, `-sm layer`,
  `prompts/gate/cublas-residency-page.png`, `-n 80 --seed 42 --temp 0`).  On that one page/prompt the greedy
  text was identical across the F16, stock Q8_0 and padded Q8_0 projectors; the FFN going F16 -> Q8_0 is lossy,
  so this is one observation, not a guarantee (the reporter also saw wording change on their test page).
  One-shot vision encode times were 233 / 237 / 245 ms (F16 / stock / padded) — not a timing record.
- **The clip context still creates a cuBLAS handle with the padded projector.**  The two remaining F16 tensors
  are the 4D `v.patch_embd.weight` convs, which still reach the library; the per-context first-GEMM drops were
  the same shape as stock (the r496 49 MiB bound already applies).  The measured win here is the file/VRAM size
  (~122 MiB against stock Q8_0, ~394 MiB against F16), not removing the library.

## Known nits before reusing the script as-is

- `general.file_type` is copied unchanged (`1`, `MOSTLY_F16`) although the output is mostly Q8_0 (the stock
  Q8_0 file carries `7`, `MOSTLY_Q8_0`); `general.quantized_by` still names the original converter.  The llama.cpp
  loader reads the per-tensor types and ignores this for loading, but tools that report file type will misstate
  it.
- The padding in `data()` runs before the `t.tensor_type == F16` check in `convert()`, so a BF16/F32 input would
  be padded (and its metadata changed) without being quantized.  The recipe is an F16-input tool.

## Record

`WORKLOG.md` 261216.007; `CONTRIBUTORS.md` (@sigmaSd, the recipe); issue #485 / r496 (`INVARIANTS.md`,
`ENVIRONMENT.md` §58, `DIAGNOSTIC.md` §58).
