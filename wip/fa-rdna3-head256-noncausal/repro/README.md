# Single-op reproducer for the RDNA3 WMMA partial-mask non-causality

Dumps are the first full-attention layer (layer 0) of Qwen3.8-27B GSQ-RCO IQ3_S, `n=10`, GQA 6,
head 256, f16 KV, on gfx1100 (`fingon`), captured from a fresh `LLAMA_TEST_RS_PROBE=1` run:

- `fa_q_0` / `fa_q_32`: Q tensors (token-major, `[256,24,10]`, 245760 B) for the toks / alt-last-token runs.
- `fa_k_0` / `fa_k_32`: K cells 0..9 (cell-major `[256,4,256]`, first 10 cells, 20480 B).
- `fa_v_0` / `fa_v_32`: V cells 0..9 (same layout, 20480 B).
- `_32` differs from `_0` only in token 9 (Q row 9, K cell 9, V cell 9).

The gz dumps go to `/tmp/fa_*`:
```
for f in fa_q_0 fa_q_32 fa_k_0 fa_k_32 fa_v_0 fa_v_32; do
  gzip -dc $f.bin.gz > /tmp/$f.bin
done
```
Build/run on a gfx1100/gfx1151 build tree (same include/link flags as `tests/test-backend-ops`):
```
g++ -std=c++17 -O2 -I<build-tree>/ggml/include fa_repro.cpp -o /tmp/fa_repro \
  -L<build-tree>/build-rocm/bin -lggml -lggml-base -lggml-cpu -lggml-hip -lggml-rpc \
  -Wl,-rpath,<build-tree>/build-rocm/bin
/tmp/fa_repro
```
It writes `/tmp/repro_out_gpu0.bin` and `/tmp/repro_out_gpu32.bin` (float `[256,24,10]`).  Row 8
(token index 8) differs between them only in heads 6 and 23, at the same 10 elements (`0.000453` /
`0.000983`, one f16 ULP), matching the first layer of the model probe.  With
`GGML_CUDA_FA_WMMA_256=0` the two files are bit-identical for rows 0..8.

`fa_repro.cpp` builds the tensors with `ggml_permute(0,2,1,3)` so the K/V cell-major strides
(`nb1=2048`, `nb2=512`) and Q token-major strides match the llama KV cache layout.
