# Issue #719 — RDNA3/RDNA3_5 partial-mask FA VKQ scalar path (r736)

Reporter: `@baldwinjed`, issue #719. Two RX 7900 XTX (gfx1100), ROCm 10.2, NemoChonk Nano 95B-A7B.

## Root cause

The r588 WMMA f16-accumulator signed-zero fix routes a partially masked key pair to the scalar VKQ
helper (`vkq_partial`). Dense attention hits it on the causal diagonal; NemoChonk's sparse union list
(8 queries sharing one cell list) hits it on nearly every KV iteration because a cell visible to one
query is commonly masked to another. The scalar helper was called once per output element and re-read
and re-broadcast each key's staged probability for all 64 `VKQ_C` half2 elements.

## Change (blocks `0000` + `0004`)

`flash_attn_ext_f16_vkq_scalar_tile_h2` updates one `T_C_VKQ` tile (8 half2 elements) per key loop,
loading and broadcasting each key's staged probability once per tile. The key order and `__hfma2`
arithmetic are unchanged: bit-identical output, no numeric register row or greedy-anchor move.
`tests/test-fa-causal.cpp` adds the sparse mixed-pair causal case.

## Measurements (gfx1100 `fingon`, gfx1151 `halo`)

- gfx1100 `test-backend-ops perf -o FLASH_ATTN_EXT` sparse head-256 prefill case
  (`hsk=256,hsv=256,nh=2,nr23=[12,1],kv=16384,nb=64,n_kv_max=2048`, f16 KV), CCACHE_DISABLE builds:
  scalar path before **4149.60 us/run**; after **1886.80 us/run** (2.20x faster). A non-shipping
  WMMA-only reference reads **648.98 us/run**.
- gfx1151 NemoChonk Nano 95B-A7B GSQ-RCO-IQ3_S 32768-token prompt prefill (full GPU, 15 threads,
  `-c 65536 -b 4096 -ub 1536 -ctk q8_0 -ctv q8_0 -fa on -ngl 99`, same seed/prompt):
  **873.7 -> 971.7 t/s (+11.2 %)**.
- Reporter table (theirs): r727 6K 2187 -> 2380 t/s, 32K 2559 -> 3485 t/s with `vkq_partial` off for
  sparse on 2x RX 7900 XTX; check-off is not a fix (it restores the r588 causality defect, 256/256
  rows in their sparse test).
- `test-fa-causal` (dense, underflow, sparse mixed-pair) PASS on gfx1201, gfx1100 and gfx1151.
