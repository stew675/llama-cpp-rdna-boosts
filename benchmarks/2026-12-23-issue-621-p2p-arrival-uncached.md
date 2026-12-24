# Issue #621: opt-in P2P push all-reduce arrival flag in uncached device VRAM

**Reporter:** @kapitalmouse (issue #621, 2026-12-23)

## Defect

On a partial-P2PDMA topology (Intel P2PDMA is P2P-write-only), the opt-in 2-device P2P push all-reduce
(`GGML_CUDA_AR_P2P=1` / `-of ar-p2p`) hung at 100 % GPU in `-sm tensor`: the peer-written arrival flag in
`hipDeviceMallocFinegrained` memory stealth-failed the local poll read as `0`, so the receiver spun forever at
its barrier.  The wire buffer stays fine-grained; only the arrival allocation needed to move to uncached device
VRAM (`hipDeviceMallocUncached`).

## Fix

`ggml/src/ggml-cuda/allreduce-hip.cu`, folded into the block that owns each line: the `p2p_arrival` allocation
becomes `hipDeviceMallocUncached` (block `0007`), with the comments and the init census string updated in block
`0002`.  The allocation remains inside the existing `ok` check, so `GGML_CUDA_AR_P2P=1` still falls back to the
host-staged ring when peer access or either allocation fails; the default host path is untouched and
`p2p_wire` remains fine-grained.

## Evidence (Linux gfx1201 / ROCm 10.2, tree `d29c824d681e15d79e8c58552b49c83586ee690f`, derived tip `4b4311b61`)

- The reporter's Intel partial-P2PDMA topology is not available on this box (all local R9700 pairs report full
  peer access), so the hang itself was not reproduced here; the submitted one-line change was verified across
  the allocation flags and the delivery's P2P, text, KLD and cross-arch arms.
- `hipExtMallocWithFlags` probe on 2x gfx1201: flags `0`/`hipDeviceMallocFinegrained` return the same
  device-memory mapping (`hipPointerAttribute_t.type=2`, `hostPointer=0`); `hipDeviceMallocUncached` returns a
  distinct device-memory pointer with the same attributes.
- Qwen3.5-4B Q8_0, 2 devices `HIP_VISIBLE_DEVICES=0,2 -sm tensor`, `-p "The capital of France is" -n 20
  --seed 42 --temp 0`: default and `GGML_CUDA_AR_P2P=1` both read `100 chars sha=1c5d32ac537d` before and after
  the change; `-lv 2` now prints `P2P push all-reduce (GGML_CUDA_AR_P2P=1): on (wire in each device's
  fine-grained VRAM, arrival in uncached VRAM)`.
- Coherence Qwen3.5-4B Q8_0 n24 seed 42: 1 GPU and 3-GPU `-sm tensor` both `111 chars sha=7e6229b260f6`; GPU
  journal clean.
- Canonical `gate-prefill-logits.sh` (Qwen3.8-27B Q8_0, device 0, ctx 512, 40 chunks): **0.000000 / 100.000 %**.
- `validate-set.sh` PASS (strict 21/21, tree match, closure 4 within ratchet 32, block syntax 63, hub churn 0,
  credit 0 debt, check 14 OK); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16;
  `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS.
- Cross-arch carrier builds rc 0 on gfx1100 (`fingon`, 9B coherence `116 chars sha=0fcee4c7c9cb`) and gfx1151
  (`halo`, 4B coherence `111 chars sha=7e6229b260f6`).
