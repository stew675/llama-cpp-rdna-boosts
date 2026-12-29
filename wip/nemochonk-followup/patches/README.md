# nemochonk-followup WIP patches (not delivery)

Local WIP backups cut against the r684 delivery tree
(`v20-96585a55b-r684`, tree `f4c5770791f208be505f9009efb1f0f67ad87397`, tip `dc4e2bfc4`).  Nothing here
is in `patches/` (delivery) and nothing has been promoted.

| patch | sha256 | local branch / commit | what | oracle / measured |
|---|---|---|---|---|
| `0001-ffn-act-f32-elide-on-bf16-producer.patch` | `16858e7367ff131784d2dd2c6f0ccf09e2be83bca25cfc2091894b2fc2ee7f02` | `~/llama.cpp` `wip/nemochonk-followup-r684` at `e0f521f1f` (one commit on top of r684 `dc4e2bfc4`) | `ffn_act_f32` F32-store elision when the BF16 copy serves the only reader (cuBLAS BF16 `bf16_src1_cache` route only; helper `ggml_cuda_mul_mat_uses_bf16_src1_cache()`); census `NEMOCHONK_STEP6 ffn_act_bf16_elide_f32`; kill switch existing `GGML_CUDA_FFN_ACT_BF16_PRODUCER=0` | exact on all r684 anchors (pinned/default/switch); `ffn_act_f32_kernel` 86.6 -> 66.9 ms at 32K op-level (-23 % of the kernel, ~0.3 % of 32K kernel time); end-to-end delta within run variance; owed gates listed in `../MEASUREMENTS.md` §6.1 |

The maintainer's instruction (2026-12-28): achieve more gains before promoting anything.  Continue with
`../NEXT-SESSION-PROMPT.md`.
