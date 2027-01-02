Thank you for the exact Q8_0 GEMM path in `mmb.cu`, and for taking #717 so quickly and adding prefill-width checks to the gate. `mmb_q80_exact_gemm_kernel` was a good base to work from: because its output is well defined, we could change the inside and check every byte. Offering this in case it's useful; nothing here is urgent for us.

**What the patch does.** It reworks the RDNA4 branch of `mmb_q80_exact_gemm_kernel`; the output bytes stay the same.

- **Two LDS buffers, by step parity.** The next 64-K step is staged into the buffer the current step does not read, so each step needs one barrier instead of two, and loading overlaps the multiply. The fence covers LDS only.
- **No int -> float convert.** Each WMMA chain starts from the integer bias `0x3E22F983`, so the int32 sum, read as a float, is the biased value and a subtract replaces `v_cvt_f32_i32`. The sums are at most 2^19 in magnitude, so this is exact.
- **Row order in LDS.** The rows one lane multiplies sit next to each other. The comment in the code has the padding sizes we measured.
- Smaller changes: a scalar loader role, and 16-byte write-back for tiles fully inside M.

One file, no new switch. The ideas came out of an AMD Hyperloom KernelForge run on the seven dense Q8_0 projections of NemoChonk Nano.

**Results.** r735, 2x R9700 (gfx1201), ROCm 10.2, NemoChonk-Nano-95B-A7B-Preview UD-Q4_K_XL, `-sm tensor`, q8_0 KV, `-ub 2048 -b 4096`, MTP draft. Two server starts per build, order r735 / patch / patch / r735:

| prompt | r735 | r735 + patch | change |
|---|---|---|---|
| 3,816 tokens | 2,996 / 3,114 t/s | 3,187 / 3,182 t/s | about +4 % (r735 varies by 4 % here) |
| 89,316 tokens | 5,302 / 5,332 t/s | 5,534 / 5,535 t/s | +4.1 % |
| 225,816 tokens | 5,107 / 5,111 t/s | 5,317 / 5,317 t/s | +4.1 % |

- **Same output.** Greedy text is identical at all three lengths. Full-logit KLD against r735 is 0.000000 with the same top token 100 % (wikitext-2, 8K context, 2 chunks, `-ub 2048`); its maximum, 0.000061, is what r735 gives against itself.
- During the kernel work, 210 output hashes over the seven projections matched the original kernel.
- `test-backend-ops -o MUL_MAT`: 4223 / 4223, with and without the patch.
- **RDNA3 is unchanged.** The existing code is now the `RDNA3` branch, and the gfx1100 disassembly of `mmb.cu` is identical before and after.
- Decode speed and VRAM are unchanged; no GPU faults.

**Not covered.** Other models with dense Q8_0 weights, and one-GPU runs of a whole model. The two Q8_0 loops are now separate code for RDNA3 and RDNA4, which is more to maintain (+244 / -4 lines).

**Reproduce**

```
llama-server -m NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf -ngl 99 -sm tensor -fa on \
  -c 393216 -np 4 -kvu -ctk q8_0 -ctv q8_0 -ub 2048 -b 4096 --spec-type draft-mtp \
  -md mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf -ngld 99 -ctkd q8_0 -ctvd q8_0 --spec-draft-n-max 3
```

then a long prompt, reading the server's `prompt eval time`.

One commit on r735, tree `df48f0f919c5` -> `92cbbc2183ef`. Logs are in `logs/`. We're glad to run anything else that would help, for example another model or a gate you'd like to see.
