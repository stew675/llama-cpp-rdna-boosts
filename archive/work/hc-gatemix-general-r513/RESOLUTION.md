# PR #515 — resolved: ACCEPTED and folded into block `0012` at r536

Submission: `wip/hc-gatemix-general-r513/` in PR #515 by `@zhq445078388` (`yikuaier <445078388@qq.com>`),
rebased from r527 onto the r535 delivery tree.  Assessment: accepted with corrections; PR body's stale
12-type/F16 claims were not the folded code (the folded admission is IQ4_NL/Q8_0/BF16 only).

| what | where |
|---|---|
| block | `0012` (owns `hc_gate_mix_kernel` / the `DSV4_HC_PRE` test anchor) |
| block note | `patches/README.md` 261215.017 + block `0012` |
| knobs / census | `ENVIRONMENT.md` §10.9; `DIAGNOSTIC.md` §10.10 |
| engineering facts | `INVARIANTS.md` r536 |
| benchmark record | `benchmarks/2026-12-15-pr515-hc-gatemix-general.md` |
| gate | `scripts/gate-hc-fusions.sh` (long-prompt census arm) |
| contributor | `CONTRIBUTORS.md` (PR #515, block `0012`, register) |

## Corrections folded

1. Default-on split: RDNA4 exact per-32 INT8-WMMA `IQ4_NL`/`Q8_0` is default-on (`LLAMA_HC_GATEMIX=1`), fixing
   the legacy IQ4_NL BF16-epilogue divergence; BF16 on RDNA4 stays explicit opt-in (`=2`) because under
   shipping hipBLASLt it reads 0.022542 / 94.706 % KLD (over the 0.005 / 98.0 % gate).
2. `min_t` lowered to 256 only on RDNA4 (where the exact path is bit-identical); RDNA3/3.5 keep
   `mmb_min_t()` (512) so the BF16-WMMA kernel does not replace stock MMQ in `[256, 512)`.
3. RDNA3/3.5 generalized admission at 512 is default-on (measured text/KLD-neutral and +3.5 % / +1.7 % pp2048
   on gfx1151 / gfx1100), and RDNA3_0's `gatemix` default flips 0 -> 1.
4. Rebases: WIP patch was cut at r527; docs section numbers were remapped to §10.9 / §10.10; the gate script's
   mode=1 assertion was rewritten for the new default semantics and its prompt lengthened to cross 512 tokens
   on RDNA3/3.5; the stale "12 weight types / F16" description was corrected in the delivery records.
5. Missing validation supplied here on Linux gfx1201/gfx1151/gfx1100: IQ4_NL real-model KLD (-0.000000 /
   100.000 %), Qwen4 Q8_0 (0.000001 / 100.000 %), BF16 HLT=0 (0.000000) / HLT=1 (0.022542 fail), gfx11
   text/KLD/pp2048.

## What was NOT changed

No new delivery block; the three weight types are the validated set; `LLAMA_HC_GATEMIX` and
`LLAMA_HC_GATEMIX_DEBUG` already existed.  The contributor's Windows/gfx1201 arms remain theirs.
