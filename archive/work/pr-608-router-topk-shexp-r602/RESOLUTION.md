# RESOLUTION — PR #608, router + topk-moe verify-width fold and RDNA4 shared-expert-down co-launch, promoted r603

**Status: PROMOTED (2026-12-22, r603).**  Contributor PR #608 (`@briansp2020`) extends the one-launch
router `MUL_MAT` + `topk_moe` fold to 512 experts, BF16 router weights and 2..4 verify token columns on
RDNA4 (and F32 <= 256 experts at 2..4 tokens on RDNA3_0), pads past the gfx1201 grid stall, and adds an
RDNA4 co-launch of a 512-expert F32-router layer's Q8_0 4-token shared-expert down projection as extra
blocks of the router + topk launch.

**Assessment.**  Sound and accurate.  The three commits apply cleanly on r602 and build; the claims
reproduce on this box (Linux gfx1201 / ROCm 10.2): the router fold census fires for 256-expert T=4 F32
and BF16 routers on Qwen3.6 and for the 512-expert T=4 F32 router on Flash-Next; greedy text is
byte-identical across default / kill switches on Qwen3.6, Flash-Next, Qwen4 and NemoChonk; the
co-launch check mode (graphs off) compared 1000 calls per device on Flash-Next with 0 mismatched words
and gate 76 reports 0 mismatched words on both devices; `--ub 4` prefill-logit A/B against
`GGML_CUDA_ROUTER_TOPK=0` reads 0.000000 / 100.000 % (base PPL 5.1495).  The contributor's Windows /
2 x R9700 arms remain theirs.

**Integration adaptations.**  (1) Default-on policy: `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN` flipped to default
on (`=0` kill switch), with its stderr census line gated behind `GGML_CUDA_ROUTER_TOPK_LOG` so the
default run stays stderr-clean; measured Flash-Next server MTP-3 88.7 t/s default vs 88.1 co-launch-off
/ 87.7 r601.  (2) Added `router->src[0]` to the co-launch buffer-overlap check; added
`#include "common-reduce.cuh"` to `mmvf.cuh` so the new helpers build warning-free; kept the inline
`mul_mat_vec_f` block-size pick in the router predicate rather than referencing block 0010's helper;
made `mmvq.cuh` include `topk-moe.cuh` instead of forward-declaring its launch struct (closure stays 4).
(3) Folded by line ownership into existing layers `0001` (pad `quiet` parameter), `0004` (`mmvf.cuh`
dot/reduce helpers + `mmvf.cu`), `0007` (`topk-moe.cu`/`topk-moe.cuh`, `topk-moe-body.inc`,
`topk-moe-dev.cuh`, `mmvq-ksplit-body.inc` hook) and `0011` (try-fuse arm, `mmvq.cu` co-launch + check,
`mmvq.cuh` declarations); no block added, renumbered or retired; rung reconciliation 0 unexplained.
(4) Added `DIAGNOSTIC.md` §7.4 rows for the updated `GGML_CUDA_ROUTER_TOPK` and the four new variables;
added `scripts/gate-router-topk.sh` (gate 76) and asserted the `router_topk_moe` pad site in
`scripts/gate-grid-stall-pad.sh`.

**Validation (Linux gfx1201 / ROCm 10.2, tree `122fd4469e6a57943923fd52ec9bd6ae6202158e`, derived tip
`c593f7abb`).**  Whole-set `all` build rc 0 (0 warnings); `validate-set.sh` PASS; `check-shlib-symbols.sh`
16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS; canonical `gate-prefill-logits.sh` 0.000000
/ 100.000 %; `--ub 4` A/B 0.000000 / 100.000 %; gate 76 PASS; `gate-grid-stall-pad.sh` PASS;
`gate-fusion-alias-copy.sh` PASS; `gate-spec-purity.sh --no-probe --no-four-axis` PASS; MTP four-axis
Protocol A none == draft all axes (R `87870767ff66`, P `10f14bdc5bbc`, C `46a0796cda57`, K
`b99f18798b64`); `llama-batched-bench -npl 1,4,8` rc 0; coherence 4B `7e6229b260f6`; cross-arch builds
rc 0 on gfx1100 (`fingon`, 9B `0fcee4c7c9cb`, Qwen3.6 IQ3_S MTP-3 default == off == RDNA3_VERIFY=0
`86b7f9b5aa80`) and gfx1151 (`halo`, 4B `7e6229b260f6`); GPU journal clean.
Record: `WORKLOG.md` 261222.042/.043, `INVARIANTS.md` r603, `patches/README.md` 261222.042,
`benchmarks/2026-12-22-pr608-router-topk-verify-shexp.md`.
