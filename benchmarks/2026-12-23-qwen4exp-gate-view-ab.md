# 2026-12-23 — qwen4exp attention output gate: op-level A/B of upstream `79513e8fb` strided-view hunk (`TODO` #483, r605)

**The question.** D403 kept the delivery's `qwen4exp.cpp` graph (`ggml_cont_2d` gate + 2-D `mul`) while
upstream `79513e8fb` applies `sigmoid(gate)` to the strided gate view and drops the `cont` (adding the
`reshape_3d`/`reshape_2d` around the gate `mul`). The op-level A/B measurement on qwen4exp was owed.

**The arms.** Delivery graph (r604 tree `81d773e329b5db177e24f4b66b87197ae3dfedb8`, binary `0cf1bb8f3`) vs a
build that swaps ONLY the `build_layer_attn` attention-output-gate hunk to upstream's form in the delivery
tree: remove `gate = ggml_cont_2d(...)`, reshape `cur` to 3-D before `ggml_sigmoid(ctx0, gate)`, and reshape
back to 2-D after `ggml_mul`. `build_layer_attn_no_mem` (clef-2) and the MTP head are untouched. The adopted
tree is `022b5305453e587d8095cf1bb26bfac32976ea43` (derived tip `084a30d24`, release `v20-6a72ead81-r605`).

## Op-level census (`GGML_CUDA_OP_TIMING=1 -lv 4`, kernel/launch census)

Model Qwen4-35B-A3B Q4_K_M, one gfx1201, `-ngl 99 -ncmoe 44 -c 8192 -b 8192 -ub 8192
-f prompts/prose-rdna-boosts.txt -n 2 --seed 42 --temp 0 --no-display-prompt --single-turn`, pins
`ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`. Counts/time are the 10 attention-layer `build_layer_attn`
subgraphs at each token width:

| width | delivery graph | swapped graph | delta |
|---|---|---|---|
| prefill T=5251 | 690 nodes; 20 gate entries (10 `CONT gate_reshaped` 0.726–0.771 ms each + 10 fused `UNARY gate_sigmoid`) = **12.456 ms** | 680 nodes; 10 gate entries (10 fused `UNARY gate_sigmoid`, the strided read in place) = **6.482 ms** | **-10 nodes/launches, -5.974 ms gate work** (10 CONT copies 7.62 ms → 0) |
| T=13 | 20 gate entries = 0.199 ms | 10 gate entries = 0.092 ms | -0.107 ms |
| T=4 | 10 fused entries = 0.093 ms | 10 fused entries = 0.093 ms | 0.000 ms |
| T=2 | 10 fused entries = 0.103 ms | 10 fused entries = 0.093 ms | -0.010 ms |
| T=1 decode | 10 fused entries = 0.071 ms, 172 nodes | 10 fused entries = 0.072 ms, 172 nodes | +0.001 ms |

On prefill the delivery graph executes a `CONT gate_reshaped` per attention layer (10 × ≈0.76 ms ≈ 7.6 ms
for a 5268-token prompt, ~0.4 % of the 1503 ms prompt-eval time) while the gate sigmoid/mul is fused in both
arms; the swapped graph removes the `CONT` launch and reads the strided view directly. On decode/verify the
delivery's `cont_gate_q8_1` fusion folds `CONT + UNARY + MUL + decode matmul` and the swapped graph's generic
`UNARY + MUL -> Q8_1` fusion folds the same gate to the same one-kernel decode path (node count equal at
T=1, gate time equal).

## End-to-end rate (llama-bench, 2 interleaved rounds, same shape)

`llama-bench -m Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -ngl 99 -ncmoe 44 -p 512,2048 -n 128 -r 5 -o md`,
one gfx1201, pins above:

| arm | round | pp512 t/s | pp2048 t/s | tg128 t/s |
|---|---|---:|---:|---:|
| delivery | 1 | 3155.84 ± 38.80 | 3207.90 ± 13.82 | 96.61 ± 0.35 |
| swapped | 1 | 3235.66 ± 20.65 (+2.5 %) | 3248.37 ± 18.42 (+1.3 %) | 96.48 ± 0.19 (-0.1 %) |
| swapped | 2 | 3253.81 ± 43.07 | 3257.25 ± 22.36 | 97.16 ± 0.25 |
| delivery | 2 | 3247.77 ± 67.86 | 3295.76 ± 11.29 | 96.74 ± 0.21 |

End-to-end prefill is neutral-to-small-win inside the run-to-run noise; decode is flat. The deterministic
op-level signal is the 10 `CONT` launches / ≈6 ms per 5268-token prefill, with decode already fused either
way.

## Text and numeric identity

- Same-seed greedy text (Qwen4-35B-A3B Q4_K_M, prose prompt, `-n 64`, seed 42, temp 0, same pins):
  delivery == swapped = **254 chars `sha=b1878693a1fe`**.
- Qwen4exp MTP target arm (Qwen4-35B-A3B Q4_K_M, 3 GPU `-sm tensor`, `-p "The capital of France is"`, `-n 16`,
  seed 42, temp 0, pins above): no-MTP **88 chars `sha=21760620d4ab`** == `-md mtp-Qwen4-35B-A3B-Q4_0.gguf
  --spec-type draft-mtp` **`21760620d4ab`** on the swapped build (the recorded anchor is unchanged).
- Prefill-logit KLD point: Qwen4-35B-A3B Q4_K_M, `--ctx 512 --chunks 4 --ub 512 --extra "-ncmoe 44"`,
  pins `ROCBLAS_USE_HIPBLASLT=0,MOE_EXPERT_HEATMAP=load`. Base recorded from the delivery build
  **base PPL 5.5294**; swapped build vs base: **mean KLD -0.000000 / same-top-p 100.000 %** (bit-identical,
  PASS). The delivery-vs-swapped logits are identical because both compute the same per-element
  `sigmoid(gate) * cur` values; only the `CONT` materialisation is gone.

## Decision

**Adopt upstream's `79513e8fb` strided-view hunk for `build_layer_attn`.** It is bit-identical on the
qwen4exp text and prefill-logit oracles, removes a per-layer `CONT` copy on prefill, leaves the decode
gate fusion intact through the generic `UNARY + MUL -> Q8_1` arm, and restores the upstream graph shape.
Folded into the existing owning blocks: block `0007` no longer adds `gate = ggml_cont_2d`, and block `0012`
no longer deletes the upstream `reshape_3d`/`reshape_2d` lines. No block was added, renumbered or retired;
closure stays 4 within ratchet 32 and rung reconciliation reports 0 unexplained / 0 new.

**Commands** (local gfx1201, ROCm 10.2; delivery binary was kept from r604, swapped built at `084a30d24`):

```sh
HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load GGML_CUDA_OP_TIMING=1 \
  ~/llama.cpp/build-rocm/bin/llama-cli -m /llm/models/Qwen4/35B-A3B/Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  -ngl 99 -ncmoe 44 -c 8192 -b 8192 -ub 8192 -f prompts/prose-rdna-boosts.txt -n 2 \
  --seed 42 --temp 0 --no-display-prompt --single-turn -lv 4

HIP_VISIBLE_DEVICES=0 ./scripts/gate-prefill-logits.sh \
  --base-dir ~/.cache/rdna-boosts/gates/qwen4-gate-ab \
  --model /llm/models/Qwen4/35B-A3B/Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --extra "-ncmoe 44" --ctx 512 --chunks 4 --ub 512 \
  --pin "ROCBLAS_USE_HIPBLASLT=0,MOE_EXPERT_HEATMAP=load"
```

Records: `INVARIANTS.md` r605; `archive/work/upstream-rebase-261220/DECISIONS.md` D403 (r605 outcome);
`scripts/numeric-defaults.tsv` row `r605-qwen4exp-gate-view`; `patches/README.md` 261223.003;
`WORKLOG.md` 261223.003; `TODO.md` #483 retired; release `v20-6a72ead81-r605`.
