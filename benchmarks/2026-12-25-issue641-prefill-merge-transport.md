# Issue #641: prefill up+gate merge transport capacity (r637)

**Reporter.** GitHub issue #641, `@DanoPTT`: on one R9700 with host experts, Qwen3.8-Flash-Next UD-IQ4_XS
prefill was 12-18 % slower on r631 than r579 at `-ub 8192`; `GGML_SCHED_PREFILL_MOE_MERGE=0` recovered most
or all of it.  The default starts logged both `transport region exhausted: ... this slot wants ... MiB
(slots=N)` and `h2d_stage_buffer: ... a ... MiB pipeline buffer exceeds the transport region's per-slot
capacity (...)`, and the merge-off / r579 starts logged neither.

## Root cause

r619's prefill MoE up+gate split merge puts a same-layer routed `MUL_MAT_ID` up+gate pair into ONE scheduler
split so the backend pair fusion (`pair=`) can fire.  The slab H2D transport unit was still
`llama_model::max_host_expert_slice_bytes()` (the largest single host-expert table per device), so the merged
pipeline buffer (both tables) exceeded `stage_region / depth`.  `h2d_stage_buffer()` served slot 0 at its real
`new_size` (above the per-slot capacity), consuming the region; slot 1 then failed and every merged split
fell back to the scheduler's serial whole-table upload.

The reporter's UD-IQ4_XS tree is incomplete on this box (only shard 4 is present), so the same class was
reproduced with Qwen3.6-35B-A3B UD-Q4_K_M on gfx1201 / ROCm 10.2:

```
HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=1 GPU_MAX_HW_QUEUES=2 GGML_CUDA_SLAB_HEADROOM_MIB=2048 \
MOE_HOST_LIMIT_FRAC=85 MOE_EXPERT_CACHE_MIB=4096 \
llama-cli -m Qwen3.6-35B-A3B-UD-Q4_K_M.gguf -ngl all --n-cpu-moe 40 --load-mode mmap \
  -c 16384 -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 8192 -t 16 --cache-ram 0 \
  -f <prompts/prose-rdna-boosts.txt twice, 10502 tokens> -n 1 --seed 42 --temp 0 \
  --no-display-prompt --single-turn -lv 4
```

Pre-fix (r636 tree):

* `transport buffer: 210 MiB` (largest single table)
* `SLAB_INIT ... transport_req=0.41 GiB` after depth 2 -> region 448 MiB / 2 slots = 224 MiB capacity
* `pipeline staging: 78 host-weight split(s), 2 buffer(s) of 288.0 MiB` (merged up+gate pair)
* `ggml_cuda_slab_arena_alloc_transient: dev=0: transport region exhausted: 290.0 of 448.0 MiB in use,
  this slot wants 290.0 MiB (slots=2). The scheduler falls back to its SERIAL upload (slow) for this pass.`
* `h2d_stage_buffer: device 0: a 288 MiB pipeline buffer exceeds the transport region's per-slot capacity
  (224 MiB = 448.0 MiB region / 2 buffer(s)), so staging is refused for this pass and the split takes the
  serial whole-table upload.`
* prompt eval: 2849.10 ms / 10502 tokens = **3686.07 t/s**

## Fix (block `0012`, r637)

`llama_model::max_host_expert_split_bytes(bool merge_up_gate)` returns the larger of
`max_host_expert_slice_bytes()` and the per-device slice sum of each layer's host `ffn_gate_exps` +
`ffn_up_exps` pair (the meta split-state rule shared with staging; `merge_up_gate=false` under
`GGML_SCHED_PREFILL_MOE_MERGE=0` keeps legacy single-table sizing).  `llama_context` publishes it as the slab
transport unit and reserves 2048 B per staged input (4096 B for a merged pair).  Arithmetic is unchanged.

Fixed default on the same shape:

* `transport buffer: 288 MiB` (largest split set, merged pair)
* transport region request 576 MiB at depth 2 -> 2 buffers of 288 MiB, zero refusal warnings
* `pipeline staging: 78 host-weight split(s), 2 buffer(s) of 288.0 MiB`
* `prefill MoE fusions ... pair=0/78` (staged pair fusion active)
* prompt eval: 2296.41 ms / 10502 tokens = **4573.22 t/s** (**+24.1 %** over pre-fix 3686.07)
* fixed merge-on 4599.80 t/s vs fixed merge-off 4398.69 t/s (+4.6 %, pair fusion restored)

Greedy text (no `-lv`, `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`) is identical default vs
`GGML_SCHED_PREFILL_MOE_MERGE=0`: `7b48d530a2a9`.

## Gate and validation

Gate **83** `scripts/gate-prefill-merge-transport.sh` drives the two-ubatch partial-arena shape above: mechanism
arm must log no `transport region exhausted` / `per-slot capacity` refusal, a non-empty pipeline staging line,
`transport buffer` unit >= merged pipeline buffer size, staged `pair>0`, no `stage_buffer returned NULL`;
default == merge-off greedy hash; GPU journal clean.  Pre-fix fails the unit/capacity checks.

Validated on tree `ffbbd6f19862ce0ee0020b3222ae52c6a1605611` (derived tip `795825b6c`, release
`v20-9c6a37dab-r637`): `validate-set.sh` PASS; whole-set `all` build rc 0; `check-gen-docs.sh` PASS;
`check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 %**; gate 83 PASS gfx1201 and gfx1100 (`fingon`);
`gate-stage-keepup.sh` sections E+G PASS (`set=468 served=468 declined=0`, `4c86f56df048` / `e2dde701fc04`);
`gate-host-pool.sh` **60/60** (`83d058e8af9c`, KLD `0.000000 / 100.000 %`); `gate-moe-residency-repro.sh
--quick` PASS (4/4 + rows-host 4/4 `86b796d314e3`, acceptance 0.68836); coherence Qwen3.5-4B Q8_0
`111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor); cross-arch gfx1100 (`fingon`) build rc 0 + coherence
9B `116 chars sha=0fcee4c7c9cb`, gfx1151 (`halo`, APU) build rc 0 + coherence 4B
`111 chars sha=7e6229b260f6`; GPU journal clean.
