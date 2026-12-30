# r692 — I8/Q4KW gfx11 port (Glimmer 1.5 30B Q4_K_XL) + gfx1151 `MMQ_FEW_MULTI`

Date: 2026-12-29. Delivery tree: `v20-96585a55b-r692` (tree
`527906a1f3115d23c46d4bb12416fec5a020eabd`, derived tip `e0e7ee1df`, base `96585a55b`); experimental build
`e0e7ee1df` + campaign diffs on `fingon` (gfx1100, RX 7900 XTX, 24 GiB) and `halo` (gfx1151, Radeon 8060S,
123 GiB unified).  **Experimental only:** all patches are campaign backups under `../patches/`; nothing is
folded into the delivery, committed, pushed, tagged or released, and no new env/option/block/TODO was created.
Q4KW keeps its existing opt-in `GGML_CUDA_Q4KW=1` (default OFF) with `GGML_CUDA_Q4KW_GLU=0` /
`GGML_CUDA_Q4KW_CACHE=0` as the A/B kills.  Default-off path is inert.

## Patches

* **`../patches/2026-12-29-q4kw-gfx11-prefill-only.diff`** (sha256 `1a0d8bbc...`, applies to clean r692) —
  the final gfx11 design: **prefill-only over the original `block_q4_K` weight layout, no repack; decode is
  the untouched stock path.**
  * `prepare_graph` on gfx11 scans the graph with the same eligibility rules (dense contiguous Q4_K weights,
    `ne[0] % QK_K == 0`, `ne[1] % 16 == 0`, F32 contiguous src1/dst, no scale, `token_embd` blocked) but
    only records the weight data pointers in `g_q4kw_rdna3_eligible`; it does **not** allocate the 4 MiB
    activation buffer, repack anything, or invalidate the stock cache.  Census line (under the existing
    `GGML_CUDA_Q4KW` opt-in, no new env): `Q4KW: gfx11 prefill-only: N Q4_K weight tensor(s) eligible (no
    repack) dev=D` (417 on Glimmer, 12 dense Q4_K on Qwen4 GSQ).
  * `ggml_cuda_q4kw_should_use` on gfx11 is true only for `src1->ne[1] > 32` (prefill) on an eligible weight;
    `T <= 32` falls through to the exact stock MMVQ/MMQ/MMB decode kernels (bit-identical decode logits).
  * `ggml_cuda_q4kw_rdna3_prefill_weight(src0, src1, cc)` is the narrow fusion guard used only by the
    prefill-competing matchers: gate+up GLU pair (calls `q4kw_mul_mat_glu` for T > 32), MMQ pair and dense
    SwiGLU-mmq.  Decode/verify fusions (`few_multi`, MMVQ dual-output/row-concat, MMVQ GLU, MMQ/MMB decode)
    are untouched on gfx11 because the weights are not repacked.
  * FP16-WMMA prefill kernels read original `block_q4_K` through `q4kw_w_hdr` / `q4kw_w_qs_half` accessors
    (RDNA4 keeps its repacked `q4kw_tile` reads unchanged); gfx11 uses the non-coop templates: regular
    `<8,1,1,3>` (<=48), `<8,1,1,4>` (<=64), `<8,1,1,8>` (>64); fused SwiGLU `<4,1,3>` (<=48), `<4,1,4>`
    (<=64), `<4,2,4>` (>64).  `<8,1,1,8>` was measured best at pp512 (1354 t/s vs 1313 for `<4,2,2,4>` and
    1206 for `<2,4,4,2>`; SwiGLU `<4,4,2>` was worse at 1215).
  * `k_f32_to_f16_tile`/`f16_tile` and the prefill helpers remain the gfx11-adapted 16-half fragment path.
* **Superseded instrument: `../patches/2026-12-29-q4kw-gfx11-port.diff`** (sha256 `8ded7e4e...`) — the first
  gfx11 port, which kept the RDNA4 in-place repack + pure-INT32 WMMA decode (T<=32) as well as the FP16
  prefill.  It measured prefill +14.6..16.3 % on gfx1100 / +7.0..7.8 % on gfx1151 but a **decode regression**
  of -13.0 % (gfx1100) / -3.3 % (gfx1151) at tg128 because the repacked layout forces the Q4KW decode path and
  the 16x16x16 INT8 WMMA wastes 15/16 of its token columns at T=1 while gfx1100's stock Q4_K MMVQ is fast.
  Decode-parity experiments on that base (all recorded, none enough): skip invalid-token Y loads + contiguous
  gfx11 Q8 fragment layout + `token=2e+hi` mapping + compile-time NCOLS=1..8 specialisation + NWARPS tuning
  (8 best) reached 44.96 t/s (-7.3 % vs stock 48.5; skipping the quant launches entirely read 46.48, -4.1 %);
  a shared-tile dot kernel over the repacked layout read 41.75, and the warp-quant/multi-entry q8-cache
  attempt did not close the gap.  The redesign above eliminates the regression by not repacking on gfx11 at
  all.
* **`../patches/2026-12-29-mmq-few-multi-gfx1151.diff`** (sha256 `e8aa4f7d...`, one line on r692): admits
  RDNA3_5 in `ggml_cuda_mul_mat_q_few_multi_supported` (`RDNA3_0 || RDNA4` → `RDNA3 || RDNA4`); the multi
  launch already uses the same `mul_mat_q_few_wmma_wide` kernel gfx1151 selects for single few-row matmuls.
  Applies cleanly after the prefill-only patch (verified on clean r692).

## Setup

Glimmer 1.5 30B Q4_K_XL (`muse-glimmer`, 52 dense layers, hidden 6656, q 4096 / kv 256, 32 q / 2 KV GQA 16,
head 128, 418 Q4_K weight tensors; `token_embd` blocked → 417 eligible).  `HIP_VISIBLE_DEVICES=0
ROCBLAS_USE_HIPBLASLT=0`, `-ngl 99 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512`.  Greedy text:
`prompts/prose-rdna-boosts.txt -n 16 --seed 42 --temp 0 --single-turn --no-display-prompt` (no `-lv`).
Qwen4 cross-family control: `Qwen4-35B-A3B GSQ-RCO-IQ3_S` scratch shard pair (12 dense Q4_K weights).

## Oracles

### Greedy text (identical on/off, both boxes)

| model / box | Q4KW=0 | Q4KW=1 |
|---|---|---|
| Glimmer, fingon (gfx1100) | `65 chars sha=ffae1bf513fd` | `65 chars sha=ffae1bf513fd` |
| Glimmer, halo (gfx1151) | `65 chars sha=ffae1bf513fd` | `65 chars sha=ffae1bf513fd` |
| Qwen4 GSQ default (fingon, Q4KW off) | `97 chars sha=01bd36d716b0` | — |
| Qwen4 GSQ opt-in (fingon, 12 dense Q4_K weights eligible) | `97 chars sha=01bd36d716b0` | `90 chars sha=705847fd24a5` (family-switch near-tie; default unaffected) |

Logs: `r692-q4kw-gfx11-text-{off,on}.log`, `r692-q4kw-halo-text-{off,on}.log`,
`r692-q4kw-gfx11-qwen4-text-{off,on}.log`.  Census on Glimmer: `Q4KW: gfx11 prefill-only: 417 Q4_K weight
tensor(s) eligible (no repack) dev=0`.

### Prefill-logit family-switch KLD (`--ab "GGML_CUDA_Q4KW=0"`, `--candidate-env "GGML_CUDA_Q4KW=1"`, kv q8_0, ctx 2048 chunks 3 ub 2048, pin `ROCBLAS_USE_HIPBLASLT=0`)

| box | base PPL | candidate mean KLD / same-top-p | same-kernel control (ub256) | verdict |
|---|---:|---|---|---|
| fingon gfx1100 | 7.8167 | **0.000396 / 99.022 %** | 0.000001 / 100.000 % | PASS (absolute limits) |
| halo gfx1151 | 7.8227 | **0.000391 / 98.794 %** | 0.000000 / 100.000 % | PASS (absolute limits) |

Logs: `r692-q4kw-gfx11-kld-prefill-familyswitch.log`, `r692-q4kw-halo-kld-prefill-familyswitch.log`.

### Decode-width family-switch KLD (`--ub 1`, kv q8_0, ctx 512 chunks 4) — now exact (stock decode)

| box | base PPL | candidate mean KLD / same-top-p | same-kernel control (ub256) | verdict |
|---|---:|---|---|---|
| fingon gfx1100 | 6.2181 | **0.000001 / 100.000 %** | 0.000485 / 98.725 % | PASS (absolute limits) |
| halo gfx1151 | 6.2184 | **-0.000001 / 100.000 %** | 0.000496 / 99.314 % | PASS (absolute limits) |

Decode (T<=32) is bit-identical arithmetic to the stock path: the prefill-only gfx11 design leaves the
weights and the exact Q8_1 decode kernels untouched.

### Other kernel branches (fingon)

| ub | path exercised | base PPL | candidate mean KLD / same-top-p | verdict |
|---:|---|---:|---|---|
| 32 | stock decode (T<=32, Q4KW inactive) | 6.2354 | 0.000000 / 100.000 % | PASS |
| 48 | non-coop prefill `<8,1,1,3>` + swiglu `<4,1,3>` | 6.2354 | 0.000444 / 99.020 % | PASS |
| 64 | non-coop prefill `<8,1,1,4>` + swiglu `<4,1,4>` | 6.2179 | 0.000415 / 99.314 % | PASS |

Logs: `r692-q4kw-gfx11-kld-ub{32,48,64}-familyswitch.log`.

### Qwen4 GSQ cross-family prefill point (12 dense Q4_K weights eligible)

`gate-prefill-logits.sh --family-switch --model <Qwen4 GSQ> --kv q8_0 --ctx 512 --chunks 4 --ub 512`
(`r692-q4kw-gfx11-qwen4-kld-familyswitch.log`): base PPL 5.5220 (control 5.6066); candidate mean KLD
**0.020691 / 94.412 %** vs same-kernel control **0.024325 / 93.824 %** → PASS under the §46 control
calibration (candidate no worse than the control on both metrics), over the absolute limits on that point.
Q4KW is a lossy numeric family switch, so it stays opt-in default OFF; the Glimmer default-off text is
unchanged and Q4KW=1 flips the Qwen4 greedy near-tie.

### Op-matrix instrument gap (recorded)

`test-backend-ops -o MUL_MAT -p type_a=q4_K` passes **229/229** on both boxes, but it is **not** a Q4KW oracle:
the eligibility requires `src0->ne[1] % 16 == 0` and the only weighted `q4_K` test case has `m=6170` (not a
multiple of 16), so the path never fires (no census line).  The KLD/text points above are the op-level oracle
for this port; a multiple-of-16 weighted Q4_K test case is owed if this is ever promoted.  (The RDNA4
snapshot record's 229/229 claim has the same limitation.)

## Timing (interleaved 2 rounds, `-r 1`, no parallel, pins, `-p 512,2048,4096 -n 128`, q8_0 KV, ub 512)

### fingon — gfx1100 (RX 7900 XTX)

| test | Q4KW=0 (r1 / r2) | Q4KW=1 (r1 / r2) | delta |
|---|---:|---:|---:|
| pp512 | 1171.63 / 1165.45 | 1346.66 / 1341.50 | **+14.7..+15.0 %** |
| pp2048 | 1150.08 / 1150.41 | 1326.89 / 1329.32 | **+15.3..+15.6 %** |
| pp4096 | 1136.60 / 1139.29 | 1312.54 / 1315.34 | **+15.5 %** |
| tg128 | 48.42 / 48.47 | 48.38 / 48.38 | −0.1..−0.2 % (**parity / noise**) |

### halo — gfx1151 (Radeon 8060S)

| test | Q4KW=0 (r1 / r2) | Q4KW=1 (r1 / r2) | delta |
|---|---:|---:|---:|
| pp512 | 480.25 / 479.06 | 559.49 / 558.99 | **+16.4..+16.5 %** |
| pp2048 | 462.16 / 462.19 | 532.83 / 532.88 | **+15.3 %** |
| pp4096 | 450.68 / 450.05 | 520.13 / 520.03 | **+15.4..+15.5 %** |
| tg128 | 14.04 / 14.04 | 14.03 / 14.03 | −0.07 % (**parity / noise**) |

Raw logs: `r692-q4kw-gfx11-bench-rounds.log`, `r692-q4kw-halo-bench-rounds.log`.  The prefill-only gfx11
design gives a slightly smaller prefill win than the repacked port on gfx1100 (+15 % vs +15..16 %, because
weights are read unrepacked) and a **larger** win on gfx1151 (+15.3..16.5 % vs +7.0..7.8 %) while removing
the decode regression entirely (both boxes now match the stock decode within noise).  The arm has no extra
steady-state VRAM on gfx11 beyond the FP16 activation tile pool.

## I8.2 — gfx1151 `MMQ_FEW_MULTI`

Patch `../patches/2026-12-29-mmq-few-multi-gfx1151.diff` (one line): halo W16 census now logs
`rdna-few-waves: mmq_few_multi type=q4_K n=2 ncols=16` and `ncols=12` (before the patch only `mmq_few_wmma
type=q4_K max_waves=9`).  Text on/off identical (`65 chars sha=ffae1bf513fd`), `test-backend-ops MUL_MAT
type_a=q4_K` 229/229, and pp16 timing is flat/noise (off 192.40 / 194.00 vs on 191.33 / 191.19 t/s).  It is
an exact mechanism (same arithmetic, one launch + one src1 quantisation) already enabled on RDNA3_0/RDNA4; no
throughput win was measurable at pp16 on halo, so it is recorded as the gfx1151 gap closed with the same
exact kernel and census, not as a measured win.  Gate 85 (`gate-rdna-verify-step.sh`) was updated in this
session to expect `mmq_few_multi` on gfx1151 as well (the delivery gate change is staged with the campaign
patch; it requires the one-line admit to be folded before it runs green on the current release tree).

## Gates / shared-code neutrality

* `scripts/check-shlib-symbols.sh` PASS 16/16 on both boxes (experimental build).
* `scripts/check-gpu-faults.sh` kernel journal clean on both boxes (also clean after each KLD gate).
* Default path: `GGML_CUDA_Q4KW` unset → `q4kw_enabled()` false fast-path; `prepare_graph` returns before
  any scan/repack; `q4kw_rdna3_prefill_weight` is a no-op; eligible sets empty.  Glimmer default-off is
  `ffae1bf513fd` and Qwen4 GSQ default is the unchanged fingon anchor `01bd36d716b0`.
* Both boxes were restored to clean r692 `e0e7ee1df` and rebuilt after the experiments; both campaign
  patches were checked to apply cleanly to clean r692 (individually and in sequence).

## Residuals / findings

* **Decode regression resolved by construction:** gfx11 Q4KW is prefill-only on the original weight layout;
  `T <= 32` is the exact stock decode path (tg128 parity on gfx1100 and gfx1151; decode-width KLD
  0.000000/-0.000001).  The RDNA4 arm (in-place repack + INT32-WMMA decode) is unchanged from the snapshot
  and was not re-measured here (no RDNA4 box this session); its recorded -3.2 % tg128 remains an RDNA4
  follow-up up front of any default-on decision there.
* **Lossy family switch:** prefill FP16-WMMA vs stock exact Q4_K: Glimmer KLD 0.000391..0.000396 / 98.8..99.0 %
  (passes absolute limits), Qwen4 GSQ 0.020691/94.412 % vs same-kernel control 0.024325/93.824 % (control-pass
  only).  Q4KW therefore stays opt-in default OFF; `HIGH-SPEED.md` documents it as a lossy prefill option.
* **Credit/licensing owed before any promotion:** the kernels are adapted from ruuts'
  `github.com/ruuts/muse-glimmer-1.5-r9700` (MIT) `q4kw-rdna4.cuh`; a `third_party/` attribution record +
  `CONTRIBUTORS.md` row must travel with a promotion (not created here — no promotion).
* **Op-matrix gap:** `test-backend-ops MUL_MAT q4_K` weighted cases are not 16-row multiples and never fire
  the path; KLD/text are the oracle.  A multiple-of-16 weighted case is owed at promotion.
* **gfx1151 `MMQ_FEW_MULTI`:** mechanism fires and is exact, pp16 flat/noise; gate 85 updated in
  `scripts/gate-rdna-verify-step.sh` (travels with the one-line patch fold).
* **Not done from I8:** Q4KW Q5_K/Q6_K/Q8_0/IQ4_NL breadth, MoE/routed Q4_K Q4KW, `MMQ_FEW` Q4_K `2xint2`
  loader on gfx1151 (the gfx11 mirrored fragment layout still needs the full row in both half-warps;
  untouched), RDNA4 re-measure.
