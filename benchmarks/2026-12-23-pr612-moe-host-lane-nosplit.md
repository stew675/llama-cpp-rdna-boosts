# PR #612 — MoE host-lane safety and identity no-split (r611)

**PR.**  `stew675/llama-cpp-rdna-boosts#612`, contributor `@zhq445078388`, two standalone commits on
`v20-6a72ead81-r604`, folded into blocks `0011` + `0012` + `0016` + `0019` (r611 tree
`9b4f11ac66c9e08ace64896b35e82760d9e54705`, derived tip `db82202f3`).  The kill switch ships default ON
(`GGML_SCHED_MOE_IDENTITY_NOSPLIT=0` disables).  The contributor's Windows arms remain theirs.

## Claims checked on Linux gfx1201 / ROCm 10.2

`test-sched-nosplit` is CPU-only and covers kill-switch `=0` (hook not consulted, input copy kept),
default-on collapse (two consumers -> one split, `src0` stays host master), runtime true->false->true
fallback, reset + fresh graph, and same-graph reset + realloc: **5/5 PASS**.

| arm | OFF / kill switch | ON (default) | text |
|---|---|---|---|
| Qwen3.6-35B-A3B UD-Q4_K_M, 2 GPUs `-sm layer -cmoe -lme auto`, `llama-bench -p 512 -n 128 -r 3` | pp512 5276.86, tg128 78.86 t/s | pp512 5306.31, tg128 **84.56 t/s** (+7.2 %) | identical `4ac3a523160f` (greedy n32) |
| Qwen4-35B-A3B Q4_K_M + `draft-mtp` n4, 2 GPUs `-sm layer -cmoe -lme auto` | PP 112.9, TG 90.4 t/s | PP 131.3, TG **112.6 t/s** | identical `306 chars sha=8ea3b0c3a4dc` |
| Flash-Next STEW675-IQ4_NL, 3 GPUs `-sm layer -ncmoe 47 -lme auto` (`--load-mode mmap --lazy-mode on --lazy-size 2048`), no MTP | PP 91.9, TG 38.2 t/s | PP 90.9, TG 39.1 t/s | identical `156 chars sha=83d058e8af9c` |
| Same model + `draft-mtp` n3 | PP 78.5, TG 70.6 t/s | PP 83.7, TG **78.5 t/s** | identical `156 chars sha=83d058e8af9c` |

Mechanism on Qwen3.6 (`-lv 4`): `MoE identity no-split: 120 routed host weight(s) uncopied, graph has 3
splits` versus 43 splits disabled (reserve graph 143 / 51); on STEW675-IQ4_NL: 141 uncopied, 4 splits versus
49 decode splits, arena 61,100 MiB at 100 % residency (all 141 tables identity).  `-sm tensor` is inert by
design (Meta hook NULL); its 3-device STEW675-IQ4_NL arm shows the remaining opportunity: 423 device tables
`FULLY RESIDENT`, `takeover=57`, but `splits = 141 / 49` — scoped in
`wip/moe-identity-nosplit-tensor-split/`.

## Gate ladder (Linux gfx1201 / ROCm 10.2)

`validate-set.sh` PASS (strict 21/21, rung 0 unexplained / 4 new env, closure 4 within ratchet 32, block
syntax 63, hub churn 0, credit 0 debt, check 14 OK); whole-set `all` build rc 0; `check-shlib-symbols.sh`
16/16; `check-gen-docs.sh` OK; `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-moe-promise.sh
--seq-only` PASS (`broken=0 repaired=0 stale=2304`); `gate-moe-residency-repro.sh --quick` PASS (claim 4/4
`86b796d314e3`, rows-host 4/4, pressure/trigger agree, evictions 9169, acceptance 0.68836);
`gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`, 3-device
tensor); `gate-host-pool.sh` 61/61 (all host-pool arms, journal clean); `test-backend-ops -o MUL_MAT_ID`
1793/1793; coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor; GPU
journal clean over the gate windows.  `check-offline-tests.sh` PASS (4 environment-exempt); cross-arch builds rc 0 + coherence gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `111 chars sha=7e6229b260f6`).
