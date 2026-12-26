# Fresh-session prompt — rebase onto the latest `origin/main` + prepare promotion into the delivery

Use this prompt to start the next session. It has two goals, in this order:

1. **Rebase the campaign onto the latest `origin/main`** (new delivery release) and re-validate it.
2. **Assess and prepare merging the campaign work so far back into the delivery** (block amendments,
   defaults/kill switches, records) while keeping `wip/nemochonk-prefill/` **OPEN** for the remaining
   work.

---

> Continue the NemoChonk prefill campaign in `~/llama-cpp-rdna-boosts` on branch
> `wip/nemochonk-prefill`, with the focus: **pull in the latest `origin/main` (new delivery release),
> rebase the campaign onto it, re-validate everything, then assess and prepare merging what we have so
> far back into the main delivery while keeping the campaign open for the remaining work.**
>
> Read first, in order: `wip/nemochonk-prefill/README.md`, `wip/nemochonk-prefill/PLAN.md`,
> `wip/nemochonk-prefill/HANDOVER.md`, the newest sections of `wip/nemochonk-prefill/MEASUREMENTS.md`
> (§20 and §21), `wip/nemochonk-prefill/patches/README.md`, and `AGENTS.md` (delivery policy).
>
> ### Current state (as left at 2026-12-26, after §21)
>
> - Delivery repo branch `wip/nemochonk-prefill` is at **`3706bc26`** (docs/decode follow-up on top of
>   `6667ead1`), based on `origin/main` r646 (`fc7ccb01`, release `v20-9c6a37dab-r646`, base
>   `9c6a37dab`, delivery tip `980a905a3`, delivery tree
>   `6cc48f23d5198bdef67a78c743e401f9415978cf`). Nothing is in delivery `patches/`, no delivery
>   default changed, no `TODO.md` item opened/changed, no block proposed. Do not archive the campaign.
> - Fork checkout `~/llama.cpp`: branch `wip/nemochonk-prefill`, tip **`fb2137072`** (tree
>   `bd0dae3613ae67d2a9a58c33a3cc4221f9c6d5ca`), delivery tree base `980a905a3` (applied from
>   `9c6a37dab`). `build-rocm` is built at that tip (targets `ggml llama-cli llama-bench
>   llama-perplexity test-recurrent-state-depth -j 14`). **Never push `~/llama.cpp` anywhere.**
> - WIP code backups under `wip/nemochonk-prefill/patches/`: `0001`–`0019` (`git format-patch`) plus
>   `nemochonk-prefill-step1-6-net.patch` (`980a905a3..fb2137072`); r637 net diff preserved as
>   `nemochonk-prefill-step1-6-r637-net.patch`. `0019` = `fb2137072` (STEP 6 bit 12: fused NemoChonk
>   prefill GDN conv + front).
> - Recommended WIP configuration (all switches default-off in the delivery):
>   ```
>   LLAMA_NEMOCHONK_SPARSE_TOPK=3
>   LLAMA_NEMOCHONK_INDEXER_TOPK=1
>   LLAMA_NEMOCHONK_STEP3=3
>   LLAMA_NEMOCHONK_MXFP4_EXPERT=3
>   LLAMA_NEMOCHONK_STEP5=5
>   LLAMA_NEMOCHONK_STEP6=8191
>   LLAMA_NEMOCHONK_DERIVED_MASK=1
>   ```
>   (STEP6 bits 0–12; `DERIVED_MASK=1` is the derived causal kq mask + 2 % host compute margin.)
> - Latest oracles (all exact/green): pinned 8K text `117 chars sha=77e8cc853f26`; production-default
>   8K text `110 chars sha=c9756d944848`; 8K/32K final-token logits `0.000000` vs §20 dumps (new §21
>   dumps `results/step21-convfront-logits-{8192,32768}.bin`); 32K prefill-logit KLD
>   **0.000570 / 98.968 % PASS** against `~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld`;
>   MTP 8K plain `--spec-type none` == `draft-mtp` (`sha=77e8cc853f26`); `test-recurrent-state-depth`
>   PASS (`total failures = 0`); 299K pinned `sched_reserve` ROCm0 compute buffer **4420.72 MiB** +
>   ROCm_Host **491.09 MiB**, arena **17473.9 MiB** > 8225.3 MiB floor, prompt eval **1228.9 tok/s**
>   (+10.0 % vs 1116.79 baseline); decode unchanged (`-n 1024`: no-WIP 46.86, STEP6=4095 46.99,
>   STEP6=8191 47.04 tok/s, within 0.4 %); census `NEMOCHONK_STEP6 conv_front_fused C=16896 T=8188
>   nh=24 r=3 nv=64 qk_blocks=12 v_blocks=9 snaps=1`.
> - Shipping-default perf (§21, hipBLASLt enabled, `-b 8192 -ub 8192 --host-experts auto`, all include
>   `DERIVED_MASK=1`): 32K **4549.6 tok/s** median vs STEP6=4095 4439.5 (**+2.48 %**); 131K 3285.7 vs
>   3213.5 (**+2.25 %**); 64K flat within run noise (6 pairs); paired 32K kernel profiles: base 7362.0
>   ms -> new 7173.4 ms (**-188.7 ms, -2.56 %**; conv+front 584.7 -> 371.7 ms).
> - Model/box: `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf`,
>   MTP head `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`; one R9700 gfx1201, `build-rocm`, ROCm 10.2.
>
> ### Task 1 — rebase onto the latest `origin/main` and re-validate
>
> 1. `git fetch origin` in `~/llama-cpp-rdna-boosts` and inspect the new release: `git log
>    --oneline origin/main`, `release.json` (new base commit / delivery tip / tree / block counts / new
>    release tag). Read `AGENTS.md` and `scripts/README.md` for the current release mechanics and any
>    policy changes since r646.
> 2. Rebase the delivery repo branch: `git rebase origin/main` on `wip/nemochonk-prefill` (resolve any
>    record conflicts carefully; follow the WORKLOG rollover rule if the date changed; never edit dated
>    validation records in place — add a new dated section). Do not force-push anything yet; keep
>    `wip/nemochonk-prefill/` intact and the campaign OPEN.
> 3. Re-cut the fork checkout from the new delivery tree: in `~/llama.cpp`, check out the **new
>    `release.json.base` commit** (not `master`), apply the new delivery set with
>    `scripts/apply-all.sh .` (strict `git am`) on a clean `wip/nemochonk-prefill` branch and confirm the
>    applied tree equals the new `release.json.tree`. Then re-apply the campaign WIP patches
>    (`patches/0001`–`0019` in order, or the net diff) onto that tree; resolve conflicts in the shared
>    files (`gdn-conv.cu`/`gdn-conv.cuh`/`ggml-cuda.cu`, `norm.cu`/`norm.cuh`, `unary.cu`/`unary.cuh`,
>    `lightning-indexer-topk.cu`, `ggml-backend.cpp`, `ggml-cuda-try-fuse.cu`,
>    `src/models/nemochonk.cpp`, etc.), keeping every WIP switch default-off in the delivery.
>    Rebuild: `cmake --build build-rocm --target ggml llama-cli llama-bench llama-perplexity
>    test-recurrent-state-depth -j 14`.
> 4. Re-run the full oracle set on the new base (pinned `MOE_EXPERT_HEATMAP=load
>    ROCBLAS_USE_HIPBLASLT=0` for text/logits/KLD/MTP/rollback; production-default for perf; one GPU
>    job at a time; `HIP_VISIBLE_DEVICES=0`; `timeout` every run; no `-lv` on text/hash arms, `-lv 4`
>    on census arms; never set indexer census / MXFP4 debug on timing arms):
>    - pinned 8K same-seed text `77e8cc853f26`; production 8K text `c9756d944848`;
>    - final-token logits 8K/32K via `tools/logits-dump` + `tools/compare-logits.py` vs the existing
>      §20/§21 dumps (expect 0.000000) — record new dumps if the new base legitimately changes the
>      delivery base artifacts;
>    - 32K prefill-logit KLD gate (`--base` from the new release's recorded base; if the new delivery
>      base changed the dense/GDN kernels, re-record per the gate's method or use the existing base as
>      the task's oracle instructions say; mean KLD <= 0.005, same-top-p >= 98 %);
>    - MTP 8K plain == draft-mtp; `test-recurrent-state-depth` PASS; 299K pinned reserve
>      (`-c 300032 -ub 8192 -lv 4`, compute buffer + host + arena floor + prompt eval); decode unchanged
>      (`-p 0 -n 1024 -ub 512 -r 1`, interleaved with/without WIP);
>    - non-vacuity censuses (`conv_front_fused`, `sparse FA ... derived=1`, `gdn_scan_bv32`,
>      `TAIL_PREFILL`, `ffn_act_bf16`, `kkt_stage_k`, `filter_opt`, split-after-down);
>    - shipping-default perf 32K/64K/131K interleaved vs the pre-rebase numbers (and STEP6=4095 vs
>      8191 for bit 12); a 32K paired kernel profile on the new base.
> 5. Record the rebase and re-validation as a new dated section of `MEASUREMENTS.md` (§22+), back up
>    the re-cut WIP commits into `wip/nemochonk-prefill/patches/` (re-export `0001`–`0019` or
>    `0020`+ if new commits were made, plus a fresh net diff against the new delivery tree; keep the
>    old r646 net diff as a historical file), and update `patches/README.md`, `HANDOVER.md`, `README.md`.
>    If the new base forces a semantic merge or drops a WIP change, record it explicitly.
>
> ### Task 2 — prepare merging what we have into the main delivery, keeping the campaign open
>
> After Task 1 is green, the maintainer wants to consider **merging the campaign work so far back
> into the delivery** while **continuing the remaining campaign work** (STEP 6 leftovers + STEP 7:
> indexer cap_cols/radix, `ffn_act_f32` F32-store elision, MoE output add epilogue, routed
> MXFP4/attention/hc structural items, long-context residency/deep-context decode/MTP, promotion of
> remaining items later).
>
> 1. **Report findings and a proposed promotion plan first — do not touch delivery `patches/`,
>    defaults, `TODO.md` or blocks until the maintainer explicitly approves the plan.**  The plan must
>    state:
>    - which campaign mechanisms are ready to merge (all default-off WIP switches/patches, or a
>      subset), and what remains open in `wip/nemochonk-prefill/`;
>    - for each mechanism: the owning delivery block(s) to amend (a block is a LAYER; likely
>      `0004`/`0005`/`0006`/`0007`/`0012`/`0016`/… per `patches/README.md`), whether it moves a default,
>      and its kill-switch/opt-out env name (`FEATURE=0` where a beneficial feature becomes default-on
>      per the default-on policy);
>    - `scripts/numeric-defaults.tsv` classification for any default-on arithmetic-moving mechanism
>      (`exact` requires 0.000000 KLD / 100 % same-top-p or the recorded base floor; `family-switch`
>      needs the §46 record; `numeric exception` has the 0.005 / 98 % ceiling; `opt-in` stays off);
>    - `ENVIRONMENT.md` vs `DIAGNOSTIC.md` entries (both share section numbers; new envs go in one or
>      the other, with default and class), and any `INVARIANTS.md`/`benchmarks/`/`WORKLOG.md`/
>      `CONTRIBUTORS.md`/`patches/README.md` updates;
>    - known open points from §21: the +580.8 MiB 299K compute-buffer growth from bit 12's alloc deps
>      (arena still > 8225.3 MiB floor), the noisy 64K A/B, and the 131K indexer candidate distribution.
> 2. Once approved, implement the merge per `AGENTS.md`: amend the owning block commits on the fork
>    checkout (canonical re-cut from the delivery base via `scripts/apply-all.sh`; never hand-edit
>    committed patches), regenerate `patches/` (`scripts/make-patches.sh`) and `release.json`
>    (`scripts/make-release.sh`), run `scripts/validate-set.sh`, `scripts/check-credit.sh`,
>    `scripts/check-gen-docs.sh` if options/help changed, `gate-prefill-logits.sh` (per the changed
>    default path/base), the text/logits/MTP/rs-depth/census gates, cross-arch build checks
>    (gfx1100/gfx1151 where available) and cross-backend consistency for shared files;
>    update `patches/README.md`, `CONTRIBUTORS.md` (if any external credit rows change),
>    `ENVIRONMENT.md`/`DIAGNOSTIC.md`, `numeric-defaults.tsv`, `INVARIANTS.md`, `benchmarks/`,
>    `WORKLOG.md` (new dated entry; roll over the previous day per the WORKLOG rule), and the
>    release-shaped benchmark record. Do not create a new delivery block or a new/modified `TODO.md`
>    item without explicit maintainer approval.
> 3. **Keep the campaign OPEN**: do not move `wip/nemochonk-prefill/` to `archive/work/` and do not
>    write a resolution/closeout record yet. Leave the remaining-work list and any still-WIP code
>    (remaining STEP 6 experiments and STEP 7 items) documented in `README.md`/`HANDOVER.md`/
>    `MEASUREMENTS.md`, with their WIP backups under `wip/nemochonk-prefill/patches/` and their
>    switches default-off. `wip/CAMPAIGNS.md` should still show the campaign as open. If a subset is
>    merged into the delivery, record in the campaign what landed where, what is still WIP, and the
>    new delivery tree/tip it is based on.
>
> ### Policies and hygiene reminder
>
> - One GPU job at a time; `HIP_VISIBLE_DEVICES=0`; `timeout` every run; never run benchmarks in
>   parallel; never push `~/llama.cpp` (only the delivery repo `wip/nemochonk-prefill` branch may be
>   pushed for the campaign; any delivery/fork push follows the Pushing policy and only after the
>   maintainer's approval).  Large artifacts under `~/.cache/rdna-boosts/nemochonk-prefill/`, never
>   `/tmp`.
> - Report findings/open questions before any delivery-affecting change; no new/modified
>   `TODO.md` item or delivery block without maintainer approval; never create/modify delivery
>   `patches/` outside the approved plan; do not import/copy external engine source.
> - `llama-cli`: `--single-turn`, `--no-display-prompt` for scripted, no `-lv` for text/hash arms,
>   `-lv 4` for census arms, never `LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1` or
>   `LLAMA_NEMOCHONK_MXFP4_EXPERT_DEBUG=1` on timing arms.
> - `tests/test-backend-ops/common.h` still has the known `GGML_OP_COUNT == 110/111` static-assert
>   caveat; build the target binaries directly instead.
>
> Record commands/results in a new dated section of `wip/nemochonk-prefill/MEASUREMENTS.md` (§22+),
> back up new WIP commits into `wip/nemochonk-prefill/patches/` (updated/re-cut `0001`–`0019` plus
> new `0020`+ and a fresh net diff), update `patches/README.md`, `HANDOVER.md` and `README.md`, then
> commit and push the delivery repo `wip/nemochonk-prefill` branch.
