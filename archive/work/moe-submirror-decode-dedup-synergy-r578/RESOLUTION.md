# RESOLUTION — PR #584, dedup on devremap lag replay and sub-mirror miss repair (promoted r596)

**Status: PROMOTED (2026-12-22, r596) into existing blocks `0008` + `0012`.**  Contributor PR #584
(`@zhq445078388`, `yikuaier <445078388@qq.com>`) is the follow-up to #579 and #602.  The promotion review found the
PR carries **two** patches (`0001` +30/-10 and `0002` +11/-2): patch `0001` adds the pointer+length
`moe_cache_dedup_ids` overload and wires `MOE_EXPERT_CACHE_DEDUP` into `devremap_prep_locked`'s lag-replay loop;
patch `0002` wires the same overload into #579's `devremap_submirror_miss_repair_locked`.  Both ship, because
`0002` depends on `0001`'s overload.  DEDUP remains opt-in default `0`; no new environment variable was added.
The only changes are to the `access_locked` call list and the dedup accounting (`raw`/`uniq`/`skipped`); the raw
heat accumulation, `decay_call_locked` argument and the remap output loop are unchanged, so outputs are bit-identical
(default path untouched at `DEDUP=0`).

**Validation (Linux gfx1201 / ROCm 10.2, tree `8bc179090863b24c9587c5b43caec30d347f0ad6`).**  Qwen3.6-35B-A3B Q8_0
(`-ncmoe 24 -lme 8`) 1 GPU `-sm layer` and 3 GPU `-sm tensor`: default == `DEDUP=1` == `GGML_MOE_DEVREMAP_SUBMIRROR=0`
text `271 chars sha=8d733a56c740`; the `DEDUP=1` `-lv 4` teardown reads `decode_dedup=on (raw=46296 uniq=42213
skipped=8.8%)` on the Linux sub-mirror path (the earlier eager-only dedup was inert on devremap-serving tables).
The contributor's Windows 11 WDDM arms (`raw=904830 uniq=582783 skipped=35.6%`, +0.58 % TG) are theirs.

**Credit.**  `@zhq445078388` (`yikuaier <445078388@qq.com>`), PR #584, `register` row in `CONTRIBUTORS.md`; record
`WORKLOG.md` 261222.026, `INVARIANTS.md` r596, `patches/README.md` 261222.026, release `v20-6a72ead81-r596`.
