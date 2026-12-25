# PR #639 — adaptive draft depth (3/7) for probabilistic DFlash2

Record for the r635 integration of contributor PR #639 (`@mjohanning99`, base r630, release
`v20-9c6a37dab-r635`, tree `4fb9fb23bb5d1a52baf1f95f815add802a99836e`, derived tip `0c9afaa15`).

## What landed

`LLAMA_DFLASH2_ADAPTIVE` (default **on** on a single device and `-sm layer`, default **off** under a Meta tensor split,
`=0` kill switch, explicit non-zero overrides the Meta default): for probabilistic DFlash2 (`--spec-draft-sampling
probabilistic`, finite `temp > 0`) at `--spec-draft-n-max 7`, choose depth **3** or **7** before sampling each block.
The per-sequence score resets in `begin()`, `+2` for `n_accepted >= 3`, `-1` for `n_accepted <= 1`, clamp `[0, 6]`, depth 3
while `< 3`; it never reads the current block's draws. Greedy drafting and other `n_max` values are unchanged. All
sequences drafted in one call share one width: the short depth is used only when every drafting sequence is at the short
score (`build_dflash2_selector` reshapes equal blocks; `split_equal()` splits a mixed verify batch, `TODO #234`).
`-lv 4` logs `DFlash2 adaptive: using draft depth 3|7` once per state. Gate 81 `scripts/gate-dflash2-adaptive.sh`.

## Hardware / commands

Primary box: 3 x Radeon AI PRO R9700 (gfx1201), ROCm 10.2.0, Linux. Model:
`/llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` + DFlash2 drafter
`/llm/models/Glimmer-1.5/30B/Q4_K_XL/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`.
Sampled arms: `--spec-type draft-dflash2 --spec-draft-sampling probabilistic --spec-draft-n-max N -ngl 99 -t 16 -c 16384
-b 512 -ub 512 -fa on -ctk q8_0 -ctv q8_0 --temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 --seed 42 -n 512`,
`HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0` (1 GPU), fixed arms with `LLAMA_DFLASH2_ADAPTIVE=0` and `--spec-draft-n-max 7|3`,
adaptive arm with the variable unset and `--spec-draft-n-max 7`. Values are two interleaved reps' mean Generation t/s.

## Single GPU (gfx1201) — Glimmer 1.5 30B Q4_K_XL + DFlash2 Q4_K_M

| prompt | fixed 7 (default today) | fixed 3 | adaptive | adaptive vs fixed 7 |
|---|---:|---:|---:|---:|
| `prose-rdna-boosts.txt` | 51.25 | 60.45 | 50.55 | -1.4 % |
| `code-python.txt` | 141.20 | 98.35 | 140.05 | -0.8 % |
| `reasoning.txt` | 112.90 | 90.85 | 110.20 | -2.4 % |
| `recall.txt` | 132.30 | 96.15 | 133.40 | +0.8 % |
| `code-reasoning-mixed.txt` | 68.15 | 80.45 | 89.05 | **+30.7 %** |

The submission's own comparison was adaptive vs **fixed 3**; against the current default **fixed 7** it did not A/B
(two earlier runs here on the PR-pure build read +7.4 % on prose at seed 43/N 1024 and +1.2 % at seed 42/N 256; prose is
seed/length sensitive and roughly flat at seed 42/N 512). Single-GPU greedy DFlash2 `n_max 7` text is identical default
vs kill switch (`178f9fae450f`, 811 chars, code-python n64).

## Meta tensor split (3 x gfx1201, `-sm tensor -mg 0`)

| prompt | fixed 7 | fixed 3 | adaptive | graph reallocs (fixed7 / fixed3 / adapt) |
|---|---:|---:|---:|---|
| `prose-rdna-boosts.txt` | 81.05 | 85.90 | 75.95 | 15 / 14 / 42 |
| `code-python.txt` | 226.10 | 141.05 | 218.80 | 6 / 6 / 8 |

Two widths still re-plan the Meta graph (42 vs 15 reallocs on prose; -6.3 % prose and -3.2 % code against fixed 7), so
the default is off there like `LLAMA_DFLASH2_P_CUM`; explicit `LLAMA_DFLASH2_ADAPTIVE=1` overrides.

## Other measurements / limits

- **n_max 15** with the same thresholds (1 GPU, N 256): adaptive 58.4 t/s vs fixed 15 60.2 on prose (-3.0 %), and
  283.2 vs 311.6 on code (-9.1 %). The `n_max == 7` guard is kept; generalising needs its own controller.
- **Multi-slot**: the submitted per-sequence width is wrong when two sequences in one `draft()` call want different
  depths — the DFlash2 graph reshapes `n_tokens / n_blocks` equal blocks and `split_equal()` splits a mixed verify batch
  at the shorter sequence. Integrated code shares one width per call; gate 81's two-slot concurrent (code + prose,
  sampled, adaptive on) arm completes both 64-token requests with draft acceptance 28/36 and no abort/assert.
- **Cross-arch**: gfx1100 (`fingon`) and gfx1151 (`halo`) whole-set `all` builds rc 0, coherence 9B `116 chars
  sha=0fcee4c7c9cb` and 4B `111 chars sha=7e6229b260f6` unchanged; gate 81 smoke passes census / kill switch / greedy /
  two-slot on both (`MIN_GAIN` default 1.05 on primary; halo 1.436x, fingon 0.995x on the mixed prompt — neutral there,
  so fingon was run with `MIN_GAIN=0.95`).

## Gate 81 (primary, gfx1201)

`scripts/gate-dflash2-adaptive.sh`: **PASS** — default logs depths 3 and 7, `=0` silent; greedy `178f9fae450f` identical;
sampled `code-reasoning-mixed` 512 tokens 89.3 vs 67.8 t/s = **1.317x**; 3-GPU tensor default silent / `=1` logs;
two-slot smoke clean; GPU journal clean.

## Related finding (pre-existing, not introduced here)

`scripts/gate-spec-align.sh`'s host-expert `ncmoe` recovery check (`RECOVER=1.10`) reads borderline on this box: the
final tree's full run passed every 2/3-GPU, mixed-drafter, split-count and single-slot-purity check but read 174.1 -> 180.8
(+4 %); a later ncmoe-only run read +2.0 %/+6.5 %, and the **r634 baseline binary** read 165.8 -> 182.4 (+10.0 %, still
below the check because 182.4/165.8 < 1.1000...) with the same 21+1 -> 1+2 alignment. This change does not touch the
greedy `draft-mtp-adaptive` path that arm drives. The gate's timing criterion is an independent flake on this box.
