# R7 — verification gaps and harness — 2026-12-30

Release tree `1174918da9fd52e1664c9b64548d4e37985e3d44` (`v20-96585a55b-r707`).

## R7a — 2-device gfx1100 d64K QSA3 arm — CLOSED (accepted hardware limitation)

`fingon` exposes **one served gfx1100** (`llama-cli --list-devices` with
`HIP_VISIBLE_DEVICES`/`ROCR_VISIBLE_DEVICES` unset: only `ROCm0: AMD Radeon RX 7900 XTX (gfx1100)`; the
second DRM card is the gfx1036 iGPU, dropped by the r401 per-arch device-table filter and not built into the
library).  A 2x gfx1100 d64K arm cannot be run on the available hardware.

Accepted limitation, recorded: the original S1 loss claim was from a 2x RX 7900 XTX d64K measurement; the
shipped RDNA3_0 QSA3 default rests on the single-device gfx1100 evidence (`pp4096/16384/32768/65536`
**+6.6/+9.9/+8.9/+8.0 %**, `results/qwen4-gsq-fingon-qsa3-64k.md` in the archived parent campaign),
plus the RDNA3_5 GQA-12 arm (+14..16 % on `halo`) and the op/multiseq/KLD gates.  No re-measure is owed on
this hardware; leave as an accepted limitation (a 2x gfx1100 box would be needed).

## R7c — PLE host-gather on gfx1100 (`gate-ple-advise-once.sh`) — CLOSED (accepted hardware/placement bound)

`gate-ple-advise-once.sh` has a `halo` PASS (13/13); on `fingon` the host-resident PLE arm is unreachable at
the Flash-Next shape: the `per_layer_token_embd` table is 26.8 GiB resident **plus** the 40.9 GiB pinned
host-expert pool = ~67.7 GiB against ~57 GiB available on the 64 GiB RAM box (recorded in
`archive/work/rdna4-to-rdna3/results/r697-i9-flashnext-rdna3.md` (d)).  The lazy-manager path is what runs on
`fingon` (`-lm dio --lazy-mode on`); the host-gather arm is exercised on `halo` (gfx1151) where it fits.
Accepted hardware/placement limitation; no code or gate change.  (A larger-host gfx1100 machine could run
it later.)

## R7b — scripted baseline/census harness + fresh halo baselines — see
`harness/README.md` / `results/r7b-baselines-halo.md`
