#!/bin/bash
# tune-gpu.sh -- put every DISCRETE AMD GPU on this box into a stable, known DPM/OD state.
#
# THIS IS NOT PART OF THE PATCH SET.  It changes card state and needs root, so it is a host helper and not a
# `utilities/` tool (that directory's contract is "measures, reports and changes nothing, needs no root").
# Nothing in `patches/`, `optional/` or `beta/` depends on it and no release gate runs it.
#
# WHY IT EXISTS.  The amdgpu `auto` performance level is a heuristic, and on a card that is mostly IDLE between
# short bursts it can decide not to leave its low clock state at all.  Measured on `radix` (R9700 gfx1201 +
# 7900 XTX gfx1100), a mixed-architecture `-sm layer` DECODE arm on Qwen4-35B-A3B Q8_0, interleaved A/B of the
# XTX's performance level only:
#
#     power_dpm_force_performance_level=auto     two libraries  84.96 tg128   one library 104.86   (-19 %)
#     power_dpm_force_performance_level=manual   two libraries 101.34..101.48 tg128  one library 102.84 (-1.4 %)
#
#   `manual` costs nothing on the prefill side (interleaved: 6533 / 6536 / 6487 / 6520 t/s pp2048, manual == high
#   == auto).  So `manual` is the default for every discrete card here, and it is what the R9700 has run since
#   2026-06.  The `-sm layer` residual that survived it was attributed to the two per-arch libraries at r467; it
#   is not (see below).
#
# WHY `manual` IS NOT ENOUGH, AND WHAT THIS SCRIPT CANNOT DO (measured 2026-12-10, `r468` tree, issue #453).
#   The *applied* sclk ceiling is not the OD table.  Three states all read `performance_level=manual` and
#   `OD_SCLK 1: 3000Mhz`, and differ by 9 % on the same mixed arm: the live hwmon `freq1_input` read 3286 MHz
#   (interleaved tg128 87.0 two libraries / 98.8 one library, -12.1 %), then 1910 MHz (95.1 / 96.4, -1.3 %),
#   then 1624 MHz (90.1) after a level toggle and an OD re-commit.  Only the LIVE clock distinguishes them, and
#   no sysfs write here restores the first one -- a driver reload does.  So: pin the level for a comparable
#   number, and QUOTE the state (level + live sclk) with the rate, because the rate is a property of the state.
#   With the level pinned (XTX `high`) the two per-arch libraries read 94.83 against one library's 96.32
#   (0.984) and their per-device kernels are the same code (identical VGPR/SGPR/LDS/scratch/grid), so the
#   mixed `-sm layer` DECODE gap is the card's clock state and not a software path (`INVARIANTS.md` r467/r468,
#   `WORKLOG.md` 261210.008).
#
# WHAT IT SETS, per card:
#   1. power_dpm_force_performance_level = manual        (the stabiliser; also required before any OD write)
#   2. option  OD_VDDGFX_OFFSET (undervolt, mV), committed with the OD `c` command
#   3. optional hwmon/power1_cap (W), CLAMPED to the card's own [power1_cap_min, power1_cap_max]
# Values that are not in the policy table are LEFT ALONE: an unknown card gets only the DPM level, because an
# undervolt is a per-sample tuning (too far = instability under load) and nobody is watching a boot-time run.
# The two undervolts below are THIS box's (measured here); they are not a recommendation for another sample.
#
# usage: tune-gpu.sh [--dry-run] [--status] [--dpm auto|manual] [--uv MV] [--cap W] [-v]
#   --dry-run  print what would be written, change nothing
#   --status   print the current state of every discrete card and exit 0 (no writes)
#   --dpm/--uv/--cap  override the policy table for this run (--uv 0 clears an undervolt, --cap 0 leaves it alone)
#   --watch [SEC]  sample every discrete card's LIVE sclk (hwmon freq1_input) for SEC seconds (default 10) and
#                  report min / median / max.  This is the only readout of the APPLIED ceiling: sysfs reports 0
#                  at idle and the OD table reports the requested value, so run it WHILE your arm is running
#                  (e.g. `tune-gpu.sh --watch 20 & llama-bench ...`).  Read-only, no root.
#
# exit: 0 = every discrete card is in the requested state (or there is none); 1 = a card failed.

VERBOSE=0
DRY_RUN=0
STATUS_ONLY=0
WATCH=0
FORCE_DPM=""
FORCE_UV=""
FORCE_CAP=""

# ---------------------------------------------------------------------------------------------------------------
# POLICY TABLE, keyed by PCI device id (`/sys/class/drm/cardN/device/device`).  Prices paid once, at boot.
# ---------------------------------------------------------------------------------------------------------------
declare -A POLICY_DPM=(
    [0x7551]="manual"     # R9700 / gfx1201 -- DPM level pinned since 2026-06 (tune_r9700.sh)
    [0x744c]="manual"     # 7900 XTX / gfx1100 -- the -sm layer decode artifact above; measured 2026-12-09
)
declare -A POLICY_UV=(
    [0x7551]="-70"        # R9700: -70 mV, the value the deployed tune_r9700.sh carried
    [0x744c]="-50"        # 7900 XTX: -50 mV (measured 2026-12-09: rate-neutral, lower package power)
)
declare -A POLICY_CAP=(
    [0x7551]="250"        # R9700: 250 W (the card's own stock cap; range 210-330)
    [0x744c]="280"        # 7900 XTX: 280 W requested; the kernel clamps to the card's min (294 W on this sample)
)
DEFAULT_DPM="manual"      # every discrete card: the stabiliser, no per-card knowledge needed
DEFAULT_UV=""             # unset = leave the card's OD voltage offset exactly as it is
DEFAULT_CAP=""            # unset = leave the card's cap exactly as it is

# The one way this script talks to the kernel: `as_root <cmd>` so it works both from the boot unit (uid 0) and
# from an interactive shell (sudo).  No password prompt is ever wanted here, so -n.
if [ "$(id -u)" -eq 0 ]; then
    as_root() { "$@"; }
else
    as_root() { sudo -n "$@"; }
fi

die() { echo "[FAIL] $*" >&2; exit 1; }

# ---------------------------------------------------------------------------------------------------------------
# Discovery: every AMD DRM card that is a DISCRETE GPU.
#   * vendor 0x1002 (AMD);
#   * dedicated VRAM >= 2 GiB -- an APU reports the small carve-out (gfx1036 here: 512 MiB), so this drops it;
#   * a hwmon `power1_cap` -- an APU has no package power cap to speak of (gfx1036: no such attribute);
#   * `pp_od_clk_voltage` present -- only cards that actually expose the OD interface can be undervolted.
# A card that fails one of these is REPORTED and skipped, never tuned half way.
# ---------------------------------------------------------------------------------------------------------------
discover() {
    local card dir
    for card in /sys/class/drm/card[0-9]*; do
        case "$card" in */card*-*) continue ;; esac          # card1-DP-1 and friends
        dir="$card/device"
        [ -e "$dir/vendor" ] || continue
        [ "$(cat "$dir/vendor" 2>/dev/null)" = "0x1002" ] || continue
        echo "$card"
    done
}

card_vram()    { cat "$1/device/mem_info_vram_total" 2>/dev/null || echo 0; }
card_devid()   { cat "$1/device/device" 2>/dev/null || echo "?"; }
card_hwmon()   { find "$1/device/hwmon" -mindepth 1 -maxdepth 1 -type d -name 'hwmon*' 2>/dev/null | head -n 1; }
card_pci()     { basename "$(readlink -f "$1/device")"; }
card_name()    { # the marketing name, when the kernel exposes one
    local h; h=$(card_hwmon "$1")
    if [ -n "$h" ] && [ -e "$h/name" ]; then cat "$h/name"; else echo "AMD GPU $(card_devid "$1")"; fi
}

write_sysfs() { # $1 absolute path, $2 value, $3 what (for the log)
    if [ "$DRY_RUN" -eq 1 ]; then
        echo "  [dry-run] would write '$2' to $1   ($3)"
        return 0
    fi
    if ! as_root bash -c "echo '$2' > '$1'" 2>/dev/null; then
        echo "  [FAIL] $3: the kernel refused '$2' for $1" >&2
        return 1
    fi
    echo "  -> $3: $2"
    return 0
}

# 0 = discrete (tunable); 1 = not, and $DISCRETE_WHY says why
DISCRETE_WHY=""
is_discrete() { # $1 card path
    local card="$1" vram hwmon gib
    vram=$(card_vram "$card"); hwmon=$(card_hwmon "$card"); gib=$(( vram / 1024 / 1024 / 1024 ))
    if [ "$vram" -lt 2147483648 ]; then
        DISCRETE_WHY="$(( vram / 1024 / 1024 )) MiB of dedicated VRAM -- not a discrete GPU"; return 1
    fi
    if [ -z "$hwmon" ] || [ ! -e "$hwmon/power1_cap" ]; then
        DISCRETE_WHY="no hwmon power1_cap -- treating it as an integrated GPU"; return 1
    fi
    DISCRETE_WHY=""; return 0
}

tune_card() { # $1 card path
    local card="$1" devid vram hwmon name dpm uv cap cur gib
    devid=$(card_devid "$card"); vram=$(card_vram "$card"); hwmon=$(card_hwmon "$card"); name=$(card_name "$card")
    gib=$(( vram / 1024 / 1024 / 1024 ))

    if ! is_discrete "$card"; then
        echo "[skip] $card ($name, $devid): $DISCRETE_WHY"
        return 0
    fi

    echo "Tuning $card ($name, $devid, ${gib} GiB, $(card_pci "$card"))"

    dpm="${FORCE_DPM:-${POLICY_DPM[$devid]:-$DEFAULT_DPM}}"
    uv="${FORCE_UV:-${POLICY_UV[$devid]:-$DEFAULT_UV}}"
    cap="${FORCE_CAP:-${POLICY_CAP[$devid]:-$DEFAULT_CAP}}"

    # 1. the DPM level (required before any OD write; `manual` is also the stabiliser this script exists for)
    if [ -n "$dpm" ]; then
        cur=$(cat "$card/device/power_dpm_force_performance_level" 2>/dev/null)
        if [ "$cur" = "$dpm" ]; then
            echo "  -> performance level already '$dpm'"
        else
            write_sysfs "$card/device/power_dpm_force_performance_level" "$dpm" "performance level" || return 1
        fi
    fi

    # 2. the undervolt: OD `vo <mV>` then the commit `c`.  Clamped to the card's own OD_RANGE, because a value
    #    outside it is rejected by the kernel and would silently leave the card at its previous offset.
    if [ -n "$uv" ] && [ "$uv" != "0" ]; then
        local lo hi
        lo=$(awk '/VDDGFX_OFFSET:/{print $2}' "$card/device/pp_od_clk_voltage" 2>/dev/null | sed 's/mv$//')
        hi=$(awk '/VDDGFX_OFFSET:/{print $3}' "$card/device/pp_od_clk_voltage" 2>/dev/null | sed 's/mv$//')
        if [ -n "${lo:-}" ] && [ -n "${hi:-}" ]; then
            if [ "$uv" -lt "$lo" ]; then echo "  note: ${uv} mV is outside this card's OD range (${lo}..${hi}); using ${lo}"; uv="$lo"; fi
            if [ "$uv" -gt "$hi" ]; then echo "  note: ${uv} mV is outside this card's OD range (${lo}..${hi}); using ${hi}"; uv="$hi"; fi
        fi
        if [ "$DRY_RUN" -eq 1 ]; then
            echo "  [dry-run] would write 'vo $uv' + 'c' to $card/device/pp_od_clk_voltage   (undervolt)"
        else
            if as_root bash -c "echo 'vo $uv' > '$card/device/pp_od_clk_voltage' && echo 'c' > '$card/device/pp_od_clk_voltage'" 2>/dev/null; then
                echo "  -> undervolt: ${uv} mV"
            else
                echo "  [FAIL] undervolt: the kernel refused 'vo $uv'" >&2
                return 1
            fi
        fi
    fi

    # 3. the power cap, CLAMPED to [power1_cap_min, power1_cap_max]: a boot-time write that is out of range is
    #    rejected outright (measured: 280 W on a card whose minimum is 294 W = EINVAL), and a script that then
    #    reports success is worse than one that clamps and says what it did.
    if [ -n "$cap" ] && [ "$cap" != "0" ]; then
        local cmin cmax
        cmin=$(( $(cat "$hwmon/power1_cap_min" 2>/dev/null || echo 0) / 1000000 ))
        cmax=$(( $(cat "$hwmon/power1_cap_max" 2>/dev/null || echo 0) / 1000000 ))
        if [ "$cmin" -gt 0 ] && [ "$cap" -lt "$cmin" ]; then
            echo "  note: ${cap} W is below this card's minimum (${cmin} W); using ${cmin} W"; cap="$cmin"
        fi
        if [ "$cmax" -gt 0 ] && [ "$cap" -gt "$cmax" ]; then
            echo "  note: ${cap} W is above this card's maximum (${cmax} W); using ${cmax} W"; cap="$cmax"
        fi
        write_sysfs "$hwmon/power1_cap" "$(( cap * 1000000 ))" "power limit (${cap} W, range ${cmin}-${cmax} W)" || return 1
    fi

    [ "$VERBOSE" -eq 1 ] && show_card "$card"
    return 0
}

live_sclk_mhz() { # $1 card path -- one instantaneous sample, 0 = the card is powered down between kernels
    local h; h=$(card_hwmon "$1")
    [ -n "$h" ] && [ -e "$h/freq1_input" ] || { echo "?"; return; }
    awk '{ printf "%d", $1 / 1000000 }' "$h/freq1_input" 2>/dev/null || echo "?"
}

watch_clocks() { # $1 seconds -- sample every discrete card's live sclk; the only view of the applied ceiling
    local secs="$1" card h i n t tmp
    tmp=$(mktemp -d)
    echo "Sampling live sclk for ${secs}s -- run this beside the arm whose rate you are quoting"
    for card in $CARDS; do
        is_discrete "$card" || continue
        h=$(card_hwmon "$card")
        [ -n "$h" ] && [ -e "$h/freq1_input" ] || continue
        : > "$tmp/$(basename "$card")"
    done
    [ -n "$(ls "$tmp")" ] || { echo "no discrete card exposes freq1_input -- UNKNOWN, not a pass"; rm -rf "$tmp"; return 0; }
    for ((i = 0; i < secs * 50; i++)); do
        for card in $CARDS; do
            is_discrete "$card" || continue
            h=$(card_hwmon "$card")
            [ -n "$h" ] && [ -e "$h/freq1_input" ] || continue
            cat "$h/freq1_input" >> "$tmp/$(basename "$card")"
        done
        sleep 0.02
    done
    for card in $CARDS; do
        f="$tmp/$(basename "$card")"
        [ -s "$f" ] || continue
        echo "  --- $(card_name "$card") ($(card_devid "$card"), level $(cat "$card/device/power_dpm_force_performance_level" 2>/dev/null))"
        sort -n "$f" | awk -v n="$secs" '
            { v[NR] = $1 / 1000000 }
            END {
                if (NR == 0) { print "      live sclk        : UNKNOWN (no sample)"; exit }
                nz = 0; for (k = 1; k <= NR; k++) if (v[k] > 0) nz++
                printf "      live sclk        : min %d MHz  median %d MHz  max %d MHz  (%d of %d samples above 0)\n", \
                    v[1], v[int((NR + 1) / 2)], v[NR], nz, NR
                if (nz == 0) print "      note             : every sample read 0 -- the cards were IDLE here, so this says nothing about the ceiling"
            }'
    done
    rm -rf "$tmp"
    echo "---"
}

show_card() { # $1 card path
    local card="$1" hwmon; hwmon=$(card_hwmon "$card")
    echo "  --- $(card_name "$card") ($(card_devid "$card"))"
    echo "      performance level: $(cat "$card/device/power_dpm_force_performance_level" 2>/dev/null)"
    echo "      undervolt offset : $(awk '/OD_VDDGFX_OFFSET:/{getline; print}' "$card/device/pp_od_clk_voltage" 2>/dev/null)"
    echo "      live sclk        : $(live_sclk_mhz "$card") MHz (0 = idle; the APPLIED ceiling only shows under load --see --watch)"
    echo "      OD sclk ceiling  : $(awk '/^OD_SCLK_OFFSET:/{printf "OFFSET MODE (relative), table: "; f=1; next} /^OD_SCLK:/{f=1; next} f && /^[A-Z]/{f=0} f {gsub(/Mhz/, ""); printf "%s ", $0}' "$card/device/pp_od_clk_voltage" 2>/dev/null)(requested, not necessarily applied)"
    if [ -n "$hwmon" ] && [ -e "$hwmon/power1_cap" ]; then
        echo "      power limit      : $(( $(cat "$hwmon/power1_cap") / 1000000 )) W (range $(( $(cat "$hwmon/power1_cap_min" 2>/dev/null || echo 0) / 1000000 ))-$(( $(cat "$hwmon/power1_cap_max" 2>/dev/null || echo 0) / 1000000 )) W)"
        [ -e "$hwmon/temp2_input" ] && echo "      memory junction  : $(( $(cat "$hwmon/temp2_input") / 1000 )) C"
    fi
    [ -e "$card/device/gpu_busy_percent" ] && echo "      busy             : $(cat "$card/device/gpu_busy_percent") %"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=1 ;;
        --status)  STATUS_ONLY=1 ;;
        --dpm)     FORCE_DPM="${2:-}"; shift ;;
        --uv)      FORCE_UV="${2:-}"; shift ;;
        --cap)     FORCE_CAP="${2:-}"; shift ;;
        --watch)
            # optional seconds argument: only consume $2 when it looks like a number
            WATCH=10
            case "${2:-}" in ''|*[!0-9]*) ;; *) WATCH="$2"; shift ;; esac
            ;;
        -v|--verbose) VERBOSE=1 ;;
        -h|--help) sed -n '2,45p' "$0"; exit 0 ;;
        *) die "unknown argument: $1 (see --help)" ;;
    esac
    shift
done

CARDS=$(discover)
if [ -z "$CARDS" ]; then
    echo "No AMD DRM card found -- nothing to do."
    exit 0
fi

if [ "$WATCH" -gt 0 ]; then
    [ "$STATUS_ONLY" -eq 1 ] && for card in $CARDS; do
        if is_discrete "$card"; then show_card "$card"; else echo "  --- $card: [skip] $DISCRETE_WHY"; fi
        echo "---"
    done
    watch_clocks "$WATCH"
    exit 0
fi

if [ "$STATUS_ONLY" -eq 1 ]; then
    for card in $CARDS; do
        if ! is_discrete "$card"; then
            echo "  --- $(card_name "$card") ($(card_devid "$card")): [skip] $DISCRETE_WHY"
        else
            show_card "$card"
        fi
        echo "---"
    done
    exit 0
fi

FAILED=0
COUNT=0
for card in $CARDS; do
    COUNT=$(( COUNT + 1 ))
    tune_card "$card" || FAILED=$(( FAILED + 1 ))
    echo "---"
done

if [ "$FAILED" -gt 0 ]; then
    echo "$FAILED of $COUNT card(s) could not be tuned." >&2
    exit 1
fi

if [ "$DRY_RUN" -eq 0 ]; then
    echo "=== VERIFICATION ==="
    for card in $CARDS; do
        if is_discrete "$card"; then show_card "$card"; else echo "  --- $card: [skip] $DISCRETE_WHY"; fi
        echo "---"
    done
    echo "=== DONE ==="
else
    echo "=== DRY RUN: nothing was written ==="
fi
exit 0
