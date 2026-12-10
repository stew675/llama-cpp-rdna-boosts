#!/bin/sh
# check-module-arches [--arch-list-from FILE] <libggml-multi-ar.so|-> [arch list ('gfx1030;gfx1201' or 'gfx1030 gfx1201')]
#
# --arch-list-from FILE  grade the list in FILE (raw `llvm-objdump --offloading` output, or just gfx tokens) instead of
#                        running objdump on the file.  That is what `scripts/build-containers.sh --verify-only` uses: the
#                        published image is graded by ITS OWN `llvm-objdump`, run inside the container, because a host
#                        with no ROCm install (the worker) has no objdump -- and a guard that reports "carries nothing"
#                        on a MISSING TOOL is a false negative, which is what r468's first verify run hit.
#
# Exit 1 unless the collective module carries a device code object for EVERY architecture in the list.
#
# Why this is its own file and not an inline Dockerfile RUN: the r463 and r467 images both shipped a module built for
# ONE architecture (`gfx1030`, the head of the default list) while serving eleven, and in both cases the copy that
# broke it ran AFTER the check that was supposed to catch it.  A guard proves nothing unless it runs on the FINAL
# file, in every stage that can overwrite it -- so one implementation is called from three places (the build stage,
# the `base` stage after `COPY --from=build /app/lib/`, and the `full` stage after `COPY --from=build /app/full`),
# and `scripts/build-containers.sh --verify-only` can call the same code against the PUBLISHED image, which is the
# only place the defect is observable (a registry tag query cannot see inside a `.so`).
#
# A module with no code object for a rank's architecture does not fail politely: its first collective on that rank is
# `invalid kernel file` followed by `ggml_abort()`.  The delivery declines such a module at init since r467 (a slower
# split, not a dead process), but an image must never ship one.
set -eu

# The delivery's default arch list, used when no list is given (the image's own list travels in
# `io.github.stew675.rdna-boosts.arches`, so a caller that has the image should pass that instead).
DEFAULT_ARCH_LIST='gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1152;gfx1153;gfx1200;gfx1201'

LIST_FROM=""
if [ "${1:-}" = "--arch-list-from" ]; then
    [ $# -ge 2 ] || { echo "usage: check-module-arches [--arch-list-from FILE] <module.so|-> [arch list]" >&2; exit 2; }
    LIST_FROM="$2"; shift 2
fi

mod="${1:?usage: check-module-arches [--arch-list-from FILE] <module.so|-> [arch list]}"
list="${2:-$DEFAULT_ARCH_LIST}"
[ -n "$list" ] || { echo "FATAL: no architecture list to check $mod against" >&2; exit 1; }

if [ -n "$LIST_FROM" ]; then
    [ -f "$LIST_FROM" ] || { echo "FATAL: no arch-list file $LIST_FROM" >&2; exit 1; }
    have="$(grep -oE -- 'gfx[0-9a-z]+' "$LIST_FROM" | sort -u | tr '\n' ' ')"
else
    [ -f "$mod" ] || {
        echo "FATAL: no $mod -- every mixed-architecture split would take the slower per-rank fallback" >&2
        exit 1
    }
    OBJDUMP="$(command -v llvm-objdump || true)"
    [ -n "$OBJDUMP" ] || OBJDUMP="$(command -v llvm-objdump-18 || true)"
    [ -n "$OBJDUMP" ] || OBJDUMP="$(command -v llvm-objdump-19 || true)"
    [ -n "$OBJDUMP" ] || OBJDUMP=/opt/rocm/llvm/bin/llvm-objdump
    if [ ! -x "$OBJDUMP" ]; then
        # UNKNOWN, never a FAIL: a missing tool says nothing about the module (r468's first --verify-only run on the
        # worker, which has no ROCm outside the images, read "it carries: nothing" and failed a correct image).
        echo "UNKNOWN: no llvm-objdump on this host to read $mod's device code (grade it inside the image instead)" >&2
        exit 2
    fi
    have="$("$OBJDUMP" --offloading "$mod" | grep -oE -- 'gfx[0-9a-z]+' | sort -u | tr '\n' ' ')"
fi

missing=""
for a in $(echo "$list" | tr ';' ' '); do
    case " $have " in *" $a "*) ;; *) missing="$missing $a" ;; esac
done

if [ -n "$missing" ]; then
    echo "FATAL: $mod does not carry$missing (it carries: ${have:-nothing}) -- the image serves '$list', and a rank" \
         "whose architecture is missing cannot run the collective module.  It must be built for the UNION (the module" \
         "RUN takes \$ROCM_DOCKER_ARCH), and no later copy may overwrite it." >&2
    exit 1
fi

echo "  $(basename "$mod") covers every image architecture: $have"
