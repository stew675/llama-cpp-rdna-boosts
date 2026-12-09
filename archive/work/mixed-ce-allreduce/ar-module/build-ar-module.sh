#!/usr/bin/env bash
# archive/work/mixed-ce-allreduce/ar-module/build-ar-module.sh -- build `libggml-ar.so`, the cross-architecture
# collective module (README sec 14 S1), and report its link result, its size and its per-arch device code.
#
# WHAT IT BUILDS: the collective's own source, ggml/src/ggml-cuda/allreduce-hip.cu (the `ggml_cuda_ar_*`
# pipeline: the reduce kernel, the combined load-convert-add kernel, the chunked copy and the copy-engine
# path), compiled into ONE shared library for every architecture in the image's ROCM_DOCKER_ARCH list, plus a
# support unit (this directory's support.cu) that supplies the five host helpers the source expects from the
# backend library.  It is NOT a backend: no ggml backend registry entry, no `ggml_backend_init`, no
# `ggml_backend_score`.
#
# WHY THE FILE NAME IS `libggml-ar.so` AND NOT `libggml-hip-ar.so`: the loader enumerates `libggml-<name>-*`
# per backend, and `ggml_backend_variant_serves()` returns TRUE for any candidate whose name carries no gfx
# token -- so a module called `libggml-hip-ar.so` is dlopen'd as a HIP variant candidate on every start,
# registers its fat binary, fails on the missing `ggml_backend_init`, and is unloaded again.  That is exactly
# the open-and-close defect r401's loader rule exists to prevent (measured: `LD_DEBUG=files` shows the dlopen;
# `libggml-ar.so` matches no backend prefix and is referenced 0 times).  See README sec 14.1 finding (a).
#
# FLAGS: the image's HIP flags (`-mcmodel=large -ftls-model=initial-exec`, sec 12 item 1) and the same
# GGML_USE_HIP / GGML_HIP_GRAPHS / GGML_SCHED_MAX_COPIES defines the backend library is built with, so a
# module kernel is compiled the way the per-arch library's was.
#
# USAGE:  LLAMA=/home/stew675/llama-r462 archive/work/mixed-ce-allreduce/ar-module/build-ar-module.sh [OUTDIR]
#         defaults: LLAMA=$HOME/llama-r462, OUTDIR=<this dir>/out
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
LLAMA="${LLAMA:-$HOME/llama-r462}"
OUT="${1:-$HERE/out}"
ROCM="${ROCM:-/opt/rocm-10.2.0-gfx120X}"
CLANG="$ROCM/lib/llvm/bin/clang"
BUNDLER="$ROCM/lib/llvm/bin/clang-offload-bundler"

# The image's arch list, verbatim from .devops/rdna-rocm.Dockerfile (`ARG ROCM_DOCKER_ARCH`).
ARCHS="${ARCHS:-gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201}"

SRC="$LLAMA/ggml/src/ggml-cuda/allreduce-hip.cu"
[ -f "$SRC" ] || { echo "FAIL: no $SRC (set LLAMA to a checkout of the r462 delivery tree)" >&2; exit 1; }
[ -x "$CLANG" ] || { echo "FAIL: no clang at $CLANG (set ROCM)" >&2; exit 1; }

mkdir -p "$OUT"
OFF=(); for a in $ARCHS; do OFF+=("--offload-arch=$a"); done
DEFS=(-DGGML_BACKEND_BUILD -DGGML_BACKEND_DL -DGGML_BACKEND_SHARED
      -DGGML_HIP_GRAPHS -DGGML_SCHED_MAX_COPIES=4 -DGGML_USE_HIP
      -DUSE_PROF_API=1 -D_GNU_SOURCE -D_XOPEN_SOURCE=600
      -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1
      -DGGML_CUDA_DEVICE_ARCHES=\"$(echo $ARCHS | tr ' ' ',')\")
INC=(-I"$LLAMA/ggml/src/ggml-cuda" -I"$LLAMA/ggml/src/ggml-hip/.." -I"$LLAMA/ggml/src/../include"
     -isystem"$ROCM/include")
COMMON=(-Wno-pass-failed -O3 -DNDEBUG -std=gnu++17 -fPIC -mcmodel=large -ftls-model=initial-exec)

echo "== 1. the collective's source, $(echo $ARCHS | wc -w) arches =="
"$CLANG" "${DEFS[@]}" "${INC[@]}" "${COMMON[@]}" "${OFF[@]}" -x hip -c "$SRC" -o "$OUT/ar-module.o"

echo "== 2. the module's support unit =="
"$CLANG" "${DEFS[@]}" "${INC[@]}" "${COMMON[@]}" "${OFF[@]}" -x hip -c "$HERE/support.cu" -o "$OUT/ar-support.o"

# `--no-undefined` is the point of this step: without it the link SUCCEEDS with the five backend helpers
# unresolved, and the module then binds them to whichever per-arch library happens to be loaded -- the
# coupling the module exists to remove, and a symbol class `scripts/check-shlib-symbols.sh` fails.
echo "== 3. link, refusing any undefined symbol =="
"$CLANG" -shared -o "$OUT/libggml-ar.so" "$OUT/ar-module.o" "$OUT/ar-support.o" \
    -L"$LLAMA/build-dl/bin" -lggml-base -Wl,-rpath,'$ORIGIN' \
    -L"$ROCM/lib" -L"$ROCM/lib64" -lamdhip64 \
    -lstdc++ -lm -Wl,--no-undefined -Wl,--no-allow-shlib-undefined

echo
echo "== result =="
printf '  libggml-ar.so            %8d bytes  (%s)\n' "$(stat -c%s "$OUT/libggml-ar.so")" \
       "$(du -h "$OUT/libggml-ar.so" | cut -f1)"
readelf -d "$OUT/libggml-ar.so" | awk '/NEEDED/{printf "  needs %s\n", $NF}'

# Per-arch device code: the bundle inside .hip_fatbin, one code object per arch.
"$ROCM/lib/llvm/bin/llvm-objcopy" --dump-section .hip_fatbin="$OUT/fat.bin" "$OUT/libggml-ar.so"
echo "  device code per arch:"
tot=0
for a in $ARCHS; do
    "$BUNDLER" -type=o -unbundle -targets="hip-amdgcn-amd-amdhsa--$a" -input="$OUT/fat.bin" \
        -output="$OUT/co-$a" >/dev/null 2>&1
    sz=$(stat -c%s "$OUT/co-$a")
    printf '    %-9s %7d bytes  %6.1f KiB\n' "$a" "$sz" "$(echo "scale=1; $sz/1024" | bc)"
    tot=$((tot + sz))
done
printf '    %-9s %7d bytes  %6.1f KiB\n' TOTAL "$tot" "$(echo "scale=1; $tot/1024" | bc)"

# The image ships the per-arch backend libraries at ~350 MB of device code each (INVARIANTS.md r401); print
# the ratio so the size answer is not a number without a scale.
echo
echo "  for scale: one per-arch backend library in this build:"
for lib in "$LLAMA"/build-dl/bin/libggml-hip-gfx*.so; do
    [ -f "$lib" ] && printf '    %-40s %8d bytes\n' "$(basename "$lib")" "$(stat -c%s "$lib")"
done
echo
echo "  next: probe/arbytes.cpp compares this module's bytes against a per-arch library's (README sec 14.1)"
