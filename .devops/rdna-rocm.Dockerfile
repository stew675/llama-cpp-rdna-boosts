# syntax=docker/dockerfile:1
#
# rdna-boosts ROCm container image.
#
# Derived from upstream llama.cpp's .devops/rocm.Dockerfile
# (https://github.com/ggml-org/llama.cpp). The build context is a llama.cpp
# source tree with the rdna-boosts patch set applied (see the delivery repo's
# scripts/apply-all.sh); this file only carries the delivery-specific deltas:
#
#   * ROCM_IMAGE_SUFFIX selects the ROCm dev image flavour: the same file
#     builds against -complete (<= 7.2.x) and -full (>= 7.14) base images;
#   * -DGGML_HIP_RCCL=1, required by block 12's hybrid all-reduce on
#     non-RDNA4 GPUs (the complete/full ROCm images ship librccl);
#   * an AMDGPU_TARGETS default covering the GPU families a consumer is likely to run, so a first
#     kernel launch cannot fail with `ROCm error: invalid kernel file` (issue #404: a Phoenix APU,
#     gfx1102, had no code object and the multimodal projector aborted; issue #158: RDNA2).  Runtime
#     dispatch means one binary serves every targeted family.  **The default set (11 arches, one backend
#     library each -- see the build stage):**
#         RDNA2    gfx1030
#         RDNA3    gfx1100 gfx1101 gfx1102 gfx1103
#         RDNA3.5  gfx1150 gfx1151 gfx1152 gfx1153
#         RDNA4    gfx1200 gfx1201
#     `gfx1101` is Navi 32 and very much a shipping SKU (Radeon RX 7800 XT, RX 7700 XT, Radeon PRO W7700, PRO
#     V710): it was excluded for a few hours on 2026-12-02 on the wrong belief that it was not, and restored the
#     same day.  The four CDNA parts (`gfx908`/`gfx90a`/`gfx942`/`gfx950`) are deliberately OUT (the
#     maintainer's decision, 2026-12-02: no AMD datacenter GPU in the fleet) -- one `--arch` addition and one
#     ~6 min compile each.
#     **Validated here:** gfx1201 (primary), gfx1151 and gfx1100.  gfx1030 is best-effort (issues
#     #158/#214, see CONTAINERS.md "RDNA2"); the rest are compiled so the family works instead of
#     aborting, and a report on them is informational, never a delivery gate.  `gfx1152`/`gfx1153` are new
#     AMD RDNA3.5 parts: ROCm 10.2's clang accepts them (`llvm-mc --mcpu` ok) and `GGML_CUDA_CC_IS_RDNA3_5`
#     covers `0x1152`/`0x1153`, so they take the RDNA3.5 kernel paths.
#     **Cost:** one compile of the `ggml-hip` target per arch (5m56s cold, ~390 MB in the image), so a cold
#     build is several times the upstream one; trim
#     the list for a local smoke (--arch).  The release images are built by the worker
#     (CONTAINERS.md -> "Offload the image build to a worker") from a locally PROVEN recipe -- a tag is
#     only cut after this file has linked and run on the maintainer's box.
#   * OCI labels pointing at the delivery repo so GHCR links the package to
#     the repository.

ARG UBUNTU_VERSION=24.04

# Must generally match the container host's environment.
ARG ROCM_VERSION=7.2.4
ARG AMDGPU_VERSION=7.2.4

# Base image flavour: "complete" for ROCm <= 7.2.x, "full" for >= 7.14.
ARG ROCM_IMAGE_SUFFIX=complete

ARG BASE_ROCM_DEV_CONTAINER=docker.io/rocm/dev-ubuntu-${UBUNTU_VERSION}:${ROCM_VERSION}-${ROCM_IMAGE_SUFFIX}

ARG BUILD_DATE=N/A
ARG APP_VERSION=N/A
ARG APP_REVISION=N/A
# PROVENANCE (issue #272 follow-up): APP_VERSION is the fork point and is ALSO the web UI's build number,
# so it cannot name the release.  These carry the release identity instead: `RELEASE_TAG` is
# `release.json .release` (e.g. v16-6050b467c-r222) and `RELEASE_TIP` its canonical tip commit, which is
# what a reporter needs to say WHICH release an image carries.  A reporter on issue #272 could not tell
# whether the image he tested was r218 or r219, because version/revision both named only the fork point.
ARG RELEASE_TAG=N/A
ARG RELEASE_TIP=N/A
ARG RELEASE_BLOCKS=N/A
ARG IMAGE_URL=https://github.com/stew675/llama-cpp-rdna-boosts
ARG IMAGE_SOURCE=https://github.com/stew675/llama-cpp-rdna-boosts

ARG NODE_VERSION=24

FROM docker.io/node:$NODE_VERSION AS web

ARG APP_VERSION

# UI layout: pre-r328 trees had `tools/ui/` (one directory); from r328 (llama.cpp
# `919794500`) the embedded UI is `ui/apps/chat` (the app) plus the workspace packages under
# `ui/lib/` that it compiles from source, copying upstream's own `.devops/cuda.Dockerfile` web
# stage line for line.  **Keep those two lists in step**: r400's tree added `ui/lib/harness` and
# `ui/lib/huggingface` (`@ggml-org/llama-harness`, `@ggml-org/llama-huggingface`) and the r400
# image build failed on exactly that (`UNLOADABLE_DEPENDENCY: Could not load
# ../../lib/harness/src/index.ts`) until the COPY lines below were added; r546's tree added
# `ui/lib/mcp` (`@ggml-org/llama-mcp`) and failed the same way (`Could not load
# ../../lib/mcp/src/index.ts`, issue #552) until its COPY line was added -- the failure is in the
# *web* stage only, 20 s in, and it has nothing to do with the delivery.  The output stays
# `ui/apps/chat/dist`, which is `scripts/ui-assets.cmake`'s Priority-1 pre-built path; a
# container built from a pre-r328 tree is not supported by this file (`TODO` #352).
WORKDIR /app/ui/apps/chat

COPY ui/apps/chat/package.json ui/apps/chat/package-lock.json ./
RUN npm ci

COPY ui/apps/chat/ ./
# the app compiles Llama UI, Llama Voice, the harness, Llama Hugging Face and the MCP client from their sources next to it
COPY ui/lib/ui/package.json /app/ui/lib/ui/package.json
COPY ui/lib/ui/src/lib/ /app/ui/lib/ui/src/lib/
COPY ui/lib/voice/src/ /app/ui/lib/voice/src/
COPY ui/lib/harness/src/ /app/ui/lib/harness/src/
COPY ui/lib/huggingface/src/ /app/ui/lib/huggingface/src/
COPY ui/lib/mcp/src/ /app/ui/lib/mcp/src/
RUN LLAMA_BUILD_NUMBER="$APP_VERSION" npm run build

### Build image
FROM ${BASE_ROCM_DEV_CONTAINER} AS build

# Unless otherwise specified, we make a multi-arch build: every family the delivery ships code objects
# for (see the set in the header comment; issue #404, #158).  Trim this list to your own GPU for a much
# faster build.
#
# Two facts set the default set; this line moved three times in one release, which is exactly why the
# reasons are written down here:
#
#  1. wave64 (CDNA/Instinct: gfx908/90a/942/950) is OUT -- not for correctness, but because a **fat object does
#     not link**: building all fifteen arches puts every arch's device image in the same TU object (~8 GB of
#     sections) and `ld.lld` then fails a host-side `R_X86_64_PC32` relocation to a string literal
#     (`relocation ... out of range: -8026668640 ... references '.L.str'` on
#     `fattn-mma-f16-instance-bf16-bf16-ncols1_1-ncols2_8.cu.o`).  One arch links, six linked (r383), fifteen did
#     not before the host code model was widened; `TODO` #418 carries the finding and the options.
#  2. the compile-side blocker that came first (`mmvf.cu`'s wave-width static assert) is FIXED in block 0007, so
#     adding a wave64 arch back is now a linker question only.
# The set is r383's PROVEN six plus `gfx1102` AND `gfx1103` -- the two arches issue #404 reports as missing from the
# published images.  The remaining three wave32 RDNA arches (`gfx1101`, `gfx1152`, `gfx1153`) and the four CDNA ones
# are a later widening: `-mcmodel=large` removes the PC32 overflow that used to stop them, so widening is now a
# size/registry decision, and it must be re-measured as a link before it is shipped (`TODO` #418).
ARG ROCM_DOCKER_ARCH='gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1152;gfx1153;gfx1200;gfx1201'

# Set ROCm architectures (also consumed by the ROCm device library toolchain).
ENV AMDGPU_TARGETS=${ROCM_DOCKER_ARCH}

# ccache is the sanctioned build-speed answer (WORKLOG 260918.007): 4.12.3
# caches the ROCm clang HIP *device* objects, so a rebuild of unchanged sources
# replays the compiler's own objects (bit-identical).  A static upstream binary
# is installed so the container runs the same version the maintainer's host
# validates, rather than Ubuntu's older ccache.  The cache lives in a build
# cache-mount (see the cmake RUN below), never in an image layer, so it neither
# enlarges nor changes the published images; `podman system prune` clears it and
# CCACHE_MAXSIZE bounds it.
#
# `ccache -z` before the build: the store outlives a release, so a bare trailing
# `ccache -s` reports the *lifetime* hit rate (a ~50 % average across many
# releases) and reads like a per-build miss.  Zeroing makes the logged rate the
# rate of THIS build, which is the number worth reading (a no-change rebuild is
# ~99.9 % hits; a release that touches a common HIP header legitimately misses
# every HIP TU).
#
# CCACHE_MAXSIZE is 80G, not 20G: one release's eleven-arch object set is ~18.6 GiB (~20.0 GB) of compressed
# cache, so 20G left the store pinned at 99.9 % full and evicting on every miss; it could hold only the
# release that had just filled it.  80G keeps several tree sets resident, so a superseded tag's entries are
# still there when the next tag differs only in a few files.
#
# DEPEND MODE (issue #659): clang's `-E` for HIP prints only the host pass, so
# ccache's preprocessed fallback can replay an old object after a device-only
# edit with no diagnostic.  CCACHE_DEPEND=1 hashes the compiler's -MD depfile
# instead; CMake emits it for HIP since block 0001 (Linux Clang-HIP otherwise
# omits compiler depfiles).  The namespace isolates this store from any
# pre-change direct-mode entries so the first build after the switch is clean.
ARG CCACHE_VERSION=4.12.3
ENV CCACHE_DIR=/root/.ccache CCACHE_MAXSIZE=80G \
    CCACHE_DEPEND=1 CCACHE_NAMESPACE=rdna-boosts-hip-depend

RUN apt-get update \
    && apt-get install -y \
    build-essential \
    cmake \
    git \
    libssl-dev \
    curl \
    libgomp1 \
    xz-utils \
    && curl -fsSL -o /tmp/ccache.tar.xz \
        "https://github.com/ccache/ccache/releases/download/v${CCACHE_VERSION}/ccache-${CCACHE_VERSION}-linux-x86_64.tar.xz" \
    && tar -xJf /tmp/ccache.tar.xz -C /tmp \
    && install -m 0755 "/tmp/ccache-${CCACHE_VERSION}-linux-x86_64/ccache" /usr/local/bin/ccache \
    && rm -rf /tmp/ccache.tar.xz "/tmp/ccache-${CCACHE_VERSION}-linux-x86_64" \
    && ccache --version | head -1

WORKDIR /app

COPY . .

COPY --from=web /app/ui/apps/chat/dist ui/apps/chat/dist

# Build.  GGML_HIP_RCCL turns block 12's hybrid all-reduce on for non-RDNA4
# pairs and needs librccl from the base image (find_package(rccl REQUIRED)).
# GGML_HIP_NO_VMM=OFF is the delivery's development configuration and the one
# BUILDING.md gives consumers: the host-expert arena and VMM-region paths need
# VMM, and upstream's default (ON) compiles them out (issue #610).
# The CMAKE_*_COMPILER_LAUNCHER flags mirror ~/bin/build-llama-rocm-714; the
# /root/.ccache cache-mount keeps ccache's store across builds, so a failed or
# partial build (or a later release whose sources mostly match) does not pay the
# full recompile again.
#
# `-mcmodel=large` on the HIP compile is NOT a tuning knob, it is what makes a fat multi-arch image LINK:  with the
# device images of every requested arch inside the objects, a host-side 32-bit PC-relative reference no longer reaches
# its string literal and `ld.lld` fails with `relocation R_X86_64_PC32 out of range ... references '.L.str'`.  Measured
# 2026-12-01 on `fattn-mma-f16-instance-bf16-bf16-ncols1_1-ncols2_8.cu`: without the flag that TU's object carries
# **2389** `R_X86_64_PC32` relocations; with it, **0** (they become 64-bit absolute).  `-ftls-model=initial-exec` is the
# same story for the TLS references `-mcmodel=large` cannot widen: `fattn.cu`'s `thread_local ggml_cuda_fa_had` produced
# **16** `R_X86_64_TLSGD` relocations that failed the same way (`... TLSGD out of range: 4506804963`), and with the flag
# they read **0** (measured on the same TU, 2026-12-01).  Both flags affect HOST code only (the launch stubs), so no
# kernel, no arch's device code and no arithmetic changes.
#
# The generator is CONDITIONAL on the base image (`TODO` #418): `-G Ninja` when `ninja` is on PATH, the default
# Unix Makefiles otherwise, and the choice is echoed so a build log says which one ran.  **Measured 2026-12-01 in
# the ROCm dev images this file builds on** (`podman run --rm docker.io/rocm/dev-ubuntu-24.04:{7.14.1,10.1.0}-full
# sh -c 'command -v ninja cmake make'`): none of the three is present, and the apt layer above installs
# `build-essential` + `cmake`, whose Ubuntu package does NOT pull ninja either -- so today this resolves to make,
# and `ninja-build` is deliberately NOT added to that layer (a new dependency for a few percent of a build that
# 422 HIP TUs dominate: the lever is the tiling-axis prune in `TODO` #418, not the generator).
# ---- ONE BACKEND LIBRARY PER ARCH (r401) ---------------------------------------------------------
# A single HIP backend library cannot carry a wide arch set: a fat multi-arch object does not link past ~2 GiB
# (x86-64 has no 64-bit TLS relocation, so `.got` must be reachable from every TLS-referencing instruction;
# measured 757 MB per 2 arches, ~351 MB of device bundle per arch, `R_X86_64_GOTTPOFF out of range` at 8 --
# `INVARIANTS.md` r401).  So the image ships `libggml-hip-<arch>.so` per arch, each compiled for that arch
# only, each exposing only its own devices (`ggml_cuda_device_served()`), and
# `ggml_backend_load_all_variants()` loads every variant that can serve a device in this process -- one
# backend registry per architecture, so a server can mix architectures.  Nothing else in the build differs:
# the executables are shared libraries' thin surfaces (`libllama`, `libllama-server-impl`, ...) and do not
# link the backend at all (`GGML_BACKEND_DL=ON` dlopens it), so only the `ggml-hip` target is rebuilt per arch.
# ---- FLASH-ATTENTION K/V PAIRS: FIVE IN THE IMAGE, SEVEN FROM SOURCE (r433) --------
# The image pins its own pair set, and it is a DIFFERENT set from the source default on purpose.  A source
# build compiles the seven diagonal pairs (`ggml/CMakeLists.txt`'s default: f16, bf16, q8_0, q5_1, q4_0,
# iq4_nl, f8_e4m3 -- r433 dropped q4_1 and q5_0 on a measurement, and both stay one flag away), because an
# end user's KV cache type is their choice and a missing pair costs them
# the f16-staging fallback on EVERY attention op -- measured at 2 x R9700, `-sm tensor`, 27B Q4_K_M, q4_0
# cache: -22.4 % decode at d98304 (32.16 against 41.47 t/s) and flat (38.72) on f16, i.e. a depth-growing
# decode loss that a source default must not hand to a q4_0 user.  The IMAGE cannot afford the source set:
# each arch library carries every instance, and the 2 GiB link floor leaves 4-5 arches where nine pairs cost
# 422 HIP TUs against 267 at the five (`INVARIANTS.md` r401/r404); the seven-pair source default sits between
# them (`libggml-hip.so` 505.6 MB against 641.0 at nine and 401.9 at five).  So the image keeps the five
# pairs that cover the caches its own docs recommend (f16, bf16, q8_0, q5_1, f8_e4m3) and documents the
# fallback for the others (`CONTAINERS.md`).  A build argument would let one image differ from the next
# silently, so the value is here.
#
# `-DGGML_RPC=ON` is explicit because ggml's default is OFF.  It ships `libggml-rpc.so` and the
# `ggml-rpc-server` binary, which is how a user puts a card of another vendor beside an RDNA one: one
# process per driver, llama.cpp's RPC transport between them.  Without it the image has neither, and
# `--rpc` answers "RPC not supported in this build", so the images could not be either side of a pair.
# Both artefacts come from the tagged tree, which is what makes a pair work: the protocol version, the
# `ggml_op` table and the `rpc_tensor` layout are one shared definition per TREE and never per backend
# (`INVARIANTS.md` r469), so any two binaries from one image agree whichever backend each serves.  The
# library is arch-independent and the per-arch loop below builds only the `ggml-hip` target, so this
# costs one library and one binary, not one per architecture.
RUN --mount=type=cache,target=/root/.ccache,sharing=locked \
    set -eu; \
    FA_QUANTS_IMAGE='q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;f8_e4m3-f8_e4m3'; \
    if command -v ninja >/dev/null 2>&1; then GEN="-G Ninja"; else GEN=""; fi; \
    echo "cmake generator: ${GEN:-Unix Makefiles (ninja not present in the base image)}"; \
    ARCHES="$(echo "$ROCM_DOCKER_ARCH" | tr ';' ' ')"; \
    FIRST="$(echo $ARCHES | cut -d' ' -f1)"; \
    echo "HIP backend libraries (one per arch): $ARCHES"; \
    cmake_one() { \
        HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
        cmake -S . -B "$1" \
            $GEN \
            -DGGML_HIP=ON \
            -DGGML_HIP_RCCL=ON \
            -DGGML_HIP_NO_VMM=OFF \
            -DGGML_RPC=ON \
            -DGGML_CUDA_FA_QUANTS="$FA_QUANTS_IMAGE" \
            -DAMDGPU_TARGETS="$2" \
            -DGGML_NATIVE=OFF \
            -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
            -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF \
            -DCMAKE_HIP_FLAGS="-mcmodel=large -ftls-model=initial-exec" \
            -DCMAKE_HIP_COMPILER_LAUNCHER=ccache \
            -DCMAKE_C_COMPILER_LAUNCHER=ccache \
            -DCMAKE_CXX_COMPILER_LAUNCHER=ccache; \
    }; \
    cmake_one build "$FIRST"; \
    ccache -z; \
    cmake --build build --config Release -j$(nproc); \
    mkdir -p /app/lib; \
    for a in $ARCHES; do \
        if [ "$a" != "$FIRST" ]; then \
            cmake_one "build-$a" "$a"; \
            cmake --build "build-$a" --config Release -j$(nproc) --target ggml-hip; \
            d="build-$a"; \
        else \
            d="build"; \
        fi; \
        lib="$(ls -1 "$d/bin/libggml-hip.so" "$d/ggml/src/ggml-hip/libggml-hip.so" 2>/dev/null | head -1)"; \
        [ -n "$lib" ] || { echo "FATAL: no libggml-hip.so in $d (looked in bin/ and ggml/src/ggml-hip/)" >&2; exit 1; }; \
        real="$(readlink -f "$lib")"; \
        cp -P "$real" "/app/lib/libggml-hip-$a.so"; \
        echo "  libggml-hip-$a.so  $(du -h "$real" | cut -f1)"; \
        if [ -f "$d/bin/libggml-hip-arch.so" ]; then cp -P "$d/bin/libggml-hip-arch.so" /app/lib/; fi; \
        if [ "$a" != "$FIRST" ]; then rm -rf "$d"; fi; \
    done; \
    ccache -s

# ---- THE CROSS-ARCHITECTURE COLLECTIVE MODULE (issue #453, TODO #456) --------------------------------------
# ONE library that holds ONLY the collective's kernels -- the all-reduce pipeline, its combined
# load-convert-add kernel and its chunked copy -- compiled for EVERY architecture in `ROCM_DOCKER_ARCH`.  It is
# what lets a `-sm tensor` split that spans per-arch backend libraries run its collectives without RCCL and
# without a hand-built fat library: each rank gets one launch of its OWN instruction set, which is the
# single-kernel-per-rank structure a per-rank exchange over the public API cannot match (decode parity measured
# at 2 x R9700 / 9B Q8_0: 89.64 against the fused pipeline's 89.96 t/s).  A backend library carries ~350 MB of
# device code per arch and cannot link past ~2 GiB (`INVARIANTS.md` r401); this module is ~46 KB of device code
# per arch, 700 KiB for all eleven.
#
# IT IS NOT A BACKEND and must never be loaded as one: no `ggml_backend_init`, no registry entry, and a file name
# OUTSIDE the loader's `libggml-<backend>-*` pattern -- an arch-less candidate that matches that pattern is
# selected as a variant and opened on every start (`ggml_backend_variant_serves()` returns `!has_gfx`), which is
# the open-and-close class r401's loader rule exists to prevent.  The comm layer opens it privately, with
# `dlopen`, and only when it is about to serve a split across libraries; a build or an image without it keeps the
# per-rank exchange (`mixedce`), which is correct on its own.
#
# ITS OWN BUILD DIRECTORY, because the per-arch loop above configures ONE architecture per build and this library
# needs the whole list in ONE fat binary.  Only the module target is built, so the cost is one configure plus
# ~13 s of compile.
RUN --mount=type=cache,target=/root/.ccache,sharing=locked \
    set -eu; \
    if command -v ninja >/dev/null 2>&1; then GEN="-G Ninja"; else GEN=""; fi; \
    HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
    cmake -S . -B build-multi-ar \
        $GEN \
        -DGGML_HIP=ON \
        -DGGML_HIP_RCCL=ON \
        -DGGML_HIP_NO_VMM=OFF \
        -DGGML_CUDA_FA_QUANTS='q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;f8_e4m3-f8_e4m3' \
        -DAMDGPU_TARGETS="$ROCM_DOCKER_ARCH" \
        -DGGML_NATIVE=OFF \
        -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
        -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF \
        -DCMAKE_HIP_FLAGS="-mcmodel=large -ftls-model=initial-exec" \
        -DCMAKE_HIP_COMPILER_LAUNCHER=ccache \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache; \
    cmake --build build-multi-ar --config Release -j$(nproc) --target ggml-multi-ar; \
    mod="$(ls -1 build-multi-ar/bin/libggml-multi-ar.so build-multi-ar/ggml/src/ggml-hip/libggml-multi-ar.so 2>/dev/null | head -1)"; \
    [ -n "$mod" ] || { echo "FATAL: no libggml-multi-ar.so in build-multi-ar" >&2; exit 1; }; \
    cp -P "$(readlink -f "$mod")" /app/lib/libggml-multi-ar.so; \
    echo "  libggml-multi-ar.so  $(du -h "$mod" | cut -f1)  ($(echo "$ROCM_DOCKER_ARCH" | tr ';' ' ' | wc -w) arches)"; \
    rm -rf build-multi-ar

# Everything else is arch-independent; the plain libggml-hip.so is NOT shipped (only per-arch variants), so a
# device whose arch is not in the image has no HIP backend instead of an abort at its first kernel launch.
#
# `libggml-multi-ar*` is excluded for the same class of reason, and it is the defect r463 actually shipped: the
# FIRST architecture's build directory is a FULL build, so it contains its own one-architecture module, and a generic
# copy over /app/lib replaced the eleven-architecture module with that file.  A module carries no backend code and no
# registry entry, so nothing here wants its copy -- only the one built for the whole list, above.
RUN mkdir -p /app/lib \
    && find build -name "*.so*" ! -name "libggml-hip*" ! -name "libggml-multi-ar*" -exec cp -P {} /app/lib \;

# THE MODULE MUST COVER EVERY ARCHITECTURE THE IMAGE SERVES -- proved on the FINAL file, whatever order the copies
# above ran in.  The r463 image shipped `gfx1030` only (issue #453 comment 7571464162, read out of the published
# image with exactly the command in `.devops/check-module-arches.sh`), and a module with no code object for a rank's
# architecture does not fail politely: its first collective on that rank is `invalid kernel file` followed by
# `ggml_abort()`.  The delivery declines such a module at init since r467, which is a slower split rather than a dead
# process -- but an image must never ship one, and no registry query can see it (`scripts/build-containers.sh
# --verify-only` asks the registry, and asks it about tags).
#
# The check is ONE implementation (`.devops/check-module-arches.sh`, copied into the context by
# `scripts/build-containers.sh`) with THREE call sites, and the other two are the ones that matter: this stage's
# `base` and `full` stages run it after their last `COPY`, because r467's defect was a copy that ran AFTER this guard
# (`/app/full` carried the FIRST architecture's own module -- that arch's build is a full build -- and the `full`
# stage's `COPY --from=build /app/full /app` put it back).  A guard that runs before the last copy proves nothing.
COPY check-module-arches.sh /usr/local/bin/check-module-arches
RUN chmod 0755 /usr/local/bin/check-module-arches \
    && check-module-arches /app/lib/libggml-multi-ar.so "$ROCM_DOCKER_ARCH"

RUN mkdir -p /app/full \
    && cp build/bin/* /app/full \
    && rm -f /app/full/libggml-hip.so* \
    && rm -f /app/full/libggml-multi-ar.so \
    && cp *.py /app/full \
    && cp -r conversion /app/full \
    && cp -r gguf-py /app/full \
    && cp -r requirements /app/full \
    && cp requirements.txt /app/full \
    && cp .devops/tools.sh /app/full/tools.sh

## Base image
FROM ${BASE_ROCM_DEV_CONTAINER} AS base

# The architecture list the image serves, carried into every later stage as an ENV so the module guard can run there
# (an ARG is not inherited by a child stage).  `scripts/build-containers.sh --arch` overrides it in one place.
ARG ROCM_DOCKER_ARCH='gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1152;gfx1153;gfx1200;gfx1201'
ENV RDNA_BOOSTS_ARCH_LIST=${ROCM_DOCKER_ARCH}
# ... and in a LABEL, because `scripts/build-containers.sh --verify-only` has to grade the PUBLISHED module against
# the list the image claims to serve, and a label is the only self-description a registry query can read.
LABEL io.github.stew675.rdna-boosts.arches="${ROCM_DOCKER_ARCH}"

# the module guard, from the build stage -- the same implementation, run against the SHIPPED file below
COPY --from=build /usr/local/bin/check-module-arches /usr/local/bin/check-module-arches

# ROCm >= 7.14 dev images install the runtime under /opt/rocm/core-<ver>/lib
# (exposed as /opt/rocm/lib) and do not register it with the dynamic loader:
# there is no /etc/ld.so.conf.d entry and the images set no LD_LIBRARY_PATH.
# Without the line below libggml-hip.so cannot resolve libhipblas / librocblas /
# libamdhip64 / librccl, the HIP backend fails to dlopen and llama.cpp falls
# back to "no usable GPU found ... compiled without GPU support".  Harmless on
# the <= 7.2 -complete images, which register the path via ldconfig.
ENV LD_LIBRARY_PATH=/opt/rocm/lib

ARG BUILD_DATE=N/A
ARG APP_VERSION=N/A
ARG APP_REVISION=N/A
ARG RELEASE_TAG=N/A
ARG RELEASE_TIP=N/A
ARG RELEASE_BLOCKS=N/A
ARG IMAGE_URL=https://github.com/stew675/llama-cpp-rdna-boosts
ARG IMAGE_SOURCE=https://github.com/stew675/llama-cpp-rdna-boosts
LABEL org.opencontainers.image.created=$BUILD_DATE \
      org.opencontainers.image.version=$RELEASE_TAG \
      org.opencontainers.image.revision=$RELEASE_TIP \
      io.github.stew675.rdna-boosts.fork-point=$APP_VERSION \
      io.github.stew675.rdna-boosts.blocks=$RELEASE_BLOCKS \
      org.opencontainers.image.title="llama.cpp (rdna-boosts)" \
      org.opencontainers.image.description="llama.cpp patched with the rdna-boosts RDNA feature/perf set (ROCm)" \
      org.opencontainers.image.url=$IMAGE_URL \
      org.opencontainers.image.source=$IMAGE_SOURCE

RUN apt-get update \
    && apt-get install -y libgomp1 curl ffmpeg \
    && apt autoremove -y \
    && apt clean -y \
    && rm -rf /tmp/* /var/tmp/* \
    && find /var/cache/apt/archives /var/lib/apt/lists -not -name lock -type f -delete \
    && find /var/cache -type f -delete

COPY --from=build /app/lib/ /app

# The shipped module is the one this image serves, proved on the final file (r463 and r467 both shipped a
# one-architecture module; see the guard's own comment in the build stage).  For `base` this is the end of the story;
# `full` copies over it and re-runs the same check.
RUN check-module-arches /app/libggml-multi-ar.so "$RDNA_BOOSTS_ARCH_LIST"

### Full -- THE ONLY PUBLISHED IMAGE (the maintainer's ruling, 2026-12-02): every binary and the Python
### conversion tooling, with the SERVER as its entrypoint, so one pull serves both jobs and the invocation a
### `server` user already has (`docker run <image> -m model ...`) keeps working.  The three targets used to be
### `full`/`light`/`server`; light and server are still buildable (`--targets "light server"`) but shipping one
### removes the "which image do I need?" question for ~0.72 GiB, since they share 8 of their layers.
FROM base AS full

COPY --from=build /app/full /app

# ... and the same proof on the ONLY PUBLISHED TARGET, after its last copy.  This is the r467 defect's exact site:
# `/app/full` carries `build/bin`'s own module (the FIRST architecture's build directory is a full build), so this
# `COPY` replaced the eleven-architecture module AFTER the build-stage guard had passed.
RUN check-module-arches /app/libggml-multi-ar.so "$RDNA_BOOSTS_ARCH_LIST"

WORKDIR /app

ENV LLAMA_ARG_HOST=0.0.0.0

# The Python tooling layer installs a ~190 MB torch wheel over the network; on 2026-12-25 (r642) a
# `files.pythonhosted.org` read timeout failed the RUN after 136m51s of image build, discarding a fully
# compiled image.  pip gets a longer socket timeout, more retries, and a bounded outer retry loop.
RUN set -eu; \
    apt-get update; \
    apt-get install -y \
        git \
        python3-pip \
        python3 \
        python3-wheel; \
    pip_retry() { \
        for i in 1 2 3 4; do \
            if pip install --break-system-packages --retries 10 --timeout 120 "$@"; then \
                return 0; \
            fi; \
            echo "pip install failed (attempt $i/4); retrying in 10s" >&2; \
            sleep 10; \
        done; \
        return 1; \
    }; \
    pip_retry --upgrade setuptools; \
    pip_retry -r requirements.txt; \
    apt autoremove -y; \
    apt clean -y; \
    rm -rf /tmp/* /var/tmp/*; \
    find /var/cache/apt/archives /var/lib/apt/lists -not -name lock -type f -delete; \
    find /var/cache -type f -delete

# the server is the entrypoint (a `server` user's invocation is unchanged); every other tool, and upstream's
# tools.sh dispatcher, are in /app -- override with `--entrypoint /app/llama-cli` (or `/app/tools.sh --convert`).
# The probe targets the server's port: upstream's `common_params.port` default is 9931 in this tree.
HEALTHCHECK CMD [ "curl", "-f", "http://localhost:9931/health" ]

ENTRYPOINT [ "/app/llama-server" ]

### Light, CLI only
FROM base AS light

COPY --from=build /app/full/llama /app/full/llama-cli /app/full/llama-completion /app/

WORKDIR /app

ENTRYPOINT [ "/app/llama-cli" ]

### Server, Server only
FROM base AS server

ENV LLAMA_ARG_HOST=0.0.0.0

COPY --from=build /app/full/llama /app/full/llama-server /app/

WORKDIR /app

# the server listens on upstream's default port (common_params.port = 9931, r400 tree), NOT the 8080 an
# older doc/example assumed -- a 8080 probe marks the image unhealthy while the server is serving fine.
HEALTHCHECK CMD [ "curl", "-f", "http://localhost:9931/health" ]

ENTRYPOINT [ "/app/llama-server" ]
