# BUILDING.md — the two build shapes this delivery supports

`README.md` -> *Consumer workflow* says how to apply the patch set.  This file says how to configure the build that
follows it.

One question decides the shape: **does one backend library serve every card in one run?**

| your box | shape | module | RCCL |
|---|---|---|---|
| one card, or 2..N cards of ONE architecture | **A** — one library | not built | used for host-resident MoE |
| 2..N cards of TWO OR MORE architectures in one `-sm tensor` split | **B** — one library per arch | built, used | linked, not used by that split |

Shape B is required for a mixed run.  Shape B is also what the published images ship.  A mixed run cannot be served
by shape A, because one instruction set per library is the whole reason the split exists (`INVARIANTS.md` r401).

Both shapes build and run on Linux and on Windows.  The one platform difference is the collective module, which is a
HIP artefact on both: it is `libggml-multi-ar.so` on Linux and `ggml-multi-ar.dll` on Windows, and the comm layer
opens it through its own loader shim either way (`multi-ar-dynlib.h`).  Shapes, options and behaviour are otherwise
the same.

---

## Shape A — one library, any number of cards of one architecture

```bash
cmake -B build -DGGML_HIP=ON \
    -DGGML_HIP_RCCL=ON \
    -DAMDGPU_TARGETS=gfx1201 \
    -DGGML_HIP_NO_VMM=OFF \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF \
    -DCMAKE_HIP_COMPILER_LAUNCHER=ccache \
    -DCMAKE_C_COMPILER_LAUNCHER=ccache \
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
cmake --build build -j
```

**`-DAMDGPU_TARGETS`** (also spelled `-DGPU_TARGETS`) lists the architectures compiled into the one library.  Name
only the architectures you own.  Each one adds build time and about 350 MB of device code to the `.so`.  The library
stops linking at about four or five architectures (the ~2 GiB TLS ceiling, `INVARIANTS.md` r401).  A run with 1..N
cards of a named architecture uses this one library.  No mixed-architecture comm domain exists, so no collective
module is built and none is opened.

**`-DGGML_HIP_RCCL=ON`** is the delivery's development configuration.  It matters for **host-resident MoE** only
(`-lme`, `--host-experts pool`) on more than one card: the default chain sends a host-expert all-reduce to the RCCL
ring and a dense model to the copy engine (`ggml_backend_cuda_comm_select_arm()`).  `-DGGML_HIP_RCCL=OFF` builds and
runs; it is upstream's default.  The host-expert set then loses the ring arm and takes the slower form.

**`-DGGML_HIP_NO_VMM=OFF`** is the delivery's development configuration; `ON` is upstream's default.  Pass `OFF` if
you want the delivery's own numbers.

**`ccache` launchers**: the flash-attention template instances are the build's critical path.  An unchanged rebuild
drops from minutes to seconds.  The objects are replayed, so the code is identical.

**KV cache pairs**: a source build compiles the seven diagonal `GGML_CUDA_FA_QUANTS` pairs, so your `-ctk`/`-ctv`
choice is read natively.  `CONTAINERS.md` -> *Flash-attention KV-cache quantisation* lists them.

---

## Shape B — one backend library per architecture

Shape B exists because a HIP backend library cannot link past about 2 GiB, and the architecture count is what moves
it (`INVARIANTS.md` r401).  The delivery therefore compiles one library per architecture, and each library exposes
only the devices it was built for.

```bash
ARCHES="gfx1201 gfx1030"          # your cards; the first one also builds the executables
FIRST="gfx1201"

# 1. the executables + the first architecture's library
cmake -B build -DGGML_HIP=ON -DGGML_HIP_RCCL=ON \
    -DAMDGPU_TARGETS="$FIRST" \
    -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF \
    -DCMAKE_HIP_COMPILER_LAUNCHER=ccache
cmake --build build -j

# 2. each other architecture: the ggml-hip target only, in its own build directory
for a in gfx1030; do
  cmake -B "build-$a" -DGGML_HIP=ON -DGGML_HIP_RCCL=ON -DAMDGPU_TARGETS="$a" \
      -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
      -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF
  cmake --build "build-$a" -j --target ggml-hip
done

# 3. the collective module: ONE build, for the WHOLE architecture list, in its own directory
cmake -B build-multi-ar -DGGML_HIP=ON -DGGML_HIP_RCCL=ON \
    -DAMDGPU_TARGETS="gfx1201;gfx1030" \
    -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF
cmake --build build-multi-ar -j --target ggml-multi-ar

# 4. name the libraries, and put them where the loader looks
L=build/bin                                  # the directory that holds llama-cli
install -m755 build/bin/libggml-hip.so           "$L/libggml-hip-$FIRST.so"
for a in gfx1030; do install -m755 "build-$a/bin/libggml-hip.so" "$L/libggml-hip-$a.so"; done
install -m755 build-multi-ar/bin/libggml-multi-ar.so "$L/libggml-multi-ar.so"   # .dll on Windows
# keep libggml-hip-arch.so (from step 1) beside them: it is the arch probe, and it is not a backend
```

**The naming rule.**  The loader scans the executable's directory and the current directory for
`libggml-hip-<tokens>.so`, and it needs a `gfx` token in each name.  A name with no `gfx` token matches the
variant pattern with no architecture, so the loader opens it as a backend candidate on every start.  That is the
open-and-close behaviour `INVARIANTS.md` r401 exists to prevent.  So: `libggml-hip-gfx1201.so`, and never
`libggml-hip-multi-ar.so`.

**`libggml-hip-arch.so` is the arch probe.**  With it present, the loader opens only the libraries whose
architectures this process can see.  Without it, it opens every variant that matches the pattern.  Keep it beside
the per-arch libraries.

**The collective module is built automatically** by `GGML_BACKEND_DL=ON` (a build whose C++ compiler is `hipcc`
itself is excluded, which is not a configuration this delivery builds).  Step 3 is a separate configure only
because step 2 builds one architecture per directory.  The module needs the whole list in one binary.  It costs one
configure and about 13 s of compile, and it is 700 KiB for eleven architectures.

**What the module is, and is not.**  It holds only the collective's kernels: the all-reduce pipeline, its
load-convert-add kernel and its chunked copy.  It is not a backend.  It has no `ggml_backend_init`, no registry
entry and no score.  The comm layer opens it privately, and only when it is about to serve a split that spans
per-arch libraries.  On Windows the same build step produces `ggml-multi-ar.dll`, and its five ABI calls are exported
by name (`__declspec(dllexport)`); the private helpers are not exported, which is the same property the ELF build gets
from hidden visibility.  On a homogeneous run it is opened zero times.  If it is absent, is not the ABI this build
speaks, or refuses a rank set, the comm layer falls back to `mixedce` and the run continues.

**RCCL in shape B.**  Each per-arch library still links RCCL with `-DGGML_HIP_RCCL=ON`, and a homogeneous run on one
of those architectures still uses it for host-resident MoE.  A **mixed** split never reaches RCCL: the collective
module serves it, and `mixedce` is the fallback.  You do **not** need an RCCL kernel for the foreign architecture.
That requirement came from the r454 RCCL ring and it is retired.

---

## Verify the build

```bash
# the loader sees one registry per architecture, and every device name is unique
HIP_VISIBLE_DEVICES=0,1 ./build/bin/llama-cli --list-devices

# a homogeneous run (shape A or B): pin the devices
HIP_VISIBLE_DEVICES=0,1 ./build/bin/llama-cli -m MODEL -ngl 99 -sm tensor -c 4096 \
    -p "The capital of France is" -n 20 --seed 42 --temp 0 --no-display-prompt --single-turn

# a mixed run (shape B only): the census names the transport it used (needs -lv 4)
HIP_VISIBLE_DEVICES=0,1 ./build/bin/llama-cli -m MODEL -ngl 99 -sm tensor -ts 1/1 -fit off \
    -p hi -n 2 --no-display-prompt --single-turn -lv 4 2>&1 | grep 'comm domain'
#   transport=multi-ar   the module served the collective
#   transport=mixedce    the module is absent or was refused; the per-rank exchange serves it
```

**Pin `HIP_VISIBLE_DEVICES` on every multi-card run.**  An integrated GPU beside your cards is enumerated as a
device.  A split that enumerates every device then reaches one this build cannot serve.

**Do not list a device whose architecture the ROCm install has no kernel for.**  `--fit` (on by default) sizes the
placement by building a trial context, and that trial runs on every device you listed.  A device the install cannot
serve makes the trial fail with `invalid device function`.  Name only the devices the install covers, keep them first
in `-dev`, or pass `-fit off`.  That is a host configuration, not a delivery defect: on a box whose ROCm covers both
of its devices the same command line is clean (`TODO` #457 was retired for this reason).

**A mixed pair's greedy text is not an oracle.**  It is not reproducible across process starts.  Judge a mixed run
by its census line, its rate, and the prefill-logit KLD (`scripts/gate-prefill-logits.sh`).  Judge a homogeneous run
by same-seed greedy text, which is the delivery's coherence contract.

**Switches** (`DIAGNOSTIC.md` section 46, `ENVIRONMENT.md`): `GGML_CUDA_AR_MODULE=0` disables the module,
`GGML_CUDA_AR_MODULE=force` serves a homogeneous set through it, `GGML_CUDA_AR_MIXED_CE=0` restores the butterfly,
and `GGML_CUDA_AR_MIXED_CE_WIRE=fp32` selects the fp32 wire.  None of them is needed to run the delivery.  Every one
of them exists to test or to bisect.

## See also

| doc | what it answers |
|---|---|
| `README.md` | what the delivery is, and how to apply it |
| `CONTAINERS.md` | the published images, their architecture list and their pair set |
| `INVARIANTS.md` r401 | why the per-arch split exists, and the 2 GiB ceiling |
| `INVARIANTS.md` r453-r463 | the mixed-split history: the RCCL ring, `mixedce`, the collective module |
| `MANIFESTS.md` | the gates a change owes |
