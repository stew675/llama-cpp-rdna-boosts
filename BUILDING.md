# BUILDING.md — the two build shapes this delivery supports

`README.md` -> *Consumer workflow* tells you how to apply the patch set. This file tells you how to configure the
build that follows it.

One question decides the shape: **does one backend library serve every card in one run?**

| your system | shape | module | RCCL |
|---|---|---|---|
| one card, or 2..N cards of ONE architecture | **A** — one library | not built | used for host-resident MoE |
| 2..N cards of TWO OR MORE architectures in one `-sm tensor` split | **B** — one library per architecture | built, used | linked, not used by that split |

A mixed run needs shape B. Shape B is also the shape the published images ship. Shape A cannot serve a mixed run.
The reason is that a mixed split needs one instruction set for each library (`INVARIANTS.md` r401).

Both shapes build and run on Linux and on Windows. The only platform difference is the collective module. This
module is a HIP file on both platforms. Its name is `libggml-multi-ar.so` on Linux and `ggml-multi-ar.dll` on
Windows. The comm layer opens it through its own loader shim on both platforms (`multi-ar-dynlib.h`). The shapes,
the options and the behaviour are the same.

**Terms used in this file.**
* *architecture* — an AMD GPU family name, for example `gfx1201`. The short form *arch* only occurs in a file name
  or a flag.
* *card* — one discrete or integrated GPU device.
* *mixed run* — one run whose devices come from two or more architectures.
* *the delivery* — this patch set, applied to a llama.cpp tree.

---

## Shape A — one library, any number of cards of one architecture

```bash
export CCACHE_DEPEND=1
export CCACHE_NAMESPACE=rdna-boosts-hip-depend   # isolates the cache once from pre-issue-659 entries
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

**`-DAMDGPU_TARGETS`** lists the architectures that go into the one library. The spelling `-DGPU_TARGETS` also
works. Name only the architectures that you own. Each architecture adds build time and about 350 MB of device code
to the `.so` file. The link fails at about four or five architectures. The cause is the ~2 GiB TLS ceiling
(`INVARIANTS.md` r401). One run uses this one library for 1..N cards of a named architecture. No mixed-architecture
comm domain exists. Thus the build makes no collective module, and the run opens none.

**`-DGGML_HIP_RCCL=ON`** is the development configuration of the delivery. It matters only for **host-resident
MoE** on two or more cards (`-lme`, `--host-experts pool`). The default chain sends a host-expert all-reduce to the
RCCL ring. It sends a dense model to the copy engine (`ggml_backend_cuda_comm_select_arm()`). A build with
`-DGGML_HIP_RCCL=OFF` builds and runs. That setting is the upstream default. The host-expert set then loses the ring
arm and uses the slower form.

**`-DGGML_HIP_NO_VMM=OFF`** is the development configuration of the delivery. `ON` is the upstream default. Use
`OFF` if you want the numbers of the delivery. The published container image (`.devops/rdna-rocm.Dockerfile`) passes
the same flag (issue #610).

**The ccache launchers.** The flash-attention template instances are the critical path of the build. A rebuild with
no change drops from minutes to seconds. ccache replays the object files, so the code is the same. Set
`CCACHE_DEPEND=1` (as above): clang's `-E` for a HIP file prints only the host pass, so ccache's default
preprocessed fallback can replay a stale object after a device-only edit, with no warning (issue #659).
Depend mode hashes the `-MD` dependency file instead; the delivery's CMake emits it for HIP. If your cache
predates that setting, either use the namespace above (the scripts and the container do) or run `ccache -C`
once. One residual gap remains: a header included only inside a device-only `#if` is not in the host
dependency file; the current tree has no such include.

**KV cache pairs.** A source build compiles the seven diagonal `GGML_CUDA_FA_QUANTS` pairs. Your `-ctk`/`-ctv`
choice is thus read natively. `CONTAINERS.md` -> *Flash-attention KV-cache quantisation* lists the pairs.

---

## Shape B — one backend library per architecture

A HIP backend library cannot link past about 2 GiB. The architecture count moves that limit (`INVARIANTS.md` r401).
The delivery thus compiles one library for each architecture. Each library exposes only the devices of its own
architecture.

**All architecture lists below come from one variable, `ARCHES`.** Name your cards in `ARCHES` one time. Use spaces
between the names. `FIRST` is the card that hosts the run. Its library also builds the executables. The `OTHER`
loop covers the remaining cards. Do not write an architecture into a command. Write it into `ARCHES`. The r463
image shipped a module for the wrong architectures because a command held a hardcoded list (`WORKLOG.md`
261209.007). That defect does not fail at build time. It fails at the first collective of a rank whose architecture
is missing.

```bash
export CCACHE_DEPEND=1
export CCACHE_NAMESPACE=rdna-boosts-hip-depend   # isolates the cache once from pre-issue-659 entries
ARCHES="gfx1201 gfx1100"          # your cards, space separated.  EVERY list below comes from this line
FIRST="${ARCHES%% *}"             # the card that hosts the run; its library also builds the executables
OTHER=()                          # the rest -- empty for a one-card system, never a duplicate of FIRST
[ "$ARCHES" != "$FIRST" ] && OTHER=(${ARCHES#* })

# 1. the executables and the first architecture's library
cmake -B build -DGGML_HIP=ON -DGGML_HIP_RCCL=ON \
    -DAMDGPU_TARGETS="$FIRST" \
    -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF \
    -DCMAKE_HIP_COMPILER_LAUNCHER=ccache
cmake --build build -j

# 2. each OTHER architecture: the ggml-hip target only, in its own build directory
for a in "${OTHER[@]}"; do
  cmake -B "build-$a" -DGGML_HIP=ON -DGGML_HIP_RCCL=ON -DAMDGPU_TARGETS="$a" \
      -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
      -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF
  cmake --build "build-$a" -j --target ggml-hip
done

# 3. the collective module: ONE build, for the WHOLE architecture list.  This list is the UNION of every
#    architecture that any rank will run on.  Never use the local architecture alone.  `ARCHES` becomes the
#    semicolon list that cmake wants.
MODULE_ARCHS="${ARCHES// /;}"
cmake -B build-multi-ar -DGGML_HIP=ON -DGGML_HIP_RCCL=ON \
    -DAMDGPU_TARGETS="$MODULE_ARCHS" \
    -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF
cmake --build build-multi-ar -j --target ggml-multi-ar

# 4. name the libraries, and put them where the loader looks
L=build/bin                                  # the directory that holds llama-cli
install -m755 build/bin/libggml-hip.so           "$L/libggml-hip-$FIRST.so"
for a in "${OTHER[@]}"; do install -m755 "build-$a/bin/libggml-hip.so" "$L/libggml-hip-$a.so"; done
install -m755 build-multi-ar/bin/libggml-multi-ar.so "$L/libggml-multi-ar.so"   # .dll on Windows
# keep libggml-hip-arch.so (from step 1) beside them: it is the arch probe, and it is not a backend
```

**Do this after EVERY rebuild of the tree.** Step 1 builds `build/bin/libggml-hip.so`; step 4 is what makes the
per-architecture copies the loader actually opens. A rebuild does **not** update `libggml-hip-<arch>.so`, so a
tree that is rebuilt and not re-installed runs the PREVIOUS library and looks perfectly healthy: the run's own
`arch probe: visible '...' -> opening libggml-hip-<arch>.so` line does not say which build that file came from.
Measured 2026-12-10: an `libggml-hip-gfx1201.so` copied the day before, beside a freshly linked `libggml-hip.so`,
silently served a diagnostic arm with the older code and made a new switch look inert. Either re-run step 4 or
compare the two files (`sha256sum build/bin/libggml-hip.so build/bin/libggml-hip-<arch>.so` -- they must agree).

### Check the module before you run it

The module answers `ggml_multi_ar_arches()` with the architecture list of its own build. The comm layer compares
that list with the `gcnArchName` of each rank **at init**. The comm layer refuses a module that does not carry the
architecture of a rank. One line names the missing architecture and the list that the module does carry. The domain
then falls back to `mixedce`. It does not abort at the first collective. The `transport=` line of a `-lv 4` run
tells you which transport served the domain. You do not need an extra tool for this check:

```bash
nm -D --defined-only build-multi-ar/bin/libggml-multi-ar.so | grep ggml_multi_ar      # the ABI + the arch answer
HIP_VISIBLE_DEVICES=0,1 llama-cli ... -lv 4 2>&1 | grep -E 'transport=|does not carry'
# the DEVICE CODE, which is the question a launch asks (the symbols above are the same in a one-arch build):
llvm-objdump --offloading build-multi-ar/bin/libggml-multi-ar.so | grep -oE 'gfx[0-9a-z]+' | sort -u
#   gfx1100 gfx1201     <- must be the union of every architecture any rank runs on
```

A module whose `--offloading` list is SHORTER than your `ARCHES` is a correct build of the wrong object. It
declines at init and the split continues on the per-rank exchange (`mixedce`). In the published images the same
check runs at build time in three stages and again on the published artefact
(`.devops/check-module-arches.sh`; `scripts/build-containers.sh --check-module` builds and grades it without an
image, `--verify-only` grades the pulled one).

A module built from the local architecture alone declines on a mixed system, and the run continues on the
per-rank exchange. You pay the price of that fallback. Measurement on a
gfx1201 + gfx1100 pair with the dense 27B `-sm tensor`: `tg256` 37.07 against the module's 48.96, and `pp2048` 1945
against 1993.

### The naming rule

The loader scans the executable directory and the current directory for `libggml-hip-<tokens>.so`. Each name must
contain a `gfx` token. A name with no `gfx` token matches the variant pattern with no architecture. The loader then
opens that file as a backend candidate on each start. This is the open-and-close behaviour that `INVARIANTS.md`
r401 prevents. Use `libggml-hip-gfx1201.so`. Never use `libggml-hip-multi-ar.so`.

### `libggml-hip-arch.so` is the arch probe

Keep the probe beside the per-architecture libraries. When the probe is present, the loader opens only the
libraries whose architectures this process can see. When no probe is present, the loader opens each matching variant
in file-name order.

**The device list follows the file-name order of the libraries, and that is a known inconsistency.** A positional
argument indexes the loaded device LIST, not the device NAME. The three positional things are the `-ts` weights,
the order of `-dev`, and the head/tail assignment of `-sm layer`. On a mixed system the libraries open in file-name
order: `libggml-hip-gfx1100.so` before `libggml-hip-gfx1201.so`, because `1100` sorts before `1201`. Thus
`--list-devices` can read `ROCm1, ROCm0`, where a one-library build reads `ROCm0, ROCm1`.

Read the names, and give `-ts` its weights in the order that the list prints. Ordering the libraries by the device
order of the probe was measured and **is not shipped**. On this fleet it costs the mixed host-expert `-sm tensor`
prefill 57 %: pp2048 2487 against 5783. A one-library build reads the same rate in either order
(`INVARIANTS.md` r467).

**Comparing two build shapes? Pin `-dev` by name in BOTH, and read the partition per device NAME.** A buffer-size
pair quoted as sizes alone is satisfied by two different placements: with no `-dev`, the two-library loader lists
`ROCm1` first and `-sm layer`'s head half lands on the other card than it does in a one-library build (18146.51 MiB
on `ROCm1` against `ROCm0`, same two numbers). Use `-dev ROCm0,ROCm1` in `llama-cli` and `-dev ROCm0/ROCm1` in
`llama-bench` (the slash form is ONE run over both devices; a comma is one run per device) on both sides, then
compare `load_tensors: ... model buffer size`, the compute buffers and `sched_reserve`'s node/split/copy counts
(`INVARIANTS.md` r467 rule 3, `WORKLOG.md` 261210.008).

### The module is built automatically

`GGML_BACKEND_DL=ON` also builds the collective module. The build excludes the case where the C++ compiler is
`hipcc` itself. The delivery does not build that configuration. Step 3 above is a separate configure only because
step 2 builds one architecture for each directory. The module needs the whole list in one binary. It costs one
configure and about 13 s of compile. It is 700 KiB for eleven architectures.

### What the module is, and what it is not

The module holds the kernels of the collective, **and nothing else**:
* the all-reduce pipeline, with its load-convert-add kernel and its chunked copy;
* the 2-rank copy-engine single-exchange form that the large-tensor arm of the delivery uses;
* the **N-rank copy-engine form** (r468): reduce-scatter then all-gather, one direct send per peer per phase, which
  is the ALL-REDUCE arm for three or more ranks. The pipeline is what serves the decode-sized tensors, and what a
  rank set falls back to; it is never the multi-rank answer by default, because at `n` ranks it pulls every peer's
  whole tensor (`(n-1)x` the data against this form's `2(n-1)/n`). Measured on 3 x R9700, `-sm tensor -ts 1/1/1`: a
  dense 27B at pp2048 `1941 -> 1581` and a 35B-A3B MoE at pp2048 `7865 -> 6173` when the form is switched off
  (`GGML_CUDA_AR_CE_SINGLE=0`), i.e. the pipeline was 18 % and 21 % behind it;
* the two **sequence-parallel slice forms** (ABI **2**): the token-axis reduce-scatter and the token all-gather;
* the **8-bit copy-engine wire** (ABI **3**, TODO #495): the same q8_0/Hadamard wire the delivery's
  `GGML_CUDA_ALLREDUCE=q8ce` uses, shared from `allreduce-q8.cuh` + `allreduce-hip.cu`, selectable per handle with
  `ggml_multi_ar_set_wire(handle, 1)` when the caller asked for `q8ce`. It serves the large-tensor forms only; the
  pipeline keeps the bf16 wire for small tensors, and a shape q8 cannot represent (`ne % 32 != 0`, too many ranks)
  downgrades to bf16. It is lossy and opt-in, never a default.

This is one implementation, compiled for each architecture in the list. The comm layer of the delivery calls the
same code from the other side. Thus a mixed domain and a one-library domain cannot drift apart.

The module carries no backend code. It is not a backend. It has no `ggml_backend_init`, no registry entry and no
score. The comm layer opens it privately, and only to serve a split that spans per-architecture libraries. On
Windows the same build step makes `ggml-multi-ar.dll`. Its ABI calls are exported by name
(`__declspec(dllexport)`): `ggml_multi_ar_abi_version`, `_arches`, `_init`, `_allreduce`, `_reduce_scatter`,
`_all_gather`, `_set_wire`, `_calls` and `_free`. The private helpers are not exported. The ELF build gets the same property
from hidden visibility. A homogeneous run opens the module zero times. The comm layer falls back to `mixedce`, and
the run continues, in four cases: the module is absent; its ABI is not the ABI that this build speaks; it does not
carry the architecture of a rank (see above); or it refuses a rank set.

### The version word and the architecture answer are different questions

The **version word** is the shape of a call. A module that speaks `3` must serve all four collectives and the wire
selector (`set_wire`). A module that serves only some of them would leave part of a graph on the fallback, without a
message.

The **architecture answer** is the build of the module. `ggml_multi_ar_arches` is **optional**. A module that does
not answer keeps the behaviour before r467. A decline based on MISSING information would remove the transport from
a pair that works.

Suppose you pair a new module with an older backend library, or the opposite. You then get `mixedce` and the
fallback census. You do not get a crash. An image carries both files from one build, so this cannot occur there.
`CONTAINERS.md` stops the image build when the module does not cover each architecture of `ROCM_DOCKER_ARCH`. That
missing coverage is the defect that r463 shipped.

### RCCL in shape B

Each per-architecture library still links RCCL with `-DGGML_HIP_RCCL=ON`. A homogeneous run on one of those
architectures still uses RCCL for host-resident MoE. A **mixed** split never reaches RCCL. The collective module
serves it, and `mixedce` is the fallback. You do **not** need an RCCL kernel for the other architecture. That
requirement came from the r454 RCCL ring and is retired.

---

## Verify the build

```bash
# the loader sees one registry per architecture and each device name is unique.  Note the ORDER: the libraries
# open in file-name order, so -ts takes its weights in the order printed here (read the names, not the positions).
HIP_VISIBLE_DEVICES=0,1 ./build/bin/llama-cli --list-devices
#   arch probe: visible 'gfx1201 gfx1100' -> opening libggml-hip-gfx1100.so, libggml-hip-gfx1201.so
#     ROCm1: ... (gfx1100)      <- listed first, because gfx1100's library opens first
#     ROCm0: ... (gfx1201)

# a homogeneous run (shape A or B): pin the devices
HIP_VISIBLE_DEVICES=0,1 ./build/bin/llama-cli -m MODEL -ngl 99 -sm tensor -c 4096 \
    -p "The capital of France is" -n 20 --seed 42 --temp 0 --no-display-prompt --single-turn

# a mixed run (shape B only): the census names the transport that served it (needs -lv 4)
HIP_VISIBLE_DEVICES=0,1 ./build/bin/llama-cli -m MODEL -ngl 99 -sm tensor -ts 1/1 -fit off \
    -p hi -n 2 --no-display-prompt --single-turn -lv 4 2>&1 | grep 'comm domain'
#   transport=multi-ar   the module served the collective
#   transport=mixedce    the module is absent or was refused; the per-rank exchange serves it
```

**Pin `HIP_VISIBLE_DEVICES` on each run with two or more cards.** An integrated GPU beside your cards is
enumerated as a device. A split that enumerates each device then reaches a device that this build cannot serve.

**Do not list a device when the ROCm install has no kernel for its architecture.** `--fit` is on by default. It
sizes the placement by building a trial context. That trial runs on each device that you listed. A device that the
install cannot serve makes the trial fail with `invalid device function`. Do one of three things: name only the
devices that the install covers; put them first in `-dev`; or use `-fit off`. This is a host configuration, not a
defect of the delivery. On a system whose ROCm covers both of its devices, the same command line is clean (`TODO`
#457 was retired for this reason).

**The greedy text of a mixed pair is not an oracle.** It is not reproducible across process starts. Judge a mixed
run by its census line, by its rate, and by the prefill-logit KLD (`scripts/gate-prefill-logits.sh`). Judge a
homogeneous run by same-seed greedy text. That text is the coherence contract of the delivery.

### A `-sm layer` rate is a property of the card's clock state, so pin it and quote it

Measured on a gfx1201 + gfx1100 pair (`r468`): the same two builds read **0.879** of one library's tg128 in one
clock state and **0.987** in another, and the two states are indistinguishable in sysfs -- both read
`power_dpm_force_performance_level=manual` and `OD_SCLK 1: 3000Mhz`, while the APPLIED ceiling moved 3286 -> 1910
-> 1624 MHz (the live `hwmon/freq1_input`) across three writes. Pinning the level
(`power_dpm_force_performance_level=high`) closed the gap to 0.984 and the per-device kernels were the same code in
every state (identical VGPR/SGPR/LDS/scratch/grid), so the gap was the clock and never the two libraries
(`INVARIANTS.md` r467, `WORKLOG.md` 261210.008).

So: put both cards in a known state before an arm (`scripts/tune-gpu.sh`), and **quote the state with the rate** --
the level plus the live sclk, which `scripts/tune-gpu.sh --watch SEC` samples for you while the arm is running. A
level change or an OD write does not necessarily restore the previous ceiling; a driver reload does. A rate quoted
without its state is not comparable with another session's, even on the same box.

**Wire.** `GGML_CUDA_ALLREDUCE=q8ce` selects the module's 8-bit wire for the large-tensor forms (ABI 3); unset or
any other value keeps the bf16 wire. With `GGML_CUDA_AR_MODULE=0` there is no module to carry q8, so the mixed
domain prints one WARN and uses `mixedce`'s bf16 wire (a downgrade, not a failure).

**Switches** (`DIAGNOSTIC.md` section 46, `ENVIRONMENT.md`). `GGML_CUDA_AR_MODULE=0` disables the module.
`GGML_CUDA_AR_MODULE=force` serves a homogeneous set through the module. `GGML_CUDA_AR_MIXED_CE=0` restores the
butterfly. `GGML_CUDA_AR_MIXED_CE_WIRE=fp32` selects the fp32 wire. You do not need any of them to run the
delivery. Each one exists to test or to bisect.

## Build parallelism: what `-j` to use, and where the time goes

Almost all of a HIP build is **device code generation, one translation unit at a time**: with no `-fgpu-rdc` there
is no cross-TU device link, so each `.cu` code-generates its own whole device IR at `-O3` and the cost is additive
across the 319 TUs. Measured cold (empty build directory, `-DGGML_CCACHE=OFF`, `ggml-hip` target, 16 cores / 32
threads, 91 GiB RAM, gfx1201) — the full table and the arm-by-arm method are in
`benchmarks/2026-12-13-device-codegen-levers.md`:

| `-j` | wall | CPU | note |
|---:|---:|---:|---|
| 8 | 739 s | 5 734 s | starved |
| **16 (physical cores)** | **392 s** | **5 892 s** | the sane default |
| 24 | 368 s | 7 861 s | 6 % less wall, 33 % more CPU (SMT contention) |
| 24, `TMPDIR` on a real disk | 373 s | 7 866 s | no difference |

* **`-j` = your physical core count** is the default to use. A wider `-j` buys a few percent of wall clock and
  costs a third more CPU and power; it is legitimate when wall clock is the only thing that matters (a one-shot
  image build), which is why `-j$(nproc)` in the container build is deliberate.
* **`TMPDIR` does not need to leave tmpfs.** Each TU writes a transient image, but the in-flight total stayed
  ~2 GiB and the build never used more than 20 GiB of RAM on a 91 GiB box — the staging filesystem is not a
  constraint at any sane `-j`.
* **Keep the device optimization level at the default (`-O3`).** `-O1` cuts ~24 % off a cold build and costs
  **−80 % dense / −68 % MoE prefill** (the hand-unrolled quantized GEMM loses its schedule; decode is
  unaffected and the logits are bit-identical, so no text gate can see it).
* **Splitting a kernel TU into smaller TUs does not shorten the total build** — the codegen is additive (measured
  +1.3 % for a 2-way and +5.3 % for a 4-way split of the widest TU), because there is no superlinear late-link
  term to reclaim. It is an *incremental rebuild* lever (what one edit recompiles), not a cold-build one.

## See also

| doc | what it answers |
|---|---|
| `README.md` | what the delivery is, and how to apply it |
| `CONTAINERS.md` | the published images, their architecture list and their pair set |
| `scripts/tune-gpu.sh` | one known DPM/OD state per discrete card, and `--watch` for the live sclk (`--help`) |
| `INVARIANTS.md` r401 | why the per-architecture split exists, and the 2 GiB ceiling |
| `INVARIANTS.md` r453-r467 | the mixed-split history: the RCCL ring, `mixedce`, the collective module |
| `MANIFESTS.md` | the gates that a change owes |
| `benchmarks/2026-12-13-device-codegen-levers.md` | the `-j` curve, the device opt-level A/B and the TU-split measurement behind the section above |
