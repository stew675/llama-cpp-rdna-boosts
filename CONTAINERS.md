# Prebuilt ROCm containers (GHCR)

The ROCm container images are built and published by the off-host worker
(`radiance`) running [`scripts/container-watch.sh`](scripts/container-watch.sh),
which invokes [`scripts/build-containers.sh`](scripts/build-containers.sh)
(`ghcr.io/stew675/llama-cpp-rdna-boosts`).  A tag-push CI build took ~5 h for
two ROCm lines, and because a failed/timed-out run wrote no registry cache,
every retry started cold; the same build on a worker is
minutes-to-tens-of-minutes and fails with a usable log.  The old matrix lives on in
[`.github/workflows/docker-ghcr.yml`](.github/workflows/docker-ghcr.yml) as a
**manual `workflow_dispatch` fallback only**.

The script does **not** rebuild or ship the patches themselves; it re-creates
the patched tree the same way the consumer workflow does:

1. download upstream `ggml-org/llama.cpp` at the fork point (read from
   `release.json`; currently `a55e952b8`)
   as a tarball (no full history) — unless the canonical tip
   (`release.json.tip`) is already in the local fork checkout, in which case it
   materialises that tip directly and verifies its git tree,
2. `git init` + one base commit (`git add -A -f`, so upstream-tracked files
   that match `.gitignore` are kept and the base tree is canonical), then
   `scripts/apply-all.sh` applies the default set (`patches/0000`-`patches/0017`, then the temporary `patches/0300`) with strict `git am` — the optional `01xx` artifacts are never in an image,
3. write the build-context `.dockerignore` (from `.devops/dockerignore`) and
   build with [`.devops/rdna-rocm.Dockerfile`](.devops/rdna-rocm.Dockerfile),
   an adaptation of upstream llama.cpp's `.devops/rocm.Dockerfile`
   (adds `-DGGML_HIP_RCCL=ON`, `-DGGML_RPC=ON`, `-DGGML_HIP_NO_VMM=OFF`, an RDNA-only `AMDGPU_TARGETS`, and a
   `ROCM_IMAGE_SUFFIX` switch for the `-complete`/`-full` base images).
   The ignore list is documented in the file itself: version control, build output, and the artifacts that would
   make the context unsendable (a 36 GB model shard, a 5 GB KLD base).  A pattern must never match a tracked source
   file -- upstream tracks `models/ggml-vocab-*.gguf`, the one tracked thing `*.gguf` drops, which is why the
   `models/` directory itself is not ignored.  The compile stage takes `-G Ninja` only if `ninja` is on `PATH` in
   the base image (measured 2026-12-01: neither ROCm line has it, so the images build with Unix Makefiles and no
   dependency is added for it -- `TODO` #418),
4. tag `full`, `light` and `server` per ROCm line with the moving tag, the
   fork-point tag and the **release** tag (`<tag>-<release>`, r222), pass the
   release provenance as build args (`RELEASE_TAG`/`RELEASE_TIP`/`RELEASE_BLOCKS`
   become the OCI labels) and, with `--push`, push them to GHCR.

## RPC: mixing a card of another vendor

The image carries the RPC backend (`libggml-rpc.so`) and the **`ggml-rpc-server`** binary, both built from the
release tag's own tree (`-DGGML_RPC=ON` in the Dockerfile; ggml's own default is OFF).  That is the supported way
to pair an RDNA card with a card of another vendor without a hybrid build: one process per driver, joined with
`--rpc HOST:PORT` in layer or tensor split.  The image is the same tree on both sides, so a `llama-server` from
the image and a `ggml-rpc-server` from the image always agree.

**Both ends must come from the same tree.**  The protocol version, the `ggml_op` table and the `rpc_tensor` layout
are one shared definition per tree and never per backend, so any two binaries from this image, or from one source
build, agree whichever backend each one serves.  A peer from a *different* tree does not: this delivery's op table
has nine more entries and `GGML_MAX_SRC` is 12 against upstream's 10, so an `rpc_tensor` record is 320 bytes here
against 304 there.  Upstream's handshake compares the major and minor digits only, so a stock server is accepted
and then rejects the first request as `malformed request`.  Build both ends from the same tree; do not pair a
release binary with a distribution package.  `INVARIANTS.md` r469.

## Images

Registry path: `ghcr.io/<owner>/<repo>` (here
`ghcr.io/stew675/llama-cpp-rdna-boosts`).

| ROCm | base image | tags |
|------|-----------|------|
| 10.2   | `rocm/dev-ubuntu-24.04:10.2.0-full`   | `full-rocm-10.2`, `rocm-10.2`, `latest` (+ the immutable `-<fork-point>` and `-<release>` variants of each) |
| 7.2  | `rocm/dev-ubuntu-24.04:7.2.4-complete`  | `full-rocm-7.2` *(manual dispatch only)* |

**ONE image, `full` (the maintainer's ruling, 2026-12-02).**  It carries every binary *and* the Python conversion
tooling, with **`llama-server` as its entrypoint**, so the invocation a server user already has
(`docker run <image> -m model ...`) is unchanged and everything else is one `--entrypoint` away
(`--entrypoint /app/llama-cli`, or `/app/tools.sh --convert ...` for upstream's dispatcher).  The three targets
(`full`, `light`, `server`) shared **8 of their 10 layers** -- measured, compressed: `full` 10.72 GiB, `light` and
`server` 10.00 GiB each -- so one image costs ~0.72 GiB less than three and removes the "which do I need?" question.
Published: **10.67 GiB compressed** (~25-29 GB on disk), 10 layers, of which the 8 per-arch `libggml-hip-*.so`
plus the probe are ~3.0 GB; no plain `libggml-hip.so` is shipped (the loader takes the probe's answer, and a
device with no library gets the stderr warning instead of a wrong-arch library).
`light` and `server` are still buildable (`--targets "light server"`) but are no longer published.

> **ROCm 7.14.1 is RETIRED (2026-12-02, the maintainer's ruling)** and **10.2.0 is the only published line**: a
> cold image build on the worker paid two full compiles per release (10 arches x 2 lines), and nothing in the
> delivery needs the older line.  `scripts/build-containers.sh` defaults to `--rocm 10.2`; `--rocm 7.14.1`
> still builds it on request, and its old registry tags age out of `cleanup-ghcr.py`'s window.
>
> **ROCm 10.1 was retired on 2026-11-23.**  10.1's
> hipBLASLt is **1.4**, the pre-`c50ea60130f` library whose per-shape candidate container makes hipBLASLt pick a
> different solution per process -- the mechanism behind `GREEDY-PURITY.md` §44.  It also broke every gate that
> forced `/opt/rocm-10.1.0-gfx120X/lib` into `LD_LIBRARY_PATH` while the build linked 10.2: a cross-process text
> comparison then became a coin flip (`INVARIANTS.md` r359-wip).  `scripts/build-containers.sh` refuses the line
> rather than building it.  An existing `rocm-10.1*` tag is left in the registry until `cleanup-ghcr.py`'s window
> passes; do not pull it for a result you intend to quote.

**ROCm 7.2 is not built by default.**  Its `-complete` base image compiles several times more slowly
than the `-full` lines, and from release r10 onward its full image no longer fitted the 6 h build
`timeout-minutes`; a timed-out build also never wrote the registry cache, so every retry started cold
and failed the same way -- which blocked the (then build-chained) `release` job and left every tag
release uncut.  The 7.2 line is still buildable with `--rocm 7.2` (or a manual `workflow_dispatch`
asking for `7.2`), but expect it to be slow and possibly to time out.

Each tag also has an immutable `<tag>-<fork-point>` variant pinned to the fork
point (currently `<tag>-6050b467c`; earlier releases used `<tag>-a55e952b8`,
`<tag>-84e76d8a2`, `<tag>-ebbb18522`, `<tag>-d1d3c3396` and `<tag>-790cf51aa`)
and a `<tag>-<release>` variant pinned to the RELEASE (e.g.
`ghcr.io/stew675/llama-cpp-rdna-boosts:full-rocm-10.2-v19-8e821c729-r483`; older releases used the `server-rocm-*`
  names, which are no longer published).
`rocm-<version>` is an alias of `full-rocm-<version>` (the published image, server entrypoint, with
its own `-<release>` variant); `latest` points at the newest ROCm (10.2) server
image.

**Provenance: pin the release, and read the labels (r222, issue #272 follow-up).**
The fork-point variants cannot say *which release* an image carries, because one
fork point serves many releases, and the moving tags (`rocm-10.2`, `latest`) are
overwritten every release.  A reporter on issue #272 could not tell whether the
"newer fork image" he had tested was r218 or r219.  So every image also carries
`-<release>` tags, and its labels name the release instead of only the fork point:

```
$ podman inspect --format '{{json .Labels}}' ghcr.io/stew675/llama-cpp-rdna-boosts:rocm-10.2 | python3 -m json.tool
{
  "org.opencontainers.image.version": "v16-6050b467c-r222",     # the release (release.json .release)
  "org.opencontainers.image.revision": "80bfb80be...",          # its canonical tip (.tip)
  "io.github.stew675.rdna-boosts.fork-point": "6050b467c",      # the fork point (.base)
  "io.github.stew675.rdna-boosts.blocks": "16",
  "org.opencontainers.image.created": "...",
  ...
}
```

Images built before r222 carry the fork point in `version`/`revision` and no
release label; treat their release as unknown.  When reporting a container
issue, quote the `-<release>` tag or the `org.opencontainers.image.version`
label, never a digest alone.

The image carries one backend library **per architecture** -- `libggml-hip-gfx1201.so`,
`libggml-hip-gfx1151.so`, ... -- and at startup the loader loads every one that can serve a GPU in the box:

| family | arches | status |
|---|---|---|
| RDNA2 | `gfx1030` | best-effort; externally validated (V620) |
| RDNA3 | `gfx1100` `gfx1101` `gfx1102` `gfx1103` | `gfx1100` supported; `gfx1101` is Navi 32 (RX 7800/7700 XT, PRO W7700/V710) and the rest are compiled, unvalidated |
| RDNA3.5 | `gfx1150` `gfx1151` `gfx1152` `gfx1153` | `gfx1150`/`gfx1151` supported (`gfx1151` is the primary APU validation box); `gfx1152`/`gfx1153` are newer parts, compiled and unvalidated |
| RDNA4 | `gfx1200` `gfx1201` | supported (`gfx1201` is the primary validation arch) |

The set lives in `.devops/rdna-rocm.Dockerfile` (`ARG ROCM_DOCKER_ARCH`) and every name is present in both
ROCm line's LLVM target list (10.2), `build-containers.sh` logs the
set it really built; `--arch LIST` overrides it for a smoke build.

**Why per-arch libraries, and not one fat `libggml-hip.so`.**  A single HIP backend library cannot carry a
wide arch set: the fat multi-arch object does not link past ~2 GiB.  x86-64 has no 64-bit TLS relocation, so
`.got` must be reachable from every TLS-referencing instruction; with 8 architectures in ONE object the ~390 MB of device
bundle per arch pushes `.got` ~2.7 GB from the early text and `ld.lld` fails with
`relocation R_X86_64_GOTTPOFF out of range ... references 'ggml_cuda_fa_had'` (measured; `INVARIANTS.md`
r401).  `-mcmodel=large` fixed the earlier PC32 class and `-ftls-model=initial-exec` fixed TLSGD, but the GOT
reach is a hard x86-64 limit -- so the delivery splits by **architecture** instead, which is the same
mechanism upstream already uses for CPUs (`libggml-cpu-zen4.so`, `...-icelake.so`, ... chosen by score at
startup).

What that means for a user:

* **Nothing to configure.**  Each library records the arch it was compiled for (`GGML_CUDA_DEVICE_ARCHES`) and
  exposes only those devices.  A small **arch probe** (`libggml-hip-arch.so` -- HIP's runtime API only, no
  kernels, so it registers no device code) tells the loader which architectures are visible, and the loader
  then opens **only** the libraries for those: on a single-GPU box exactly one is opened, and a box with
  several architectures opens one per architecture and uses them all.  The other libraries are never opened
  (which is also why this shape is safe: a HIP library registers device code when opened and unregisters it
  when closed).
* **A GPU whose arch is not in the image gets a warning that names it** (`no hip backend library for the
  visible architecture(s) 'gfx1101'`) and that device stays unused; the model runs on the GPUs that are
  covered, or on the CPU if none is.  Nothing aborts with `ROCm error: invalid kernel file`.
* **`--arch LIST` is how you trim or widen the set**, e.g. `--arch gfx1201` for a fast smoke or a
  single-GPU deployment; each arch is one more compile of the `ggml-hip` target and ~390 MB in the image.
* **A source build is unaffected**: it compiles one library for its own `-DGPU_TARGETS`/`-DAMDGPU_TARGETS`
  and links it directly (or, with `-DGGML_BACKEND_DL=ON`, ships it as the plain `libggml-hip.so`).
* **The image also carries the collective module** (`/app/lib/libggml-multi-ar.so`, ~170 KiB for one arch and
  ~700-850 KiB for all eleven).  It holds the collective's kernels -- the all-reduce pipeline, the 2-rank
  single-exchange form, the N-rank copy-engine form (r468), the two sequence-parallel slice forms (ABI 2) and the
  shared 8-bit q8_0/Hadamard wire (ABI 3, TODO #495) -- for
  **every** arch in the image's list, and it is what lets a `-sm tensor` split that spans two architectures run its
  collectives without RCCL and without a per-user source build (`BUILDING.md` shape B, `INVARIANTS.md` r463/r468).
  It is not a backend: its name is
  outside the loader's `libggml-<backend>-*` pattern, so the loader never opens it -- measured inside the image,
  `LD_DEBUG=files` over a real `--list-devices` references it **0** times -- and the comm layer opens it privately,
  and only for a mixed split.  Its device code is 42-46 KiB per arch, which is 0.13 % of one per-arch library, so
  it does not move the ~2 GiB link ceiling above.  The image build compiles it in its own `build-multi-ar` directory
  and fails the build if the module is missing (`FATAL: no libggml-multi-ar.so`), because a silently absent module
  turns every mixed run into the slower fallback.
* **The module must cover EVERY architecture in the image, and the build proves it in three stages.**  The module's
  code objects are one per architecture in `ROCM_DOCKER_ARCH`, so a module that carries fewer than the image serves
  cannot serve a split that reaches one of the others: the launch fails with `invalid kernel file` unless the
  delivery declines it at init (it does, since r467 -- a slower split, not a dead process).  **Two releases shipped
  exactly that**: r463 `libggml-multi-ar.so` carried `gfx1030` only (issue #453 comment 7571464162), because the
  FIRST architecture's build directory builds every target, module included, and a later generic `.so` copy into
  `/app/lib` replaced the eleven-arch module with that one-architecture file; and **r467 shipped it again** (issue
  #453 comment 7585522716) from a second site of the same class -- `/app/full` was filled with `cp build/bin/*`,
  which carries the first arch's module, and the `full` stage's `COPY --from=build /app/full /app` put it back
  AFTER the build-stage guard had passed.  The shipped README's `llvm-objdump --offloading` on the r467 image read
  `gfx1030` while `/app` served eleven.  The fix is one implementation with three call sites --
  `.devops/check-module-arches.sh` -- run in the build stage, in `base` after `COPY --from=build /app/lib/`, and in
  `full` after `COPY --from=build /app/full /app`, so the guard runs on the file that ships, after the LAST copy;
  `/app/full` no longer carries a module at all.  The image also states its own list in the
  `io.github.stew675.rdna-boosts.arches` label, which is what `scripts/build-containers.sh --verify-only` grades the
  PUBLISHED module against -- it now reads the `.so` out of the image and fails on a short list, so "every tag
  resolves" can no longer stand in for "the image works" (the r467 defect had all six tags resolving perfectly).
  `scripts/build-containers.sh --check-module` is the cheap instrument: ~10 s of compile for the eleven-arch module
  and the same guard, with no image build at all.  Read the number out of any image with
  `podman run --rm --entrypoint llvm-objdump IMAGE --offloading /app/libggml-multi-ar.so | grep -oE -- '--gfx[0-9a-z]+'`.

**Why the APU and RDNA2 rows are in the list.**  A device with no code object in the image is a device the
image cannot serve -- issue #158 was RDNA2, and issue #404 was a Phoenix `gfx1102` iGPU used for a multimodal
projector alongside a discrete card (vanilla upstream's list carried `gfx1101`/`gfx1102`, this delivery's did
not).  Each additional arch costs build time and image size, not correctness: the RDNA-only paths fall back at
runtime, and `GCN` (which is what enables upstream's GCN sparse FA arm) is defined only for GCN4/GCN5
(`gfx803`/`gfx900`/`gfx906`/`gfx909`/`gfx90c`), so no RDNA row switches that arm on.

**Cost.**  One full compile of the executables plus one `ggml-hip`-only compile per additional arch (~5 min
each on a 32-core box, ~390 MB each in the image).  The recipe is proven on a box with a log and a running GPU
*first* and only then handed to the worker (see "Offload the image build to a worker"); `--arch gfx1201` is
the fast local smoke.

### Flash-attention KV-cache quantisation: seven pairs from source, five in the image

`GGML_CUDA_FA_QUANTS` (`ggml/CMakeLists.txt`) is the compile-time list of `<type_K>-<type_V>` pairs the FA
kernels are instantiated for.  **A pair that is not compiled is not a refusal: both operands are staged to
f16 and the attention runs on the f16 path** (correct, and slower at depth).

**A source build (r433; nine from r404 to r432) compiles seven diagonal pairs** -- `f16`, `bf16`, `q8_0`,
`q5_1`, `q4_0`, `iq4_nl`, `f8_e4m3` -- so every KV cache type a consumer has a reason to pick is read
natively.  That is the `ggml/CMakeLists.txt` default: the pair set belongs to the user's `-ctk`/`-ctv`
choice, not to the packaging.  r433 dropped `q4_1` and `q5_0` **on a measurement, not a size budget**: at
4.5-6.0 bpw neither earns a pair (`q4_1` carries 11 % more KV than `iq4_nl` for a 34 % higher mean KLD at
16k depth; `q5_0` is beaten by `q5_1` on size, quality and decode speed).  r443 then retired both outright:
their instance TUs were deleted and naming either in `GGML_CUDA_FA_QUANTS` is now a configure error.  A
`q4_1` / `q5_0` cache still works through the f16-staging fallback with a warning naming `iq4_nl` / `q5_1`
as the replacements (`benchmarks/2026-12-05-kv-type-size-speed-quality.md`,
`benchmarks/2026-12-19-issue-578-retired-kv-types.md`).

**The published images ship five of them** (`f16`, `bf16`, `q8_0`, `q5_1`, `f8_e4m3`), pinned by
`-DGGML_CUDA_FA_QUANTS=` in `.devops/rdna-rocm.Dockerfile`'s build stage.  The reason is the image's own
size budget, not a preference: each `libggml-hip-<arch>.so` carries every instance, the x86-64 link floor
allows 4-5 arches per library (`INVARIANTS.md` r401), and nine pairs cost 422 HIP TUs against 267 at the
five (`INVARIANTS.md` r404).  A KV cache of **`q4_0` or `iq4_nl`** in an IMAGE, and of the retired
**`q4_1` or `q5_0`** in every build, therefore takes the f16-staging fallback, and the dispatcher says so
once per type
(`no FlashAttention tile/MMA kernel compiled for K/V type q4_0 ... converting K and V to f16 instead (slow)`).
`q8_0` (`-ctk q8_0 -ctv q8_0`) and `q5_1` are the fast quantised choices in an image, and `f16`/`bf16` the
reference ones.

**The fallback is a decode loss that grows with depth, and that is why the source default keeps a pair for
every cache type a consumer has a reason to pick.**
Measured 2026-12-02 (r404, issue #412), 2 x R9700 gfx1201, `-sm tensor`, `ROCm 10.2`, 27B Q4_K_M,
`llama-bench -p 512 -n 128 -r 2`, the same build with and without `q4_0-q4_0` compiled:

| KV | depth | tg128 with the pair | tg128 without it |
|---|---:|---:|---:|
| q4_0 | d0 | 50.10 | 50.98 (r383) |
| q4_0 | d32768 | **41.24** | 45.93 |
| q4_0 | d98304 | **32.16** | 41.47 |
| f16 | d98304 | 38.72 | 38.68 |

A q4_0 cache is *faster* than f16 at depth when its pair is compiled (41.47 against 38.68 at d98304), so a
source build that dropped it would be handing a q4_0 user a 22 % decode loss with no accuracy gain -- and no
memory gain either: the f16 staging scratch says the opposite.  Measured on 1 GPU, Qwen3.5-4B Q8_0,
`-c 65536`, `-ctk/-ctv q4_0`, the compute buffer reads **69.70 MiB** on a build with `q4_0-q4_0` and
**342.40 MiB** without it (+272.7 MiB, peak VRAM 5.59 against 5.87 GiB).  The compiled pair set itself costs no
VRAM: the instances sit in the `.so`'s device bundle and load on demand: **401.9 MB at five pairs, 641.0 MB at
nine** (r404), and **505.6 MB at the seven-pair r433 default** (gfx1201-only build).  The pairs r433 dropped
are the two whose removal costs least: they are the ones a consumer has no measured reason to choose.

Both sets are one flag away, in either direction:

* **from source**: the default needs no flag; any list works, e.g. the image's five
  `-DGGML_CUDA_FA_QUANTS='q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;f8_e4m3-f8_e4m3'`, or `all` (all 81 pairs,
  much longer compile);
* **as an image**: edit the `FA_QUANTS_IMAGE` value in `.devops/rdna-rocm.Dockerfile` and rebuild.  It is a
  shell variable inside the build RUN and not a build argument, deliberately: a pair set passed to one image
  but not to the next is a silent A/B.

The image serves the HTTP API on **9931** (upstream's `common_params.port` default, not the `8080` older
examples used -- pass `--port 8080` if you want the old mapping), every other tool lives in `/app` (the Python conversion tooling included).  On a Fedora/SELinux host a model volume needs a relabel (`-v ~/models:/models:ro,Z`) or
`--security-opt label=disable`, or the load fails with `failed to open GGUF file (Permission denied)`.

### Strix Point (gfx1150)

`gfx1150` (Strix Point: Ryzen AI 9 HX 370, Radeon 890M) is part of the target
set.  It is the same RDNA3.5 family as `gfx1151` but different silicon, and it
was added after a validation on a Strix Point host (issue #88): a
`gfx1150;gfx1151` build is clean, the same-seed greedy text is byte-identical
between the native `gfx1150` code and the `gfx1151` code, and `GET_ROWS`
220/220, `MUL_MAT_ID` 931/931, `FLASH_ATTN_EXT` 6358/6358, `FLASH_ATTN_QSA`
26/26, `INDEXER_TOPK` 3/3, `HC_MIX` 30/30, `GATED_DELTA_NET` 46/46 and
`RMS_NORM` 51/51 are green.

Images published **before this change** (for example `server-rocm-10.0` built at
`2dbece4`) carry no `gfx1150` code object and fail on the first kernel launch
with:

```
ggml_cuda_compute_forward: GET_ROWS failed
ROCm error: device kernel image is invalid
  current device: 0, in function ggml_cuda_compute_forward at .../ggml/src/ggml-cuda/ggml-cuda.cu:3172
```

For those, either build from source with `gfx1150` in the target list, or make
the runtime present the device as `gfx1151` with
`HSA_OVERRIDE_GFX_VERSION=11.5.1`:

```bash
docker run --rm -it \
  --device /dev/kfd --device /dev/dri --group-add video \
  -e HSA_OVERRIDE_GFX_VERSION=11.5.1 \
  -v ~/models:/models:ro,Z -p 8080:9931 \
  ghcr.io/stew675/llama-cpp-rdna-boosts:rocm-10.2 \
  -m /models/<model>.gguf -ngl 999
```

(compose equivalent: `environment: [HSA_OVERRIDE_GFX_VERSION=11.5.1]`.)  The
override is a workaround for the older images, not a substitute for the native
target.  On the validation host `llama-bench` (9B Q8_0) measured 577.27 vs
580.30 t/s `pp512` and 10.61 vs 10.65 t/s `tg128` for native `gfx1150` vs the
`gfx1151` override, within noise.  Reported and reproduced in
[#88](https://github.com/stew675/llama-cpp-rdna-boosts/issues/88).

> **Toolchain caveat (7.2).**  ROCm 10.2 is the toolchain the delivery's claims
> and validation records are measured on.  ROCm 7.2 has been **reported** (not yet
> reproduced here) to break greedy purity where 7.14 is clean, see the "Separate,
> untriaged" note in `TODO.md` item 22; it was also dropped from the automatic release
> matrix because its image build outgrew the runner timeout (see the note above).
> Prefer `rocm-10.2` for speculative decoding and for anything
> compared against the recorded hashes; if a 7.2 run disagrees with a 10.2 run,
> suspect the toolchain before the delivery.

The ROCm `>= 7.14` `-full` base images do not register `/opt/rocm/lib` with the
dynamic loader (no `/etc/ld.so.conf.d` entry, no `LD_LIBRARY_PATH`), so the
image sets `LD_LIBRARY_PATH=/opt/rocm/lib` in its `base` stage — without it the
HIP backend cannot dlopen and llama.cpp reports "no usable GPU found".

### RDNA2 (gfx1030) — best-effort, externally validated

`gfx1030` (Navi 21: RX 6800/6800 XT/6900 XT, Radeon Pro V620/W6800) is
**compiled into the image** so RDNA2 owners get the generic, runtime-dispatched
paths instead of a first-kernel `ROCm error: invalid kernel file` (issue #158).
It is **not** a supported target: the maintainer has no usable RDNA2
device, so there are no performance claims and no purity gates for it.  Treat an
RDNA2 result as informational, never as a delivery gate.

It is, however, **no longer unvalidated**: TODO #66 was closed 2026-10-20 on a Radeon Pro V620
(`gfx1030`) run — `test-backend-ops` `FLASH_ATTN_EXT` 6389/6389 and `MUL_MAT` 2444/2444, plus coherent
`-fa 1` generation in a 3-card mixed `gfx1100`+`gfx1030` `-sm tensor` split to 32K depth
(`archive/work/rdna2/RESOLUTION.md`, `WORKLOG.md` 261020.012).  That validates the *platform*, not a
performance number, and it does not add an RDNA2 gate to this repo.

What applies / what does not:

* The RDNA3/4-only features fall back at runtime by design: `mmb_enabled()`
  and the QSA3 support predicate return false for RDNA2, the dp4a / tile-FA
  fallbacks are upstream, and the generic wins (scheduling, host-resident MoE,
  k-quant decode, prefill MMQ) do apply.
* **r76 folds `@slavap`'s tuned RDNA2 paths** (PR #165, from
  `sixvolts/llama-halo-hybrid`): the tile kernel gets a per-DKQ gfx1030 config
  table, gfx1030 launch caps and a WGP-aware occupancy compute (HIP's query
  assumes a quarter of the RDNA2 register file and reported 0 for the tuned
  configs), the partial-batch load branch fixes the kv=113 no-flat-scratch fault
  (`-fa on` is now usable), and the wide kernels read Q from a pre-converted
  global half2 buffer (+~30 % on the 512-column kernel).  The k-quant path gets
  the Navi21 `MMVQ_PARAMETERS_NAVI21` rows/warps table and the MMQ float scale.
  **All of it is gated to RDNA2** (`#if defined(RDNA2)` /
  `GGML_CUDA_CC_IS_RDNA2`), so gfx1100/gfx1151/gfx1201 keep their previous
  codegen and numerics.
* Two WMMA helper shims had to gain an RDNA2 compile branch for the set to
  build at all (`mmb.cu`, `fattn-qsa3.cu`).  They are now `#if defined(RDNA4)
  ... #elif defined(RDNA3) ... #else <no-op> #endif`, so RDNA2 compiles a dead
  arm that is never launched; RDNA3/RDNA4 codegen is byte-identical.
* **BLAS routing is covered.**  rocBLAS in the `10.2.0-full`
  base image carries `gfx1030` Tensile kernels (verified), so the `cublas`
  fallback works.  hipBLASLt does **not** ship `gfx1030`, but llama.cpp uses
  rocBLAS unless `ROCBLAS_USE_HIPBLASLT` is set — which this delivery does not
  set.
* **`-fa on` should now be safe on RDNA2** (the kv=113 partial-batch fault is
  fixed), but it remains unvalidated by the maintainer; slavap's V620 run of
  `test-backend-ops -o FLASH_ATTN_EXT` is a full pass on the add-on tree.  If a
  long-context prompt still aborts, run `-fa off` and report it on issue #158.
* **The RDNA2 long-context prefill deficit is closed behind r208.**  Issue #214 reported the delivery
  14-19 % *slower* than stock at 120k on gfx1030 / gfx1031 (the reporter's RX 6700 XT), and @slavap's
  V620 reproduced it.  It was not the host side: the tile kernel's launch config and the checked tail's
  register pressure.  r208 folds three RDNA2-only changes into block 05 (the `q_global` threshold 16 -> 64,
  the D=256 `ncols2` cap lift, and a clamped in-bounds tail) which lift pp2048 @ d32768 from 1041.0 to
  1259.8 t/s (stock 1231.7) and tg256 @ d131072 from 50.9 to 62.4.  The mechanism, why the cap was stale
  and what keeps this RDNA2-only are in `patches/README.md` block 05 (r208) and `WORKLOG.md` 261103.013.
  **Still the submitter's numbers**: they were measured on a Radeon Pro V620 (`gfx1030`, Navi 21),
  not by the maintainer, and RDNA2 stays a best-effort target with no gate in this repo.

Validation path: build from source with `gfx1030` in the target list, or pull
this image, and report back on issue #158.  The tester checklist is
`archive/work/rdna2/BETA-TESTING.md`.

## Running

```bash
# server, all RDNA families, ROCm 10.2
docker run --rm -it \
  --device /dev/kfd --device /dev/dri \
  --group-add video \
  -v ~/models:/models:ro,Z -p 8080:9931 \
  ghcr.io/stew675/llama-cpp-rdna-boosts:rocm-10.2 \
  -m /models/Qwen3.5-4B-Q8_0.gguf -ngl 99 -sm tensor -mg 0
```

If the package is private, authenticate first:
`echo "$GHCR_TOKEN" | docker login ghcr.io -u <user> --password-stdin`.

## Triggering and releases

Releases are tagged by hand and the images are built and pushed by the off-host
worker (see "Offload the image build to a worker" below); only the cheap asset
packaging stays in CI:

- **tag push** (`v<blocks>-<base>-r<N>`, the release identity) →
  [`.github/workflows/release.yml`](.github/workflows/release.yml) attaches
  `rdna-boosts-all.patch`, `patches.tar.gz`, `release.json` and `SHA256SUMS`
  to the GitHub Release (about a minute; no compiler, no Docker).  The tag is
  checked against `release.json.release` and the `v<blocks>-<base>-r<N>` shape.
- **the image recipe is PROVEN LOCALLY before a tag hands it to the worker.**  The watcher builds whatever the
  tag carries, ~10 minutes after the tag is pushed, with no supervision — so a Dockerfile/flag change (an arch
  set, a linker flag, a base-image bump) is first built, linked and **run on a GPU** on the maintainer's box
  (`scripts/build-containers.sh`, which builds the one `full` image, then a `llama-cli`/`llama-server` smoke in the
  image), and only then tagged.  The tag is the handoff, not the experiment: r400 lost a day to four image
  restarts whose only new information was a linker error the local build would have shown in one run.
- **off-host image build** → the `radiance` watcher (`scripts/container-watch.sh`)
  sees the new tag and runs the tag's own `scripts/build-containers.sh --push --prune` there
  (default line: 10.2 only).  For a manual build, run the same script on whichever box
  you prefer; either way it reads the tree from `release.json`, not from the tag.
  **The watcher runs the script as it exists in the TAG it is building**, so a
  fix to the script or the Dockerfile only reaches the images of a release whose
  tag already contains it.  To re-label an already-published release, run the
  build by hand from `main` on the worker (same command), holding the watcher's
  `flock` (`$HOME/.cache/rdna-containers/.lock`) so cron skips, then write the
  tag into `$HOME/.cache/rdna-containers/last-built` so the watcher does not
  rebuild the unlabelled images (r222 did exactly this).
- **a release is only finished when the images RESOLVE** — a push's exit status is not proof.
  `scripts/build-containers.sh --verify-only` asks the registry about every tag the release owes and
  fails on a missing tag **or** on a moving tag (`latest`, `rocm-<line>`, `full-rocm-<line>`, …) that
  still carries the *previous* release's digest.  Run it from anywhere after the worker reports
  `pushed` (anonymous read works, the package is public): it needs only `skopeo`, or `curl` + `jq` for
  ghcr.io.  `--push` runs the same check itself and now FAILS the push step if a tag does not resolve,
  so the watcher's failure signal fires instead of a silent no-op.  Run it on the tree whose
  `release.json` you mean to verify — the release's tag/commit, or `main` when that *is* the release.  A tree
  carrying a release that is still being cut (a bumped `release.json`, no tag yet) correctly reports the
  new release's `-<release>` tags as `MISSING`; that is the check answering "has this release been
  published", not a defect.
  **The module grade pulls the published `full` image, and that pull is its own BOUNDED step** — a
  registry query cannot see inside a `.so`, so the check runs the image's own `llvm-objdump` on
  `/app/libggml-multi-ar.so`, which needs the image locally.  `podman run` pulls implicitly and a stalled
  registry blob has no short read timeout: on 2026-12-11 an r479 `--verify-only` on the primary box wrote
  6.8 GB and then sat with a flat staging dir, asleep on a socket, inside `timeout 3600` — up to an hour of a
  release step that looks like nothing is running.  The pull is now its own step under
  `CONTAINER_PULL_TIMEOUT` (default 900 s), the graded run uses `--pull=never` so a second one cannot hide in
  it, and a pull that fails or times out reports `UNKNOWN ... unverifiable` instead of hanging.  The registry
  half needs no image at all, so **`--verify-only` on the box that has the image** (the worker, which built it)
  is the cheap place to grade coverage; running it on a box without the image pays a multi-GB download.
- `docker-ghcr.yml` no longer runs automatically (no tag or schedule trigger);
  it is a manual `workflow_dispatch` fallback.  It builds and pushes the **one** published image
  (`full`, target `full`) under the same names the worker uses (`full-rocm-<line>`, the fork-point
  variant, `rocm-<line>` and `latest`); the `light` and `server` targets are never published, so a tag
  for them there would only create a name a consumer reads as `manifest unknown` (issue #364).

Ordinary commits to `main` (docs / `WORKLOG.md` / `benchmarks/`) run
[`.github/workflows/validate.yml`](.github/workflows/validate.yml) instead,
which applies the patch set and checks it against `release.json` in about a
minute.  Building the six images (2 ROCm lines x 3 targets) for a docs commit
was wasted runner time, and it let a docs push fail at `git am` when the
workflow's fork point had gone stale — the breakage this split exists to
prevent.

### Cutting a release

`release.json` is the single source of truth: the fork point, the canonical
upstream tree of that fork point, the canonical tip/tree of the applied set,
the block count, and the sha256 of every shipped artifact.  `apply-all.sh`,
`validate-set.sh` and the workflows all read it, so the fork point cannot
drift out of sync in one place while another stays stale.

To cut a release after a re-base or a block amendment:

```bash
# refresh the artifact hashes and stamp the release name (the git tag is the
# release identity; it MUST equal release.json.release)
./scripts/make-release.sh --release v<blocks>-<base-sha>-r<N>
# or, on a re-base, set all four metadata values together:
./scripts/make-release.sh \
  --release v<blocks>-<base-sha>-r1 \
  --base <new-base-sha> \
  --base-tree "$(git -C ~/llama.cpp rev-parse <new-base-sha>^{tree})" \
  --tip  <canonical-tip> \
  --tree "$(git -C ~/llama.cpp rev-parse <canonical-tip>^{tree})"

./scripts/validate-set.sh          # strict apply + tree/hash/checksum gate

# The images are built by the off-host worker after the tag is pushed (see
# "Offload the image build to a worker").  Prove the recipe HERE first, on one
# target and one line before the full run, and run the built image on a GPU:
# the worker only ever sees the tag.
./scripts/build-containers.sh                                    # the smoke: it must LINK
./scripts/build-containers.sh --push --prune           # then the release build (10.2 only)

# freeze it: annotated tag on the commit that carries this release.json
git tag -a v<blocks>-<base-sha>-r<N> -m "rdna-boosts v<blocks>-<base-sha>-r<N>"
git push origin main v<blocks>-<base-sha>-r<N>

# after the worker reports the tag pushed (~10 min + the build), PROVE it landed:
./scripts/build-containers.sh --verify-only    # 0 = every tag resolves and latest carries this release
```

**Release naming.**  One tag per release, `v<blocks>-<base-sha>-r<N>` (e.g. `v15-6050b467c-r138`), where `N` is
that base's revision: `r1` is the release that lands the re-base and `r2`,
`r3`, ... each later release on the same base.  `release.json.release` must be
exactly the tag — `validate.yml` checks the manifest, and
[`release.yml`](.github/workflows/release.yml) refuses to package a tag that
disagrees with it or does not match `v<blocks>-<base-sha>-r<N>`.  Only a **tag push**
cuts a release; an image build never bumps the revision and never
creates a Release.  (The historical `v16-790cf51aa` tag predates the explicit
`-rN`; it is the `r1` of its base.  Two revisions were never tagged —
`v16-790cf51aa-r5` was built by a dispatch and `v16-d1d3c3396-r1` is the
re-base — so they exist only in `release.json` history.)

The `v*` tag push runs [`release.yml`](.github/workflows/release.yml), which
attaches `rdna-boosts-all.patch`, `patches.tar.gz`, `release.json` and
`SHA256SUMS` to the GitHub Release.  Consumers can pin the tag and verify the
checksums instead of tracking a moving `main`.  The tag's name is checked
against `release.json.release` before anything is packaged, so a release can
never ship under a name the manifest does not record.  The images themselves
are pushed separately by the off-host worker running `scripts/build-containers.sh`.

The `tree` field in `release.json` is the strongest check available: CI
rebuilds the patched source from a tarball and asserts the resulting git tree
is byte-for-byte the recorded canonical tree.  If it fails, the patch set
and/or the recorded base are not the delivery.

To build the images for a branch before tagging, run
`scripts/build-containers.sh` against `release.json` — it builds from the
canonical tree, so it does not need the branch to be merged or tagged.  The
manual fallback remains available via `workflow_dispatch` on
`.github/workflows/docker-ghcr.yml` (merge first, since GitHub only exposes it
once the workflow is on the default branch).

## Manual build

The normal release path is the off-host worker above.  This is the manual or fallback
path (and the fast smoke test) — build and push the release images without CI:

```bash
gh auth refresh -h github.com -s write:packages            # once; podman needs write:packages
gh auth token | podman login ghcr.io -u stew675 --password-stdin

./scripts/build-containers.sh --prepare-only               # reconstruct + verify the release tree
./scripts/build-containers.sh --list-tags                  # what this release owes (source of truth)
./scripts/build-containers.sh --push           # build + push the release images (10.2 only)
./scripts/build-containers.sh --verify-only                # prove every tag RESOLVES, and that the
                                                           # moving tags carry this release (exit 1 if not)

# fast smoke: one ROCm line, one GPU arch, one target, no push
./scripts/build-containers.sh --arch gfx1201                      # one-arch smoke of the published image
```

`--src DIR` overrides the build-context tree (default `$HOME/llama-src`);
`--llama DIR` is the local fork checkout the canonical tip is borrowed from
(default `$HOME/llama.cpp`; when the tip is absent the script falls back to the
tarball + `apply-all.sh`).  `--arch LIST` trims `AMDGPU_TARGETS` for a fast
smoke build — the published image uses the Dockerfile's full RDNA set
(`gfx1100;gfx1150;gfx1151;gfx1200;gfx1201`).

### ccache

`.devops/rdna-rocm.Dockerfile` installs the upstream static ccache **4.12.3**
(the version the maintainer's host validates, not Ubuntu's older package) and
compiles with `-DCMAKE_{HIP,C,CXX}_COMPILER_LAUNCHER=ccache`, mirroring
`~/bin/build-llama-rocm`.  The cache lives in a `/root/.ccache` build
cache-mount, so it is never an image layer and does not change the published
images.  The Dockerfile sets `CCACHE_DEPEND=1` and
`CCACHE_NAMESPACE=rdna-boosts-hip-depend`: clang's `-E` for HIP prints only the
host pass, so ccache's default preprocessed fallback could replay an old object
after a device-only edit (issue #659); depend mode hashes the `-MD` depfile that
the delivery's CMake now emits for HIP, and the namespace isolates old store
entries.  Measured single-arch (`gfx1201`, `light`): a cold compile is ~10 min;
a `--no-cache` rebuild replays from ccache in **~1m28s** (835/836 direct hits).
A release whose sources mostly match the previous one therefore recompiles only
the delta.  One eleven-architecture object set is ~18.6 GiB (~20.0 GB), so `CCACHE_MAXSIZE=20G`
was pinned at 99.9 % and evicting on every miss; since 2026-12-25 it is **80G**, keeping several
tree sets resident.  `podman system prune` clears the cache.

### Cleanup

After a successful push, pass `--prune` to remove the locally built
`ghcr.io/...` images, stale buildah working containers and the unused
intermediate images they pin, while **keeping the ROCm base images and the
ccache store** — re-pulling the ~20 GB base images on every release is the
waste a bare `podman system prune -a` causes:

```bash
./scripts/build-containers.sh --push --prune
```

`podman image prune -f` alone is not enough: every `podman build` leaves ~22
external buildah working containers (`podman ps -a --external`, names ending
`-working-container`), and those containers pin the old build-stage images so
the prune skips them.  By 2026-12-25 the worker had accumulated 107 stale
working containers and 86 old images (~44 GiB).  `scripts/cleanup-podman.py`
runs in `--prune` (Podman only) after the tagged images are untagged: it skips
if another podman/buildah build is active, removes the stale external
`-working-container` containers, then removes every unused untagged image
child-before-parent with `podman rmi -i` (never `-f`), keeping every tagged
image, every image a remaining container references, and the ccache store.
`--dry-run` prints the plan without removing anything.

### Registry cleanup (GHCR)

GHCR keeps every manifest ever pushed: a multi-arch image is an index version
plus one version per architecture, and every time a moving tag advances the
manifest it left behind stays as an untagged version.  That is thousands of
unreachable versions per year.  On every `--push`, `build-containers.sh` now
prunes them with [`scripts/cleanup-ghcr.py`](scripts/cleanup-ghcr.py):

* **keep** any version created within `--keep-days` (default **7**, about one
  release cycle, so the previous base survives as a rollback), and
* **keep** any version carrying a `*-<base>` tag for the current release's base
  (`--keep-base`, from `release.json`), so the images just pushed can never be
  deleted,
* **keep** any *untagged* version created within an hour of a kept tagged one
  (a multi-arch index's platform children are pushed as separate untagged
  versions; today's images are single-manifest, so this is a guard for the
  future),
* **delete** everything else.

```bash
# normal release: cleanup is on with --push
./scripts/build-containers.sh --push --prune

# opt out, or widen/narrow the window
./scripts/build-containers.sh --push --prune --no-cleanup
./scripts/build-containers.sh --push --prune --keep-days 14
```

The prune needs a token with the **`delete:packages`** scope (once):

```bash
gh auth refresh -h github.com -s delete:packages
```

A GitHub bulk-delete throttle (the secondary rate limit on destructive calls) is
reported as a warning, not a failure — the images are published either way, and
re-running finishes the prune.  Without the scope the cleanup is skipped with a
warning.  The tool is dry-run by default (`--apply` deletes); run it by hand any
time to see the plan, or to prune a different package (e.g. a defunct one):

```bash
./scripts/cleanup-ghcr.py --package llama-cpp-rdna-boosts --keep-days 7
./scripts/cleanup-ghcr.py --package llama-cpp-rdna-boosts --keep-days 7 --apply
```

---

## Offload the image build to a worker

Building the images ties up the primary box for tens of minutes per release.  A
second machine can poll for new release tags and build/push in the background via
`scripts/container-watch.sh`.

**Setup (once, on the worker).**  The worker needs `podman`, `gh`, `jq`, `python3`,
`curl`, `git` and `flock`, plus network access to `codeload.github.com` (the base
tarball), Docker Hub (the ROCm base images) and `ghcr.io`.  A clone of this repo
(HTTPS is enough: the worker only fetches) and, optionally, a `~/llama.cpp`
checkout.  Then:

```bash
# clone (or update) the delivery repo
git clone https://github.com/stew675/llama-cpp-rdna-boosts.git

# install the watcher OUTSIDE the checkout: bash reads a running script
# incrementally, so it must not replace itself mid-run.  The watcher exports each
# release tag into a private directory and never checks out the shared checkout.
install -m 755 ~/llama-cpp-rdna-boosts/scripts/container-watch.sh ~/bin/rdna-container-watch.sh

# the worker's validation cron is also an installed copy, and the repo script is the
# supported version (a stale copy kept the retired per-block ladder for months)
install -m 755 ~/llama-cpp-rdna-boosts/scripts/validate-gpu.sh ~/bin/rdna-validate-gpu.sh

# authorization (interactive, once).  A classic PAT needs write:packages (push)
# and delete:packages (the prune); with a PAT, skip the refresh and use
#   echo ghp_... | gh auth login -h github.com --with-token
gh auth login -h github.com
gh auth refresh -h github.com -s write:packages -s delete:packages

# keep rootless podman usable from cron after logout/reboot:
sudo loginctl enable-linger "$(id -un)"

# poll every 10 minutes
( crontab -l 2>/dev/null; echo '*/10 * * * * $HOME/bin/rdna-container-watch.sh >> $HOME/.cache/rdna-containers/watch.log 2>&1' ) | crontab -
```

The watcher refreshes `~/.config/containers/auth.json` from `gh auth token` on every
run (`REGISTRY_AUTH_FILE`), so the credential is persistent and does not depend on the
login session's temporary `$XDG_RUNTIME_DIR/containers/auth.json`; no separate
`podman login` is needed once `gh` is authenticated.  `loginctl enable-linger` is
required so rootless podman still has a runtime dir when the user is logged out.

The watcher fetches tags, takes the newest release tag (`v<blocks>-<base>-r<N>`) **by tag creation date** — it does not
pin the block count, so a `v12-*` -> `v13-*` rename cannot make it go quiet (it did: r107/r108, fixed 2026-10-22)
(not a version sort: the base SHA is in the tag name, so a re-base to a lower-sorting
base would otherwise be missed), and if it differs from
`~/.cache/rdna-containers/last-built`, exports that tag with `git archive` into a private
`~/.cache/rdna-containers/src-<tag>.*` directory (removed when the run ends) and runs the exported
`scripts/build-containers.sh --push --prune` there.  **It does not pass `--rocm`**: the ROCm line set is a property
of the release, so it comes from the tag's own script (set `ROCM_LINES=...` in the environment only to
override it deliberately).  That is not pedantry — the r366-lineage worker kept a 2026-11-06 copy of the
watcher that hardcoded `--rocm "7.14.1 10.1"`, the delivery retired 10.1 on 2026-11-23 and made
`build-containers.sh` refuse it, and **every release from r354 to r358 died 4 s in without publishing an
image** (GitHub issue #364).  `--prune`
removes the images just built plus dangling layers after a successful push, so the
worker's disk stays bounded; the ROCm base images (~20 GB each) and the ccache
store (bounded at `CCACHE_MAXSIZE=80G`, raised from 20G on 2026-12-25 because one eleven-arch
object set is ~18.6 GiB / 20.0 GB and the store sat at 99.9 % full, evicting every prior release)
are deliberately kept.  A `flock` serialises builds; the log is `~/.cache/rdna-containers/build-<tag>.log`.
`FORCE_TAG=<tag>` and `BUILD_EXTRA=--no-cleanup` (or the other envs in the script header) override behaviour.

**Superseded builds are aborted (2026-12-25, r645).**  Tags can arrive faster than a full 11-arch recompile
(the r645 build was still running while r643/r644/r645 queued).  While a build runs, the watcher re-fetches tags
every `SUPERSEDE_POLL` seconds (default 60) and, when a newer release tag exists, terminates the build's process
group and logs `aborted <tag> (superseded by <newer>)` without counting a failure or filing an issue.
`SUPERSEDE_ABORT=0` disables it; a `FORCE_TAG` build defaults to 0 so an explicit rebuild is not cancelled.

**The watcher never checks out or refreshes the delivery checkout, and both halves of that bite (r333).**  It runs from
`~/bin/rdna-container-watch.sh`, exports the tag into a private tree, and only ever
runs `git fetch --tags`; `~/llama.cpp` is never fetched either.  This also keeps a concurrent release commit or
validation checkout from mutating `release.json`/scripts mid-build: on 2026-12-25 the watcher had the shared checkout
on r641 when another process switched it to `main` (the r642 prep commit), so `apply-all.sh` applied tree `109c8c1e`
while `build-containers.sh` expected `e442d7e0` and r641 failed in 84 s.  So on a long-lived worker the local `main` rots
(the `radiance` box was found on **`r249` — 41 revisions behind** while its watcher was healthy and reporting
`up to date`), and `~/llama.cpp` never gains the new release tips, which makes `build-containers.sh` take the slow
branch on **every** build (`reconstructing … from the <base> tarball + apply-all.sh` instead of borrowing a
git worktree at the tip).  Both matter the moment you build by hand from `main` there — the documented fallback
builds a stale tree *and* runs a stale script.  Refresh them when you touch the box:

```bash
git -C ~/llama-cpp-rdna-boosts fetch origin && git -C ~/llama-cpp-rdna-boosts checkout main \
  && git -C ~/llama-cpp-rdna-boosts reset --hard origin/main
git -C ~/llama.cpp fetch origin rdna-boosts      # so build-containers.sh can borrow the tip's worktree
# and the watcher/validator are COPIES in ~/bin: refresh them from the checkout too
install -m 0755 ~/llama-cpp-rdna-boosts/scripts/container-watch.sh ~/bin/rdna-container-watch.sh
install -m 0755 ~/llama-cpp-rdna-boosts/scripts/validate-gpu.sh ~/bin/rdna-validate-gpu.sh
```

That last line is not optional bookkeeping: `~/bin/rdna-container-watch.sh` and `~/bin/rdna-validate-gpu.sh`
are installed **copies**, so a change to the repo scripts reaches the worker only when it is re-installed.  The
r354-r358 outage was exactly this staleness (a 2026-11-06 watcher copy that pinned the retired ROCm 10.1, GitHub
issue #364); the watcher no longer defaults the line set, so the class is gone, but re-install both whenever
the scripts move.

**Failure handling (r138, 2026-10-25).**  Three things the unattended path must get right:

* **A tag is never retried forever.**  The watcher records the attempt count in
  `~/.cache/rdna-containers/failed-<tag>` and stops retrying after `MAX_ATTEMPTS`
  (default **3**), logging `ERROR: <tag> has failed N times; not retrying`.  Without
  this, cron every 10 minutes re-runs a 10-40 minute build indefinitely while a release
  stays broken, pinning the worker.  A successful build deletes the counter; to revive a
  given-up tag, remove the `failed-<tag>` file (or use `FORCE_TAG`).  A *new* tag is
  always attempted.
* **A failed tag export aborts instead of building.**  The tag is resolved to its commit and
exported with `git archive`; a missing/unresolvable tag or a failed export aborts before
anything runs.  Unchecked, a stale tree could be built and published under the **new** tag —
a wrong image, silently.
* **Build logs are bounded.**  `KEEP_LOGS` (default **10**, one log is ~8 MB) prunes
  `build-*.log` after a successful build, so `~/.cache/rdna-containers` does not grow
  without bound (it had reached 67 logs / 768 MB).
* **A failure is FILED, not just logged (r364-lineage, 2026-11-25).**  Everything above was correct and the
  release images still went missing for five releases, because the only trace was the worker's own
  `watch.log`: cron repeated `ERROR: … has failed 3 times; not retrying` every ten minutes for a day and a
  **reporter** found it.  The watcher now opens ONE GitHub issue per tag
  (`Release container images not published: <tag>`) on the first failure, comments only on a **state
  change** (a retry that fails again is not news; the walk from attempt 1 to `MAX_ATTEMPTS` plus the park
  is 4 notifications, then silence), and comments + **closes** it on the next successful build.  The body
  carries the host, the attempt count, the log path and the tail of the log, so the issue is diagnosable
  without shell access to the worker.  `NOTIFY=0` (log only) and `NOTIFY_REPO=<owner/repo>` (default:
  derived from `gh repo view` in the checkout) are the knobs; a missing `gh` or a failed API call is a
  `WARNING`, never a build failure.  **Superseded failures are not filed, and a deleted issue is not
  re-filed (2026-12-15):** `fail()` re-fetches tags and, if a newer release tag exists, logs the failure
  without opening/commenting an issue (an abandoned tag is superseded, not a separate alarm); the issue
  number is stored in `issue-<tag>` so deleting an issue makes the next comment warn instead of silently
  creating a fresh one.
* **Pushes are BOUNDED and RETRIED, and the whole tag run has a backstop timeout (2026-12-15, r535-r540).**
  A degraded network path from the worker to GitHub's registry edge (`140.82.113/114.x`; measured on
  `radiance` 2026-12-15: 24-26 % TCP retransmits with `cwnd:2` on the push sockets, 37-50 % ICMP loss while
  the gateway and `1.1.1.1` were clean, `mtr` loss in the transit hops) left `podman push` stalled on a
  30 GB image for 30 min - 3 h per attempt; r535-r540 all failed at push and the worker was pinned for the
  day (`use of closed network connection`, a push lost to reboot, one SIGKILLed, one still stalled at
  20 min).  `build-containers.sh` now runs every push under `CONTAINER_PUSH_TIMEOUT` (default 900 s),
  retries it `CONTAINER_PUSH_ATTEMPTS` times (default 2) with `CONTAINER_PUSH_RETRY_DELAY` (default 30 s),
  and pins podman's internal `--retry 1` so the loop owns the timeout and logs a clear
  timeout/failure line.  The watcher bounds the whole tag run with `BUILD_TIMEOUT` (default 14400 s = 4 h)
  as a last-resort guard around the tag's own script.  **A fix to these scripts only reaches tags that
  already carry it**: the r540 tag predates them, so a manual retry of r540 should run
  `build-containers.sh --push --prune --force` from `main` (then `--verify-only`, and update the worker's
  `last-built`/issue state).  **On a lossy path, BBR is the escape hatch (2026-12-15):** with cubic the same
  push collapsed to ~0.5-1.7 MB/s; `modprobe tcp_bbr` plus
  `sysctl -w net.ipv4.tcp_congestion_control=bbr` raised it to ~26 MB/s and completed the r540 backfill
  (~4 min).  Restore `cubic` after the transfer.  A backfill of an older release must push **only** its
  `-<release>` tags and must not re-push the moving/fork-point tags over the current release.
To build a release immediately instead of waiting for cron:

```bash
FORCE_TAG=v15-6050b467c-r138 ~/bin/rdna-container-watch.sh
```

The primary box can keep using `scripts/build-containers.sh` directly for a manual or
smoke build; the watcher is only the unattended path.

**A slow image build is not a wedged one, and host `ss` cannot tell you (r408, 2026-12-02).**  The python-tooling
`RUN` (`pip install -r requirements.txt`) pulls a 190 MB `torch` wheel, and on a slow path it can sit at one log line
for half an hour.  On 2026-12-25 (r642) a `files.pythonhosted.org` read timeout killed that RUN after 136m51s of
image build, discarding a fully compiled image; the RUN now gives pip `--retries 10 --timeout 120` inside a bounded
4-attempt outer retry loop.  The build container has its **own network namespace**, so `ss -tnp` on the worker shows no socket
for the `pip` PID and the build looks stalled; sample the build process's own counters instead:

```bash
p=$(pgrep -f 'pip install --break-system' | head -1)
awk 'NR>2 {gsub(":","",$1); print $1, $2}' /proc/$p/net/dev   # rx bytes, sample twice ~15 s apart
ls -l --time-style=+%H:%M ~/.cache/rdna-containers/build-<tag>.log
```

A moving rx counter means it is downloading (0.7 MB/s was enough to fit a 190 MB wheel plus a layer commit into
~30 minutes); a frozen one, with a frozen log mtime, is the real wedge -- kill the tree by PID and re-run the watcher
with `FORCE_TAG=<tag>`.  Killing a progressing build costs its whole download again.

**A re-pointed release tag must not wedge the watcher (r166, 2026-10-28).**  The release flow tags,
then lands a trailing record commit and moves the tag onto it, so a tag can legitimately be re-pointed
after the watcher has already fetched it.  The fetch is therefore `git fetch --tags --force`, and its
failure is logged.  Before that, a plain `--tags` fetch refused the moved tag (`! [rejected] … (would
clobber existing tag)`), exited 1, and under the script's `set -e` killed the watcher on that line with
**no log output at all** — r166 sat unbuilt through 40 minutes of silent one-second cron runs while the
log's last line was the previous release.  If a worker ever goes quiet, run
`git -C <repo> fetch --tags --force origin` by hand and read its exit status before suspecting podman.
