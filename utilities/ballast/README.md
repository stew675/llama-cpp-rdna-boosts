# ballast — temporarily hold host RAM or GPU VRAM to emulate a smaller box or card

Two small, single-file tools that make llama.cpp plan for less memory than the machine really has. **Nothing
here is part of the delivery set** in `patches/`, nothing here is applied by `scripts/apply-all.sh`, and nothing
here is covered by a release gate. Both tools hold memory only while they run, release it on exit, and change
no persistent state.

| tool | what it does |
|---|---|
| `ballast.c` | allocates and `mlock`s a chosen amount of anonymous host RAM, then sleeps until killed |
| `gpu-ballast.c` | allocates and touches VRAM on one HIP device, holds it until SIGINT/SIGTERM, and re-touches it if the driver evicts it |

They were the memory-control half of the archived 56 GiB rig (`archive/work/bench-56gb/`), and are still used by
`scripts/gate-host-read-transport.sh --with-starve`.

## Build

```sh
cd utilities/ballast
gcc -O2 -o ballast ballast.c
gcc -O2 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -o gpu-ballast gpu-ballast.c -lamdhip64
```

Both binaries are ignored by git; do not commit them. If hip/hip_runtime.h is not under `/opt/rocm/include` on
your box, point `-I` at the include directory of the ROCm install that owns `libamdhip64.so` (for example
`/opt/rocm-10.2.0-gfx120X/include`) and make sure the matching library directory is visible at run time.

## Host ballast (`ballast`)

```sh
./ballast 31          # lock ~31 GiB, then sleep
./ballast 32.4        # fractional GiB is allowed
kill %1               # release it
```

* The argument is GiB and may be fractional: a whole-GiB step moves `MemAvailable` by ~1 GiB, too coarse for
  matching a small box exactly. On the 93 GiB field host, **31 GiB** puts `MemAvailable` at about 57.3 GiB
  (a 59 GiB box) and **32.4 GiB** puts it at about 57.2 GiB; pick the value that lands your host on the
  target `MemAvailable` and check `/proc/meminfo` with it running.
* It uses `mmap(MAP_PRIVATE|MAP_ANONYMOUS)` + `memset` + `mlock`, so the pages are resident and cannot be
  reclaimed as page cache or swapped. Without the `mlock` the emulation is not a pinned-byte emulation.
* **Run it outside the memory scope you are emulating.** A `MemoryMax=56G` cgroup limits the processes inside
  it; a ballast started inside that scope would spend the scope's 56 GiB instead of moving the host's
  `MemAvailable` for a process outside it. Start the ballast as an ordinary host process (or in a separate
  scope with no memory limit) and start the workload in its own scope. The same rule applies to any process
  sharing the target cgroup.
* **Privileges:** `mlock` is bounded by `RLIMIT_MEMLOCK` (and `CAP_IPC_LOCK`). If `mlock` fails with `EPERM` or
  `ENOMEM`, raise the limit for the shell/process or run the ballast under a privileged/root context. `sudo`
  resets the environment, so any variables the process needs must be passed explicitly (`sudo env VAR=...`);
  this is the classic silent-default trap on this box. A systemd scope run with `systemd-run` also changes the
  environment and runs as root unless configured, so keep the ballast out of the workload's scope and verify
  `MemAvailable` after it starts.

## GPU ballast (`gpu-ballast`)

```sh
# hold 12 GiB on GPU 0
HIP_VISIBLE_DEVICES=0 ./gpu-ballast 12
# hold 0.375 GiB (384 MiB)
HIP_VISIBLE_DEVICES=0 ./gpu-ballast 0.375
# reserve whatever is needed to leave 16 GiB free on GPU 0
HIP_VISIBLE_DEVICES=0 ./gpu-ballast --leave-free 16
# select up to the N-th visible device rather than pinning HIP_VISIBLE_DEVICES
./gpu-ballast -d 1 12
```

* `-d N` / `--device N` selects the HIP device index within the visible set; prefer pinning the card with
  `HIP_VISIBLE_DEVICES` so device selection is explicit and unaffected by enumeration order. `-d N` is the
  index within that visible set, not a host PCI address.
* Fixed mode holds the requested (fractional) GiB. `--leave-free <GiB>` measures free VRAM after a small warm-
  up allocation and reserves just enough to leave that much free (it refuses if the target is already at or
  below that free level, or if it is at least the card's total VRAM).
* The tool allocates in chunks (256 MiB descending to 16 MiB if needed), touches every chunk with `hipMemset`,
  and prints the held/free figures. AMD's driver may evict device allocations under pressure; every second it
  samples `hipMemGetInfo` and re-touches all chunks when free VRAM rises by more than 64 MiB above the post-
  reservation baseline.
* **SIGINT/SIGTERM cleanup:** `SIGINT` and `SIGTERM` set a stop flag; the main loop exits, frees every chunk
  with `hipFree`, prints `stopping, releasing ...`, and returns 0. Let it exit normally rather than `SIGKILL`
  where possible, so cleanup happens. It has no stdin interaction; run it in the background and kill it when
  the measurement is done. Do not run it inside the same process/cgroup as the workload it is sizing; it is a
  separate holder so llama.cpp sees less free VRAM and plans for a smaller card.
* **Privileges:** no root is normally required for `gpu-ballast`, but the user must be in the GPU access group
  and the HIP runtime/library path must resolve. If you start it through `sudo` or a systemd scope, preserve
  `HIP_VISIBLE_DEVICES` explicitly (`sudo env HIP_VISIBLE_DEVICES=0 ...`), because `sudo` resets the
  environment. Like the host ballast, a GPU holder must be outside the workload's process/cgroup and is a
  memory-pressure control, not a tuning knob.
