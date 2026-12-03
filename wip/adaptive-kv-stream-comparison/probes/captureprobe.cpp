// captureprobe -- is the overlapped KV stage's fill sequence legal INSIDE a HIP graph capture?
//
// WHY THIS PROBE EXISTS (DESIGN-overlapped-kv.md §2.3, item 1 of S2's owed list)
//   The stage protocol (§2.2) is, per KV layer j (s = j % N_SLOTS):
//
//      1. hipStreamWaitEvent(compute, ready[s])            // the fill for j is complete
//      2. launch the attention kernel (reads slot s)
//      3. hipEventRecord(consumed[s], compute)             // j has read the slot
//      jn = j+1
//      4. hipStreamWaitEvent(copy, consumed[jn % N_SLOTS]) // that slot's previous reader is done
//         hipMemcpyAsync(slot, mirror, ..., H2D, copy)    // fill for jn
//         hipEventRecord(ready[jn % N_SLOTS], copy)
//
//   This build has GGML_CUDA_GRAPHS=ON and the capture wraps the WHOLE graph compute, so decode --
//   the only shape that is captured -- would execute that sequence inside a capture.  If it is legal,
//   the fills are baked into the graph and replay costs no per-step host work.  If it is not, the
//   windowed KV must decline capture (one WARN) and pay whatever the lost replay costs.
//
//   The question is NOT "can a copy be captured".  It is whether a stream OTHER than the capturing one
//   may JOIN the capture (ROCm is strict here: a stream is joined only by waiting on an event RECORDED
//   inside the capture, and a stream with unjoined work fails hipStreamEndCapture with
//   "capturing stream has unjoined work"), and whether the capturing stream may WAIT on an event
//   recorded before the capture began (the first captured step's ready[]).
//
// VARIANTS (each in its own process: a poisoned capture state cannot leak)
//   A  the protocol as written (§2.2): the copy stream waits on consumed[next slot]
//   B  A + a FORK event: one event recorded on the capturing stream at layer 0, waited on once by the
//      copy stream, so the copy stream joins the capture; the per-fill wait on consumed[next] is then
//      kept only when that event is recorded in this capture
//   C  no fork event: the copy stream waits on consumed[THIS slot] (just recorded in-capture -- a
//      stronger fence, one layer of slack instead of two) before filling the next slot
//
// WHAT IT PRINTS, ONE LINE PER VARIANT
//   CAPTURE-OK / CAPTURE-FAIL(reason)   capture + instantiate
//   REPLAY-OK / REPLAY-FAIL(reason)     the graph replays
//   DATA-OK / DATA-BAD                  did every replay deliver the mirror's bytes
//
// Build:
//   hipcc --offload-arch=gfx1201 -O3 -o captureprobe captureprobe.cpp
// Run:
//   HIP_VISIBLE_DEVICES=0 ./captureprobe
//
// It changes nothing in the tree and is not part of any gate.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

static const int N_LAYERS   = 8;             // "KV layers" in the capture
static const int N_SLOTS    = 2;
static const size_t ROW_BYTES = 1u << 20;    // 1 MiB per "layer lead" -- the copy is real, not a stub

// A small "attention" kernel: it READS the slot the fill targets, so a wrong ordering is a wrong byte,
// and it is long enough that the copy has something to overlap with.
__global__ void burn(const float * __restrict__ in, float * __restrict__ out, const int n, const int iters) {
    float acc = 0.0f;
    for (int it = 0; it < iters; ++it) {
        for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
            acc += in[i];
        }
    }
    if (acc == 1.2345e-33f) {
        out[0] = acc;
    }
}

static bool run_variant(const char variant) {
    hipStream_t compute, copy;
    if (hipStreamCreate(&compute) != hipSuccess || hipStreamCreate(&copy) != hipSuccess) {
        printf("  stream create failed\n");
        return false;
    }

    // A page-aligned THP-ish host mirror, pinned and device-visible: the design's D2 shape.
    const size_t mirror_bytes = (size_t) N_LAYERS * ROW_BYTES;
    void * mirror = mmap(nullptr, mirror_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (mirror == MAP_FAILED) { printf("  mmap failed\n"); return false; }
    for (size_t i = 0; i < mirror_bytes; ++i) {
        ((unsigned char *) mirror)[i] = (unsigned char) (0x10 + (i / ROW_BYTES) % 0xE0);
    }
    madvise(mirror, mirror_bytes, MADV_HUGEPAGE);
    if (hipHostRegister(mirror, mirror_bytes, hipHostRegisterPortable | hipHostRegisterMapped) != hipSuccess) {
        printf("  hipHostRegister failed: %s\n", hipGetErrorString(hipGetLastError()));
        return false;
    }
    void * mirror_dev = nullptr;
    if (hipHostGetDevicePointer(&mirror_dev, mirror, 0) != hipSuccess) {
        printf("  hipHostGetDevicePointer failed\n");
        return false;
    }

    const size_t slot_bytes = (size_t) N_LAYERS * ROW_BYTES;   // one slot holds every layer's lead
    char * slot_dev = nullptr;
    if (hipMalloc((void **) &slot_dev, N_SLOTS * slot_bytes) != hipSuccess) {
        printf("  hipMalloc failed\n");
        return false;
    }
    float * out_dev = nullptr;
    if (hipMalloc((void **) &out_dev, 4096) != hipSuccess) { return false; }
    // pre-fill the ring so a MISSED fill is a wrong byte, not an uninitialised one
    if (hipMemset(slot_dev, 0x7f, N_SLOTS * slot_bytes) != hipSuccess) { return false; }
    if (hipStreamSynchronize(copy) != hipSuccess) { return false; }

    hipEvent_t ready[N_SLOTS], consumed[N_SLOTS], fork_ev, join_ev;
    for (int s = 0; s < N_SLOTS; ++s) {
        if (hipEventCreateWithFlags(&ready[s],    hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&consumed[s], hipEventDisableTiming) != hipSuccess) {
            printf("  hipEventCreateWithFlags failed\n");
            return false;
        }
    }
    if (hipEventCreateWithFlags(&fork_ev, hipEventDisableTiming) != hipSuccess) { return false; }
    if (hipEventCreateWithFlags(&join_ev, hipEventDisableTiming) != hipSuccess) { return false; }

    // Variant H: the FIRST captured step's case -- ready[] was recorded by the previous step, OUTSIDE the
    // capture, so the capture's first wait refers to an event recorded before it began.
    if (variant == 'H') {
        for (int s = 0; s < N_SLOTS; ++s) {
            if (hipMemcpyAsync(slot_dev + s*slot_bytes, (const char *) mirror_dev, ROW_BYTES,
                               hipMemcpyHostToDevice, copy) != hipSuccess ||
                hipEventRecord(ready[s], copy) != hipSuccess) {
                printf("  pre-record failed\n");
                return false;
            }
        }
        if (hipStreamSynchronize(copy) != hipSuccess) { return false; }
    }

    // ---- capture the stage sequence --------------------------------------------------------------
    hipError_t e = hipStreamBeginCapture(compute, hipStreamCaptureModeRelaxed);
    if (e != hipSuccess) {
        printf("  CAPTURE-FAIL: hipStreamBeginCapture -> %s\n", hipGetErrorString(e));
        return false;
    }

    bool joined = false;
    for (int j = 0; j < N_LAYERS; ++j) {
        const int s  = j % N_SLOTS;
        const int jn = (j + 1) % N_LAYERS;
        const int sn = jn % N_SLOTS;

        // 1. the compute stream waits for this slot's fill.  ready[s] may never have been recorded
        //    (the first captured step, layer 0) -- that wait is a no-op and the layer is exposed once.
        if (hipStreamWaitEvent(compute, ready[s], 0) != hipSuccess) {
            printf("  CAPTURE-FAIL: step 1 (wait ready[%d]) -> %s\n", s, hipGetErrorString(hipGetLastError()));
            (void) hipStreamEndCapture(compute, nullptr);
            return false;
        }
        // 2. the attention kernel reads the slot
        hipLaunchKernelGGL(burn, dim3(16), dim3(128), 0, compute,
                           (const float *) (slot_dev + s*slot_bytes), out_dev, (int) (slot_bytes/4), 64);
        if (hipGetLastError() != hipSuccess) {
            printf("  CAPTURE-FAIL: step 2 (kernel) -> %s\n", hipGetErrorString(hipGetLastError()));
            (void) hipStreamEndCapture(compute, nullptr);
            return false;
        }
        // 3. the slot has been read
        if (hipEventRecord(consumed[s], compute) != hipSuccess) {
            printf("  CAPTURE-FAIL: step 3 (record consumed[%d])\n", s);
            (void) hipStreamEndCapture(compute, nullptr);
            return false;
        }

        if ((variant == 'B' || variant == 'D' || variant == 'E') && !joined) {
            // the FORK: an event recorded on the capturing stream, waited on once by the copy stream,
            // is what JOINS the second stream to the capture.
            if (hipEventRecord(fork_ev, compute) != hipSuccess ||
                hipStreamWaitEvent(copy, fork_ev, 0) != hipSuccess) {
                printf("  CAPTURE-FAIL: fork event -> %s\n", hipGetErrorString(hipGetLastError()));
                (void) hipStreamEndCapture(compute, nullptr);
                return false;
            }
            joined = true;
        }

        // 4. the fence the fill waits on
        hipEvent_t fence = nullptr;
        if (variant == 'C' || variant == 'E' || variant == 'F') {
            fence = consumed[s];              // just recorded in this capture: always in-capture
        } else if (variant == 'B' || variant == 'D') {
            fence = (j >= N_SLOTS - 1) ? consumed[sn] : nullptr;   // recorded in this capture from j >= 1
        } else {
            fence = consumed[sn];             // A: as the design writes it (unrecorded at j = 0)
        }
        if (fence != nullptr && hipStreamWaitEvent(copy, fence, 0) != hipSuccess) {
            printf("  CAPTURE-FAIL: step 4 (copy waits its fence) -> %s\n", hipGetErrorString(hipGetLastError()));
            (void) hipStreamEndCapture(compute, nullptr);
            return false;
        }
        // one slot holds EVERY layer's lead; layer jn's bytes land at jn's own offset in it (this is the
        // property the kernel relies on: the stage is laid out with the tensor's own strides)
        if (hipMemcpyAsync(slot_dev + sn*slot_bytes + (size_t) jn*ROW_BYTES,
                           (const char *) mirror_dev + jn*ROW_BYTES, ROW_BYTES,
                           hipMemcpyHostToDevice, copy) != hipSuccess) {
            printf("  CAPTURE-FAIL: step 4 (memcpyAsync H2D from the pinned mirror on the copy stream) -> %s\n",
                   hipGetErrorString(hipGetLastError()));
            (void) hipStreamEndCapture(compute, nullptr);
            return false;
        }
        if (hipEventRecord(ready[sn], copy) != hipSuccess) {
            printf("  CAPTURE-FAIL: step 4 (record ready[%d])\n", sn);
            (void) hipStreamEndCapture(compute, nullptr);
            return false;
        }
    }

    if (variant == 'D' || variant == 'E' || variant == 'F' || variant == 'G' || variant == 'H') {
        // CLOSE the fork: the capturing stream waits on an event recorded on the copy stream.  Without
        // this the last fill (the wrap, whose reader is the NEXT step) leaves the fork open and ROCm
        // refuses the capture with "capturing stream has unjoined work".
        if (hipEventRecord(join_ev, copy) != hipSuccess ||
            hipStreamWaitEvent(compute, join_ev, 0) != hipSuccess) {
            printf("  CAPTURE-FAIL: fork close -> %s\n", hipGetErrorString(hipGetLastError()));
            (void) hipStreamEndCapture(compute, nullptr);
            return false;
        }
    }

    hipGraph_t g = nullptr;
    e = hipStreamEndCapture(compute, &g);
    if (e != hipSuccess || g == nullptr) {
        printf("  CAPTURE-FAIL: hipStreamEndCapture -> %s\n", hipGetErrorString(e));
        (void) hipGetLastError();
        return false;
    }
    hipGraphExec_t ge = nullptr;
    e = hipGraphInstantiate(&ge, g, nullptr, nullptr, 0);
    if (e != hipSuccess) {
        printf("  CAPTURE-FAIL: hipGraphInstantiate -> %s\n", hipGetErrorString(e));
        return false;
    }
    printf("  CAPTURE-OK (nodes accepted, second stream joined)\n");

    // ---- replay, and check the bytes ------------------------------------------------------------
    if (hipMemsetAsync(slot_dev, 0x7f, N_SLOTS * slot_bytes, compute) != hipSuccess) { return false; }
    if (hipStreamSynchronize(compute) != hipSuccess) { return false; }

    const int n_replays = 20;
    for (int r = 0; r < n_replays; ++r) {
        e = hipGraphLaunch(ge, compute);
        if (e != hipSuccess) {
            printf("  REPLAY-FAIL: hipGraphLaunch -> %s\n", hipGetErrorString(e));
            (void) hipGetLastError();
            return false;
        }
    }
    if (hipStreamSynchronize(compute) != hipSuccess) {
        printf("  REPLAY-FAIL: sync -> %s\n", hipGetErrorString(hipGetLastError()));
        return false;
    }
    printf("  REPLAY-OK (%d launches)\n", n_replays);

    // The LAST fill of each slot must equal the mirror's bytes for that layer.
    char * host = (char *) malloc(N_SLOTS * slot_bytes);
    if (hipMemcpy(host, slot_dev, N_SLOTS * slot_bytes, hipMemcpyDeviceToHost) != hipSuccess) { return false; }
    int bad = 0;
    for (int l = 0; l < N_LAYERS; ++l) {
        const int s = l % N_SLOTS;
        bool last = true;
        for (int l2 = l + N_SLOTS; l2 < N_LAYERS; l2 += N_SLOTS) { last = false; }
        if (!last) { continue; }
        const unsigned char want = (unsigned char) (0x10 + l % 0xE0);
        const unsigned char got  = (unsigned char) host[s*slot_bytes + (size_t) l*ROW_BYTES];
        if (got != want) {
            ++bad;
            if (bad < 4) { printf("  slot %d layer %d: got 0x%02x want 0x%02x\n", s, l, got, want); }
        }
    }
    printf("  %s\n", bad == 0 ? "DATA-OK" : "DATA-BAD");

    free(host);
    (void) hipGraphExecDestroy(ge);
    (void) hipGraphDestroy(g);
    (void) hipHostUnregister(mirror);
    munmap(mirror, mirror_bytes);
    hipStreamDestroy(compute);
    hipStreamDestroy(copy);
    return bad == 0;
}

int main() {
    const char variants[] = { 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H' };
    const char * names[] = {
        "A  §2.2 as written (copy waits on consumed[next slot])",
        "B  A + a FORK event on the capturing stream (joins the copy stream)",
        "C  copy waits on consumed[this slot] (always in-capture)",
        "D  B + an explicit JOIN event that CLOSES the fork before EndCapture",
        "E  D with the C fence (consumed[this slot])",
        "F  C + the end JOIN only (no explicit open fork event)",
        "G  A (the design as written) + the end JOIN",
        "H  G, with ready[] recorded BEFORE the capture (the first captured step)",
    };
    int pass = 0;
    for (int i = 0; i < 8; ++i) {
        printf("== variant %s\n", names[i]);
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) {
            // the child never inherits HIP state: the parent has not touched the runtime
            const bool ok = run_variant(variants[i]);
            fflush(stdout);          // _exit() does not flush stdio
            _exit(ok ? 0 : 1);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        const bool ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
        if (ok) { ++pass; }
        printf("  -> %s\n\n", ok ? "PASS" : "FAIL");
    }
    printf("%d of 8 variants capturable\n", pass);
    return pass > 0 ? 0 : 2;
}
