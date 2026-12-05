// gpu-burn -- hold ONE GPU's compute engine busy for N seconds, then exit.
//
// Why this exists: `host-memory-unification` PROGRESS.md 261205.004/.007 localised the staged-window decode
// penalty to a per-dispatch ~65 us stall that only appears while the decode-side SDMA stage stream is running,
// and the public record (amd-gfx, Jul 2025: "sdma5.2: avoid latencies caused by the powergating workaround")
// measures an SMU round trip in the GFXOFF power domain -- shared by GFX and SDMA -- at **mean 64 us,
// stdev 60** (against 9 us once GFXOFF is held off).  The hypothesis this tool tests is that the process
// enters a gated state during the loader's SDMA transfers and carries it into decode.  Holding the compute
// engine busy during the LOAD is the cheapest way to ask.
//
// It is deliberately a FLOP spinner, not a memory mover: it must not add PCIe or VRAM traffic to the very
// load being measured, only keep the engine (and therefore the power domain) awake.
//
//   hipcc -O2 --offload-arch=gfx1201 gpu-burn.cpp -o gpu-burn
//   HIP_VISIBLE_DEVICES=0 ./gpu-burn 15        # ~15 s, then exits
//
// Exit code 0 on success.  Prints the launch count and the measured wall time so an arm can prove it ran.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>

__global__ void spin(float * sink, long iters) {
    float a = (float) threadIdx.x * 1e-6f + 1.0f;
    for (long i = 0; i < iters; ++i) {
        a = fmaf(a, 1.0000001f, 1e-7f);
    }
    if (a == 1234.5678f) {          // never true; keeps the loop from being folded away
        sink[0] = a;
    }
}

int main(int argc, char ** argv) {
    const double secs = argc > 1 ? atof(argv[1]) : 10.0;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { fprintf(stderr, "no HIP device\n"); return 1; }
    hipDeviceProp_t prop{};
    hipGetDeviceProperties(&prop, dev);

    float * sink = nullptr;
    if (hipMalloc(&sink, sizeof(float)) != hipSuccess) { fprintf(stderr, "hipMalloc failed\n"); return 1; }

    // ~0.5 ms per launch at 256 blocks x 1024 threads; tuned up front so the loop below measures itself.
    const long iters = 200000;
    const int  blocks = 256, threads = 1024;

    const auto t0 = std::chrono::steady_clock::now();
    long launches = 0;
    for (;;) {
        spin<<<blocks, threads>>>(sink, iters);
        if (hipDeviceSynchronize() != hipSuccess) { fprintf(stderr, "kernel failed\n"); return 1; }
        ++launches;
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= secs) break;
    }
    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("gpu-burn: %s (%s), %.2f s, %ld launches\n", prop.name, prop.gcnArchName, el, launches);
    hipFree(sink);
    return 0;
}
