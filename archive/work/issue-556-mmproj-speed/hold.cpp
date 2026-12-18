// Plain VRAM holder for archive/work/issue-556-mmproj-speed (the ballast half of the free-VRAM A/B).
// Allocates and writes <MiB> of VRAM on one HIP device, then sleeps 120 s holding it.
//
//   gcc -O2 -o /tmp/hold hold.cpp -I/opt/rocm/include -L/opt/rocm/lib -lamdhip64
//   HIP_VISIBLE_DEVICES=0 /tmp/hold 860 &
//
// Start it AFTER the server is healthy and BEFORE the request (that is the state the mmproj
// leaves: the slab/arena were sized without it, and the card has ~860 MiB less free).
// wip/bench-56gb/gpu-ballast is the maintained tool for this (fractional GiB, --leave-free,
// eviction re-touch); this file is the minimal version used for the first reproduction.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

int main(int argc, char ** argv) {
    size_t mb = argc > 1 ? (size_t) atoll(argv[1]) : 860;
    const bool no_memset = getenv("HOLD_NOMEMSET") != nullptr && atoi(getenv("HOLD_NOMEMSET")) != 0;
    const bool do_free   = getenv("HOLD_FREE")    != nullptr && atoi(getenv("HOLD_FREE"))    != 0;
    const int  delay_s   = getenv("HOLD_DELAY_S") != nullptr ? atoi(getenv("HOLD_DELAY_S")) : 0;
    size_t n  = mb * 1024ULL * 1024ULL;
    void * p  = nullptr;
    if (n > 0) {
        hipError_t e = hipMalloc(&p, n);
        if (e != hipSuccess) {
            printf("hipMalloc(%zu MiB) failed: %s\n", mb, hipGetErrorString(e));
            return 1;
        }
        if (!no_memset) {
            (void) hipMemset(p, 1, n);
        }
        (void) hipDeviceSynchronize();
    } else {
        (void) hipInit(0);   // initialise the runtime even with 0 bytes
    }
    printf("holding %zu MiB at %p%s%s\n", mb, p,
           no_memset ? " (no-memset)" : "", do_free ? " (will free)" : "");
    fflush(stdout);
    if (do_free && p != nullptr) {
        (void) hipFree(p);
        (void) hipDeviceSynchronize();
    }
    if (delay_s > 0) {
        sleep((unsigned) delay_s);
    }
    sleep(120);
    return 0;
}
