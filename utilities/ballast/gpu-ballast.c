#define _GNU_SOURCE
#include <errno.h>
#include <hip/hip_runtime.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* gpu-ballast -- the GPU counterpart of ballast.c: allocate, touch and hold VRAM on one HIP device
 * until SIGINT/SIGTERM.  Run it OUTSIDE the workload so llama.cpp sees less free VRAM and plans its
 * placement for a smaller card.
 *
 *   ./gpu-ballast <GiB>             -- hold (fractional) GiB on device 0
 *   ./gpu-ballast 16                -- hold 16 GiB
 *   ./gpu-ballast --leave-free 16   -- reserve whatever is needed to leave exactly 16 GiB free
 *   HIP_VISIBLE_DEVICES=1 ./gpu-ballast 16   -- select the card (use the HIP pin, never trust enum order)
 *   ./gpu-ballast -d 1 16           -- explicit HIP device index within the visible set
 *
 * Build: gcc -O2 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -o gpu-ballast gpu-ballast.c -lamdhip64
 */

#define GIB 1073741824.0
#define DEFAULT_CHUNK_BYTES (256ULL << 20)
#define MIN_CHUNK_BYTES     (16ULL << 20)
#define EVICT_SLACK         (64ULL << 20)

static volatile sig_atomic_t g_stop = 0;

static void on_signal(int sig) {
    (void) sig;
    g_stop = 1;
}

struct chunk {
    void  * ptr;
    size_t  bytes;
};

static void die_hip(hipError_t e, const char * what) {
    fprintf(stderr, "gpu-ballast: %s failed: %s\n", what, hipGetErrorString(e));
    exit(1);
}

static double gib_of(size_t n) { return (double) n / GIB; }

static void free_all(struct chunk * chunks, size_t n_chunks) {
    for (size_t i = 0; i < n_chunks; i++) {
        if (chunks[i].ptr) {
            hipError_t e = hipFree(chunks[i].ptr);
            if (e != hipSuccess) {
                fprintf(stderr, "gpu-ballast: hipFree failed: %s\n", hipGetErrorString(e));
            }
            chunks[i].ptr = NULL;
        }
    }
}

int main(int argc, char ** argv) {
    int device = 0;
    int leave_free_mode = 0;
    double gib = -1.0;
    double leave_free_gib = 0.0;

    for (int i = 1; i < argc; i++) {
        if ((strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--device") == 0) && i + 1 < argc) {
            device = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--leave-free") == 0 && i + 1 < argc) {
            leave_free_mode = 1;
            leave_free_gib = atof(argv[++i]);
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            fprintf(stderr,
                    "usage: %s [-d N] <GiB>            hold GiB of VRAM (fractional)\n"
                    "       %s [-d N] --leave-free <GiB>  reserve so that <GiB> stays free\n",
                    argv[0], argv[0]);
            return 0;
        } else if (gib < 0.0) {
            gib = atof(argv[i]);
        } else {
            fprintf(stderr, "gpu-ballast: unexpected argument '%s'\n", argv[i]);
            return 2;
        }
    }

    if (!leave_free_mode && gib < 0.0) {
        fprintf(stderr, "gpu-ballast: specify the GiB to hold (or --leave-free <GiB>)\n");
        return 2;
    }
    if (!leave_free_mode && gib <= 0.0) {
        fprintf(stderr, "gpu-ballast: amount must be > 0 GiB\n");
        return 2;
    }
    if (leave_free_mode && leave_free_gib < 0.0) {
        fprintf(stderr, "gpu-ballast: --leave-free amount must be >= 0 GiB\n");
        return 2;
    }

    int ndev = 0;
    hipError_t e = hipGetDeviceCount(&ndev);
    if (e != hipSuccess) die_hip(e, "hipGetDeviceCount");
    if (ndev <= 0) {
        fprintf(stderr, "gpu-ballast: no HIP devices visible\n");
        return 1;
    }
    if (device < 0 || device >= ndev) {
        fprintf(stderr, "gpu-ballast: device %d out of range (visible devices: %d)\n", device, ndev);
        return 2;
    }
    e = hipSetDevice(device);
    if (e != hipSuccess) die_hip(e, "hipSetDevice");

    /* Warm up the HIP runtime's own device-side allocations (context, memset workspace) before reading
     * free VRAM, otherwise the first allocation appears to cost ~140 MiB more than it holds and
     * --leave-free lands below its target. */
    {
        void * warm = NULL;
        if (hipMalloc(&warm, MIN_CHUNK_BYTES) == hipSuccess) {
            hipMemset(warm, 0, MIN_CHUNK_BYTES);
            hipDeviceSynchronize();
            hipFree(warm);
        }
    }

    size_t free_before = 0, total = 0;
    e = hipMemGetInfo(&free_before, &total);
    if (e != hipSuccess) die_hip(e, "hipMemGetInfo");

    size_t want = 0;
    if (leave_free_mode) {
        size_t target_free = (size_t) (leave_free_gib * GIB);
        if (target_free >= total) {
            fprintf(stderr,
                    "gpu-ballast: leave-free %.2f GiB >= total VRAM %.2f GiB; nothing to do\n",
                    leave_free_gib, gib_of(total));
            return 1;
        }
        want = free_before > target_free ? free_before - target_free : 0;
    } else {
        want = (size_t) (gib * GIB);
    }

    if (want == 0) {
        printf("gpu-ballast: device %d already at/below target (free %.2f GiB of %.2f GiB); holding nothing\n",
               device, gib_of(free_before), gib_of(total));
        fflush(stdout);
    } else {
        printf("gpu-ballast: device %d: total %.2f GiB, free %.2f GiB; reserving %.2f GiB\n",
               device, gib_of(total), gib_of(free_before), gib_of(want));
        fflush(stdout);
    }

    size_t cap = want / MIN_CHUNK_BYTES + 4;
    struct chunk * chunks = calloc(cap, sizeof(*chunks));
    if (!chunks) { perror("calloc"); return 1; }
    size_t n_chunks = 0;
    size_t got = 0;
    size_t chunk_cap = DEFAULT_CHUNK_BYTES;

    while (got < want) {
        size_t remain = want - got;
        size_t n = remain < chunk_cap ? remain : chunk_cap;
        void * ptr = NULL;
        e = hipMalloc(&ptr, n);
        if (e != hipSuccess) {
            if (chunk_cap > MIN_CHUNK_BYTES) {
                chunk_cap /= 2;
                if (chunk_cap < MIN_CHUNK_BYTES) chunk_cap = MIN_CHUNK_BYTES;
                continue;
            }
            /* Could not allocate the remainder; report how far we got. */
            break;
        }
        e = hipMemset(ptr, 0, n);
        if (e != hipSuccess) {
            hipFree(ptr);
            die_hip(e, "hipMemset");
        }
        if (n_chunks == cap) {
            cap *= 2;
            struct chunk * nc = realloc(chunks, cap * sizeof(*chunks));
            if (!nc) { perror("realloc"); hipFree(ptr); free_all(chunks, n_chunks); return 1; }
            chunks = nc;
        }
        chunks[n_chunks].ptr = ptr;
        chunks[n_chunks].bytes = n;
        n_chunks++;
        got += n;
        if (got >= want) break;
    }
    if (got > 0) {
        e = hipDeviceSynchronize();
        if (e != hipSuccess) { free_all(chunks, n_chunks); die_hip(e, "hipDeviceSynchronize"); }
    }

    if (got < want) {
        fprintf(stderr,
                "gpu-ballast: allocated only %.2f GiB of %.2f GiB requested; releasing and exiting\n",
                gib_of(got), gib_of(want));
        free_all(chunks, n_chunks);
        return 1;
    }

    size_t free_after = 0, total_after = 0;
    e = hipMemGetInfo(&free_after, &total_after);
    if (e != hipSuccess) { free_all(chunks, n_chunks); die_hip(e, "hipMemGetInfo"); }
    printf("gpu-ballast: held %.2f GiB in %zu chunk(s); free now %.2f / %.2f GiB\n",
           gib_of(got), n_chunks, gib_of(free_after), gib_of(total_after));
    fflush(stdout);

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    /* amdgpu may evict device allocations to system RAM under pressure.  Watch the free counter and
     * re-touch our chunks if it moves away from the post-reservation baseline, matching what the host
     * ballast gets for free from mlock. */
    size_t baseline_free = free_after;
    int tick = 0;
    while (!g_stop) {
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 100 * 1000 * 1000 };
        nanosleep(&ts, NULL);
        if (g_stop) break;
        if (++tick < 10) continue;
        tick = 0;

        size_t f = 0, t = 0;
        if (hipMemGetInfo(&f, &t) != hipSuccess) continue;
        if (f > baseline_free + EVICT_SLACK) {
            size_t evicted = f - baseline_free;
            printf("gpu-ballast: free rose by %.2f GiB (possible eviction); re-touching\n",
                   gib_of(evicted));
            fflush(stdout);
            for (size_t i = 0; i < n_chunks; i++) {
                hipMemset(chunks[i].ptr, 0, chunks[i].bytes);
            }
            hipDeviceSynchronize();
            if (hipMemGetInfo(&f, &t) == hipSuccess) baseline_free = f;
        }
    }

    printf("gpu-ballast: stopping, releasing %.2f GiB\n", gib_of(got));
    fflush(stdout);
    free_all(chunks, n_chunks);
    free(chunks);
    return 0;
}
