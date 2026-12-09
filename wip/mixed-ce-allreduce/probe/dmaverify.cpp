// wip/mixed-ce-allreduce/probe/dmaverify.cpp -- does a peer DMA between two BACKEND LIBRARIES carry the right
// bytes on THIS pair?  The cost probe (arpair) measures speed and never compares data; if the copy silently
// produced garbage at 13 GB/s, every "mixedce is 3x faster" conclusion would be worthless and a wrong
// all-reduce would look like a numerics quirk.
//
// Prints, per direction and size, the number of differing bytes.  WIP tooling, not part of the delivery.
//
// USAGE: HIP_VISIBLE_DEVICES=0,3 ./dmaverify DEV_A DEV_B

#include "ggml.h"
#include "ggml-backend.h"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static ggml_backend_dev_t dev_by_name(const char * name) {
    ggml_backend_dev_t d = ggml_backend_dev_by_name(name);
    if (d == nullptr) {
        fprintf(stderr, "no device '%s'\n", name);
        exit(1);
    }
    return d;
}

// resolve the runtime ordinal of a ggml device by its PCI bus id (a per-arch table position is not an ordinal)
static int ordinal_of(ggml_backend_dev_t dev) {
    ggml_backend_dev_props p;
    ggml_backend_dev_get_props(dev, &p);
    int n = 0;
    (void) hipGetDeviceCount(&n);
    for (int i = 0; i < n; i++) {
        hipDeviceProp_t dp;
        (void) hipGetDeviceProperties(&dp, i);
        char buf[64];
        snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", dp.pciDomainID, dp.pciBusID, dp.pciDeviceID, 0);
        if (p.device_id != nullptr && strcmp(buf, p.device_id) == 0) {
            return i;
        }
    }
    return -1;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s DEV_A DEV_B\n", argv[0]);
        return 2;
    }
    ggml_backend_load_all();
    ggml_backend_dev_t da = dev_by_name(argv[1]);
    ggml_backend_dev_t db = dev_by_name(argv[2]);
    ggml_backend_t ba = ggml_backend_dev_init(da, nullptr);
    ggml_backend_t bb = ggml_backend_dev_init(db, nullptr);
    const int oa = ordinal_of(da);
    const int ob = ordinal_of(db);
    printf("A %s (ordinal %d) -> B %s (ordinal %d)\n", ggml_backend_dev_name(da), oa, ggml_backend_dev_name(db), ob);

    int peer_ab = 0, peer_ba = 0;
    (void) hipDeviceCanAccessPeer(&peer_ab, oa, ob);
    (void) hipDeviceCanAccessPeer(&peer_ba, ob, oa);
    printf("canAccessPeer: A->B=%d B->A=%d\n", peer_ab, peer_ba);

    const size_t sizes[] = { 20480, 655360, 10485760, 41943040 };
    for (size_t sz : sizes) {
        std::vector<unsigned char> host(sz), back(sz);
        uint32_t s = 0x9e3779b9u;
        for (size_t i = 0; i < sz; i++) {
            s = s * 1664525u + 1013904223u;
            host[i] = (unsigned char) (s >> 24);
        }
        ggml_backend_buffer_t buf_a = ggml_backend_alloc_buffer(ba, sz);
        ggml_backend_buffer_t buf_b = ggml_backend_alloc_buffer(bb, sz);
        if (!buf_a || !buf_b) {
            printf("  %9zu B: buffer alloc FAILED\n", sz);
            return 1;
        }
        void * pa = ggml_backend_buffer_get_base(buf_a);
        void * pb = ggml_backend_buffer_get_base(buf_b);

        for (int dir = 0; dir < 2; dir++) {
            const int dst_ord = dir == 0 ? ob : oa;
            const int src_ord = dir == 0 ? oa : ob;
            void * dst = dir == 0 ? pb : pa;
            void * src = dir == 0 ? pa : pb;
            // fill the source (host -> device), poison the destination, so a stale value cannot look correct
            ggml_backend_buffer_t src_buf = dir == 0 ? buf_a : buf_b;
            ggml_backend_buffer_t dst_buf = dir == 0 ? buf_b : buf_a;
            (void) hipSetDevice(src_ord);
            (void) hipMemcpy(src, host.data(), sz, hipMemcpyHostToDevice);
            std::vector<unsigned char> poison(sz, 0xAA);
            (void) hipSetDevice(dst_ord);
            (void) hipMemcpy(dst, poison.data(), sz, hipMemcpyHostToDevice);

            hipStream_t st = nullptr;
            (void) hipSetDevice(dst_ord);
            (void) hipStreamCreateWithFlags(&st, hipStreamNonBlocking);
            const hipError_t rc = hipMemcpyPeerAsync(dst, dst_ord, src, src_ord, sz, st);
            const hipError_t rs = hipStreamSynchronize(st);
            (void) hipSetDevice(dst_ord);
            (void) hipMemcpy(back.data(), dst, sz, hipMemcpyDeviceToHost);
            size_t diff = 0;
            for (size_t i = 0; i < sz; i++) {
                if (back[i] != host[i]) {
                    diff++;
                }
            }
            printf("  %9zu B  %s->%s  rc=%d sync=%d  differing bytes: %zu%s\n", sz,
                   dir == 0 ? "A" : "B", dir == 0 ? "B" : "A", (int) rc, (int) rs, diff,
                   diff == 0 ? "" : "   <-- THE DMA DOES NOT CARRY THE DATA");
            (void) hipStreamDestroy(st);
        }
        ggml_backend_buffer_free(buf_a);
        ggml_backend_buffer_free(buf_b);
    }
    return 0;
}
