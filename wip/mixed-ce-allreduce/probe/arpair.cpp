// wip/mixed-ce-allreduce/probe/arpair.cpp -- a two-device all-reduce COST PROBE (campaign measurement 7.1c).
//
// WHAT IT MEASURES, and why it needs its own program: the campaign must know whether the generic per-device
// all-reduce ("the butterfly", ggml-backend-meta.cpp's `allreduce_fallback`) spends its wall clock in the
// HOST-STAGED CROSS-LIBRARY COPY or in the PER-ROUND ONE-NODE GRAPH DISPATCH, before any chunk-shaped arm is
// ported (a chunk shape helps the copy, not the dispatch).  For two ranks the butterfly is exactly ONE
// `ggml_backend_tensor_copy_async` plus ONE one-node `GGML_OP_ADD` graph per collective, so those two calls ARE
// the profile.  A third number -- a peer DMA under the comm's own stream -- is what the `mixedce` design would
// replace the staged copy with, i.e. the arm's ceiling.
//
// It is WIP tooling: not in `patches/`, not a gate, not part of the delivery.  It changes nothing.
//
// USAGE (run from a directory that holds the per-arch variant libraries, or set GGML_BACKEND_PATH):
//   HIP_VISIBLE_DEVICES=0,3 ./arpair ROCm0 ROCm1 5120 2048
//                 ^device names         ^dev_a ^dev_b ^hidden ^batch (f32 elements per collective = hidden*batch)
//
// It prints, per size: staged copy (ms), one-node ADD dispatch (ms), peer DMA (ms), and the bytes moved.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static ggml_backend_dev_t dev_by_name(const char * name) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(name);
    if (dev == nullptr) {
        fprintf(stderr, "device '%s' not found; available:\n", name);
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            fprintf(stderr, "  %s (%s)\n", ggml_backend_dev_name(d), ggml_backend_dev_description(d));
        }
        exit(1);
    }
    return dev;
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s DEV_A DEV_B HIDDEN BATCH REPS\n", argv[0]);
        return 2;
    }
    const char * name_a = argv[1];
    const char * name_b = argv[2];
    const int64_t hidden = atoll(argv[3]);
    const int64_t batch  = atoll(argv[4]);
    const int reps       = atoi(argv[5]);

    ggml_backend_load_all();

    ggml_backend_dev_t dev_a = dev_by_name(name_a);
    ggml_backend_dev_t dev_b = dev_by_name(name_b);
    ggml_backend_t be_a = ggml_backend_dev_init(dev_a, nullptr);
    ggml_backend_t be_b = ggml_backend_dev_init(dev_b, nullptr);
    if (be_a == nullptr || be_b == nullptr) {
        fprintf(stderr, "backend init failed\n");
        return 1;
    }
    ggml_backend_dev_props pa, pb;
    ggml_backend_dev_get_props(dev_a, &pa);
    ggml_backend_dev_get_props(dev_b, &pb);
    printf("A: %s  pci=%s  %s\n", ggml_backend_dev_name(dev_a), pa.device_id ? pa.device_id : "?", pa.description);
    printf("B: %s  pci=%s  %s\n", ggml_backend_dev_name(dev_b), pb.device_id ? pb.device_id : "?", pb.description);

    // The runtime ordinals, read from HIP directly: the per-arch filter renumbers each library's own table, so
    // `ggml_backend_dev_props.device_id` is the PHYSICAL id and the ordinal is what hipMemcpyPeerAsync wants.
    int n_ord = 0;
    (void) hipGetDeviceCount(&n_ord);
    // Resolve each ggml device to its runtime ORDINAL by PCI bus id, which is the identity both sides carry
    // (a per-arch library renumbers its own table, so a table position is not an ordinal -- issue #415).
    auto ord_of = [&](const char * pci) -> int {
        if (pci == nullptr) { return -1; }
        for (int i = 0; i < n_ord; i++) {
            hipDeviceProp_t p;
            (void) hipGetDeviceProperties(&p, i);
            char buf[64];
            snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", p.pciDomainID, p.pciBusID, p.pciDeviceID, 0);
            if (strcmp(buf, pci) == 0) { return i; }
        }
        return -1;
    };
    const int ord_a = ord_of(pa.device_id);
    const int ord_b = ord_of(pb.device_id);
    if (ord_a < 0 || ord_b < 0) {
        fprintf(stderr, "could not resolve ordinals (n=%d a=%d b=%d)\n", n_ord, ord_a, ord_b);
        return 1;
    }
    printf("ordinals: %s=%d %s=%d\n", pa.description, ord_a, pb.description, ord_b);
    int peer_a_to_b = 0, peer_b_to_a = 0;
    (void) hipDeviceCanAccessPeer(&peer_a_to_b, ord_a, ord_b);
    (void) hipDeviceCanAccessPeer(&peer_b_to_a, ord_b, ord_a);
    printf("peer access: A->B=%d B->A=%d (no P2P = the DMA arm degenerates to a host-staged copy here)\n",
           peer_a_to_b, peer_b_to_a);

    const int64_t ne = hidden * batch;
    const size_t bytes = (size_t) ne * sizeof(float);

    // tensors on A (the source) and B (the destination), each in its own backend buffer
    ggml_init_params ip = { /*.mem_size*/ ggml_tensor_overhead() * 32 + ggml_graph_overhead() * 4 + 65536,
                           /*.mem_buffer*/ nullptr, /*.no_alloc*/ true };
    ggml_context * ctx_a = ggml_init(ip);
    ggml_context * ctx_b = ggml_init(ip);
    ggml_tensor * a0 = ggml_new_tensor_1d(ctx_a, GGML_TYPE_F32, ne);
    ggml_tensor * b0 = ggml_new_tensor_1d(ctx_b, GGML_TYPE_F32, ne);
    ggml_tensor * b1 = ggml_new_tensor_1d(ctx_b, GGML_TYPE_F32, ne);

    ggml_backend_buffer_t buf_a = ggml_backend_alloc_buffer(be_a, bytes);
    ggml_backend_buffer_t buf_b = ggml_backend_alloc_buffer(be_b, bytes * 2);
    if (!buf_a || !buf_b) {
        fprintf(stderr, "buffer alloc failed\n");
        return 1;
    }
    ggml_backend_tensor_alloc(buf_a, a0, ggml_backend_buffer_get_base(buf_a));
    ggml_backend_tensor_alloc(buf_b, b0, ggml_backend_buffer_get_base(buf_b));
    ggml_backend_tensor_alloc(buf_b, b1, (char *) ggml_backend_buffer_get_base(buf_b) + bytes);

    std::vector<float> host(ne, 1.0f);
    ggml_backend_tensor_set(a0, host.data(), 0, bytes);
    ggml_backend_tensor_set(b0, host.data(), 0, bytes);
    ggml_backend_tensor_set(b1, host.data(), 0, bytes);

    // ---- 1. the staged cross-backend copy (what the butterfly does per round) -------------------------
    ggml_backend_tensor_copy(a0, b0); // warm
    ggml_backend_synchronize(be_b);
    double t0 = now_ms();
    for (int i = 0; i < reps; i++) {
        ggml_backend_tensor_copy(a0, b0);
        ggml_backend_synchronize(be_b);
    }
    const double copy_ms = (now_ms() - t0) / reps;

    // ---- 2. the one-node ADD graph dispatch on B (the butterfly's per-round arithmetic) ---------------
    // The output gets its own region on B: a fresh tensor under `no_alloc` would have no buffer at all and
    // fault on its first row, and a view of b0 goes through ggml_backend_view_init's own preconditions.
    ggml_tensor * sum = ggml_add(ctx_b, b0, b1);
    ggml_backend_buffer_t buf_out = ggml_backend_alloc_buffer(be_b, bytes);
    ggml_backend_tensor_alloc(buf_out, sum, ggml_backend_buffer_get_base(buf_out));
    ggml_cgraph * gf = ggml_new_graph(ctx_b);
    ggml_build_forward_expand(gf, sum);
    ggml_backend_graph_compute(be_b, gf); // warm
    ggml_backend_synchronize(be_b);
    t0 = now_ms();
    for (int i = 0; i < reps; i++) {
        ggml_backend_graph_compute(be_b, gf);
        ggml_backend_synchronize(be_b);
    }
    const double add_ms = (now_ms() - t0) / reps;

    // ---- 3. a peer DMA under a comm-owned stream on B (what `mixedce` would use instead of staging) ---
    void * pa_ptr = ggml_backend_buffer_get_base(buf_a);
    void * pb_ptr = ggml_backend_buffer_get_base(buf_b);
    hipStream_t s = nullptr;
    (void) hipSetDevice(ord_b);
    (void) hipStreamCreateWithFlags(&s, hipStreamNonBlocking);
    (void) hipMemcpyPeerAsync(pb_ptr, ord_b, pa_ptr, ord_a, bytes, s); // warm
    (void) hipStreamSynchronize(s);
    t0 = now_ms();
    for (int i = 0; i < reps; i++) {
        (void) hipMemcpyPeerAsync(pb_ptr, ord_b, pa_ptr, ord_a, bytes, s);
        (void) hipStreamSynchronize(s);
    }
    const double peer_ms = (now_ms() - t0) / reps;

    printf("elements %lld (%lld x %lld)  bytes %zu  reps %d\n", (long long) ne, (long long) hidden,
           (long long) batch, bytes, reps);
    printf("  staged copy (tensor_copy + sync)   %8.3f ms  %8.1f GB/s\n", copy_ms,
           copy_ms > 0 ? (double) bytes / copy_ms / 1e6 : 0.0);
    printf("  one-node ADD dispatch (+ sync)     %8.3f ms  %8.1f GB/s\n", add_ms,
           add_ms > 0 ? (double) bytes / add_ms / 1e6 : 0.0);
    printf("  peer DMA (memcpyPeer + sync)       %8.3f ms  %8.1f GB/s\n", peer_ms,
           peer_ms > 0 ? (double) bytes / peer_ms / 1e6 : 0.0);
    printf("  dispatch/copy ratio                %8.3f\n", copy_ms > 0 ? add_ms / copy_ms : 0.0);
    printf("  peer/staged-copy ratio             %8.3f\n", copy_ms > 0 ? peer_ms / copy_ms : 0.0);

    hipStreamDestroy(s);
    ggml_backend_buffer_free(buf_a);
    ggml_backend_buffer_free(buf_b);
    ggml_backend_buffer_free(buf_out);
    ggml_backend_free(be_a);
    ggml_backend_free(be_b);
    ggml_free(ctx_a);
    ggml_free(ctx_b);
    return 0;
}
