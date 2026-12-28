// tkh: ggml TOP_K on one GPU. tkh dump: selected set vs an exact CPU selection (ties: lowest columns); tkh bench N
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>
struct net { ggml_context * c; ggml_backend_t be; ggml_backend_buffer_t b; ggml_cgraph * g; ggml_tensor * x, * y; };
static net mk(int64_t n, int64_t r, int k, int reps, const std::vector<float> & d) {
    net N; N.be = ggml_backend_cuda_init(0); ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    N.c = ggml_init(ip); N.g = ggml_new_graph(N.c); N.x = ggml_new_tensor_2d(N.c, GGML_TYPE_F32, n, r);
    for (int i = 0; i < reps; ++i) { N.y = ggml_top_k(N.c, N.x, k); ggml_set_output(N.y); ggml_build_forward_expand(N.g, N.y); }
    N.b = ggml_backend_alloc_ctx_tensors(N.c, N.be); GGML_ASSERT(N.b); ggml_backend_tensor_set(N.x, d.data(), 0, ggml_nbytes(N.x)); return N; }
static void run(net & N) { GGML_ASSERT(ggml_backend_graph_compute(N.be, N.g) == GGML_STATUS_SUCCESS); }
static void fr(net & N) { ggml_backend_buffer_free(N.b); ggml_free(N.c); ggml_backend_free(N.be); }
static std::vector<float> data(int kind, int64_t n, int64_t r, unsigned seed) {
    std::mt19937 g(seed); std::normal_distribution<float> nd; std::vector<float> d(n*r);
    for (int64_t j = 0; j < r; ++j) for (int64_t i = 0; i < n; ++i) { float & v = d[j*n+i];
        switch (kind) {
        case 0: v = nd(g); break;                                             // plain
        case 1: v = i <= n - r + j ? nd(g) : -INFINITY; break;                 // causal
        case 2: v = i >= n/2 && i < n/2 + 500 + j ? nd(g) : -INFINITY; break;  // short sequence in a full cache: fewer visible than k
        case 3: v = std::round(nd(g)*2)/2; break;                             // heavy ties
        case 4: v = (float)(i % 7 == 3); break;                               // two values
        case 5: v = 1.0f; break;                                              // constant
        case 6: v = nd(g) + (i % (n/2048) < 2 ? 5.0f : 0.0f); break;          // the sampled columns are high: T too high
        case 7: v = nd(g) + (i % (n/2048) < 3 ? -9.0f : 0.0f); break;         // the sampled columns are low: overflow
        case 8: v = (float) i; break;                                         // sorted
        case 9: v = i < n - 3000 ? -0.0f : (i % 5 ? 0.0f : -1.0f); break;     // signed zeros, a few late ties
        case 10: v = nd(g)*0.3f + 4*std::exp(-std::fabs((float)(i - n/3))/3000.f); break; } } // clustered
    return d; }
static uint32_t ord(float f) { uint32_t b; memcpy(&b, &f, 4); return b ^ ((uint32_t)(-(int32_t)(b >> 31)) | 0x80000000u); }
int main(int argc, char ** argv) {
    if (argc > 1 && !strcmp(argv[1], "bench")) { const int R = argc > 2 ? atoi(argv[2]) : 3;
        for (int64_t n : { 32768, 131072, 221184 }) for (int64_t r : { 4, 1024 }) { auto d = data(1, n, r, 5); net N = mk(n, r, 2048, r == 4 ? 12 : 1, d);
            for (int i = 0; i < 5; ++i) run(N); ggml_backend_synchronize(N.be); const int it = r == 4 ? 100 : 20; printf("n %6lld rows %4lld:", (long long) n, (long long) r);
            for (int q = 0; q < R; ++q) { auto t = std::chrono::steady_clock::now(); for (int i = 0; i < it; ++i) run(N); ggml_backend_synchronize(N.be);
                printf(" %.4f", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count() / it / (r == 4 ? 12 : 1)); } printf(" ms per op\n"); fr(N); }
        return 0; }
    int bad = 0, tot = 0;
    for (int64_t n : { 16384, 16385, 33024, 131072, 221184, 262144 }) for (int64_t r : { 1, 4, 65, 1024 }) for (int k : { 1, 40, 2048 }) for (int kind = 0; kind < 11; ++kind) {
        if (r == 1024 && (n > 34000 && kind > 2 && kind != 6 && kind != 7)) continue; if (r == 1024 && k != 2048) continue; if (r == 1024 && n == 131072) continue;
        auto d = data(kind, n, r, 100 + kind); net N = mk(n, r, k, 1, d); run(N); std::vector<int> o(r*k); ggml_backend_tensor_get(N.y, o.data(), 0, o.size()*4); fr(N);
        int badrows = 0; std::vector<uint64_t> key(n);
        for (int64_t j = 0; j < r; ++j) { for (int64_t i = 0; i < n; ++i) key[i] = ((uint64_t) (~ord(d[j*n+i])) << 32) | (uint64_t) i;
            std::nth_element(key.begin(), key.begin() + (k - 1), key.end()); std::vector<int> e(k); for (int i = 0; i < k; ++i) e[i] = (int)(key[i] & 0xffffffffu);
            std::sort(e.begin(), e.end()); std::sort(o.begin() + j*k, o.begin() + (j+1)*k); badrows += !std::equal(e.begin(), e.end(), o.begin() + j*k); }
        ++tot; if (badrows) { ++bad; printf("BAD n %lld r %lld k %d kind %d: %d rows\n", (long long) n, (long long) r, k, kind, badrows); } }
    printf("cases %d bad %d\n", tot, bad); return bad != 0; }
