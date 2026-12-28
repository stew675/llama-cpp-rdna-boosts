// Q4_K GEMV at 7 / 8 columns, weights cycled through > 256 MB so no launch hits the 96 MB cache; every launch has its own activation
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstdio>
#include <vector>
#include <random>
#include <algorithm>
int main() {
    ggml_backend_load_all();
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!be) { printf("no gpu\n"); return 1; }
    const int S[][2] = {{4096,4096},{5120,4096},{4096,5120},{5120,5120},{6656,4096},{4096,6656},{6144,6144},{8192,5120},{6656,8192}};
    for (auto & s : S) for (int nc : {7, 8}) {
        const int64_t K = s[0], R = s[1]; const size_t rs = ggml_row_size(GGML_TYPE_Q4_K, K); const int N = (256u<<20)/(rs*R) + 1;
        ggml_init_params ip = { ggml_tensor_overhead()*(3*N + 8) + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip); ggml_cgraph * gf = ggml_new_graph(ctx);
        std::vector<ggml_tensor *> W, X, Y;
        for (int i = 0; i < N; i++) { W.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, R)); X.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, nc)); Y.push_back(ggml_mul_mat(ctx, W[i], X[i])); ggml_build_forward_expand(gf, Y[i]); }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::mt19937 g(1); std::normal_distribution<float> d; std::vector<float> f(K*R), x(K*nc); for (auto & v : f) v = d(g); for (auto & v : x) v = d(g);
        std::vector<char> q(rs*R); ggml_quantize_chunk(GGML_TYPE_Q4_K, f.data(), q.data(), 0, R, K, nullptr);
        for (int i = 0; i < N; i++) { ggml_backend_tensor_set(W[i], q.data(), 0, q.size()); ggml_backend_tensor_set(X[i], x.data(), 0, x.size()*4); }
        std::vector<double> t;
        for (int r = 0; r < 330; r++) { auto a = std::chrono::steady_clock::now(); ggml_backend_graph_compute(be, gf); if (r >= 30) t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count()/N); }
        std::sort(t.begin(), t.end());
        std::vector<char> o(ggml_nbytes(Y[N-1])); ggml_backend_tensor_get(Y[N-1], o.data(), 0, o.size()); uint64_t h = 1469598103934665603ull; for (char c : o) { h ^= (unsigned char) c; h *= 1099511628211ull; }
        printf("K %5lld rows %5lld  %4.1fM  cols %d  %7.2f us  out %016llx\n", (long long) K, (long long) R, K*R/1e6, nc, t[t.size()/2], (unsigned long long) h); fflush(stdout);
        ggml_backend_buffer_free(buf); ggml_free(ctx);
    }
}
