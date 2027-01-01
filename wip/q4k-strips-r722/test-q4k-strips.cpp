// Op-level check of GGML_TYPE_Q4_K_STRIPS: MUL_MAT on the GPU with the weights as Q4_K and after the repack, both against
// the exact product (dequantized weights, F32, CPU backend).  test-backend-ops cannot create this type.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>

#include <cstring>
#include <random>
#include <vector>

struct q4k { ggml_fp16_t d, dmin; uint8_t scales[12], qs[128]; };
static_assert(sizeof(q4k) == 144, "block_q4_K");

static std::vector<float> run(ggml_backend_t be, ggml_tensor * w, const std::vector<float> & x, int64_t T) {
    ggml_init_params ip = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w->ne[0], T);
    ggml_tensor * y = ggml_mul_mat(ctx, w, b);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(b, x.data(), 0, ggml_nbytes(b));
    GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> r(ggml_nelements(y));
    ggml_backend_tensor_get(y, r.data(), 0, ggml_nbytes(y));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return r;
}
static double nmse(const std::vector<float> & a, const std::vector<float> & ref) {
    double e = 0, s = 0;
    for (size_t i = 0; i < a.size(); i++) { const double d = (double) a[i] - ref[i]; e += d*d; s += (double) ref[i]*ref[i]; }
    return e/s;
}
int main(int argc, char ** argv) {
    if (argc != 3) { printf("usage: %s K ROWS   (one shape per process)\n", argv[0]); return 1; }
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    GGML_ASSERT(dev);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    auto * convert = (bool (*)(ggml_tensor *)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_q4k_strips_convert");
    GGML_ASSERT(convert);
    std::mt19937 rng(1);
    int fail = 0, n = 0;
    {
        const int64_t K = atoll(argv[1]), M = atoll(argv[2]);
        std::vector<q4k> q(K/256*M);
        for (auto & b : q) {
            const int ls = 1 + rng()%63, lm = rng()%64;
            for (int i = 0; i < 4; i++) {
                b.scales[i] = ls | (ls >> 4) << 6; b.scales[4+i] = lm | (lm >> 4) << 6; b.scales[8+i] = (ls & 15) | (lm & 15) << 4;
            }
            for (auto & c : b.qs) c = rng();
            b.d = ggml_fp32_to_fp16((1 + rng()%100)*1e-5f); b.dmin = ggml_fp32_to_fp16((1 + rng()%100)*1e-4f);
        }
        ggml_init_params ip = { ggml_tensor_overhead()*4, nullptr, true };
        ggml_context * cg = ggml_init(ip), * cc = ggml_init(ip);
        ggml_tensor * w = ggml_new_tensor_2d(cg, GGML_TYPE_Q4_K, K, M), * ws = ggml_new_tensor_2d(cg, GGML_TYPE_Q4_K, K, M), * f = ggml_new_tensor_2d(cc, GGML_TYPE_F32, K, M);
        ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors_from_buft(cg, ggml_backend_dev_buffer_type(dev)), bc = ggml_backend_alloc_ctx_tensors(cc, cpu);
        ggml_backend_buffer_set_usage(bg, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(q.data(), (float *) f->data, K*M);
        // one block with two different scales: must be refused and left as it was
        q4k odd = q.back(); odd.scales[0] ^= 1;
        std::vector<q4k> q2 = q; q2.back() = odd;
        ggml_backend_tensor_set(w, q2.data(), 0, ggml_nbytes(w));
        const bool took = convert(w);
        std::vector<q4k> back(took ? 0 : q.size());
        if (!took) ggml_backend_tensor_get(w, back.data(), 0, ggml_nbytes(w));
        const bool refused = !took && w->type == GGML_TYPE_Q4_K && memcmp(back.data(), q2.data(), ggml_nbytes(w)) == 0;
        printf("%5lld x %5lld  non-uniform refused, data unchanged: %s\n", (long long) K, (long long) M, refused ? "OK" : "FAIL");
        n++; fail += !refused;
        if (took) return 1;
        ggml_backend_tensor_set(w, q.data(), 0, ggml_nbytes(w));
        ggml_backend_tensor_set(ws, q.data(), 0, ggml_nbytes(ws));
        // repacked before the backend exists, as in the model loader
        if (!convert(ws)) { printf("convert FAIL\n"); return 1; }
        ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
        const int64_t Ts[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32, 33, 64, 100, 127, 128, 129, 256, 512};
        std::vector<std::vector<float>> xs, rs, ys;
        std::normal_distribution<float> nd(0.1f, 1.0f);
        for (int64_t T : Ts) {
            std::vector<float> x(K*T); for (auto & v : x) v = nd(rng);
            rs.push_back(run(cpu, f, x, T)); ys.push_back(run(gpu, w, x, T)); xs.push_back(std::move(x));
        }
        for (size_t i = 0; i < xs.size(); i++) {
            const auto y = run(gpu, ws, xs[i], Ts[i]);
            const double e0 = nmse(ys[i], rs[i]), e1 = nmse(y, rs[i]);
            const bool ok = e1 < 5e-4; // the MUL_MAT limit of test-backend-ops
            printf("%5lld x %5lld  T %3lld  nmse vs exact: Q4_K %.2e  strips %.2e  %s%s\n", (long long) K, (long long) M, (long long) Ts[i], e0, e1,
                ok ? "OK" : "FAIL", y == ys[i] ? "  (same bits)" : "");
            n++; fail += !ok;
        }
        ggml_backend_buffer_free(bg); ggml_backend_buffer_free(bc); ggml_free(cg); ggml_free(cc);
    }
    printf("%d/%d passed\n", n - fail, n);
    return fail != 0;
}
