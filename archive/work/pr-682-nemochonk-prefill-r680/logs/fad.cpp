// fah: FLASH_ATTN_EXT with the direct sparse source on one GPU: output hash per case (compare two builds); bench
#include "ggml.h"
#include "ggml-ext.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
int main(int argc, char ** argv) { const bool bench = argc > 1 && !strcmp(argv[1], "bench");
  for (int64_t kv : { 8192, 16384, 32768, 65536, 131072, 245760 }) for (int64_t nt : { 1, 4 }) { const int shuf = 0; const int top = 2048;
    ggml_backend_t be = ggml_backend_cuda_init(0); ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }; ggml_context * c = ggml_init(ip); std::mt19937 g(7 + (int) kv + (int) nt + shuf);
    auto * q = ggml_new_tensor_4d(c, GGML_TYPE_F32, 256, nt, 8, 1); auto * k = ggml_new_tensor_4d(c, GGML_TYPE_Q8_0, 256, kv, 1, 1); auto * v = ggml_new_tensor_4d(c, GGML_TYPE_Q8_0, 256, kv, 1, 1);
    auto * m = ggml_new_tensor_4d(c, GGML_TYPE_F16, kv, nt, 1, 1); auto * tk = ggml_new_tensor_2d(c, GGML_TYPE_I32, top, nt); auto * cp = ggml_new_tensor_2d(c, GGML_TYPE_I32, kv, 1); auto * lo = ggml_new_tensor_2d(c, GGML_TYPE_I32, nt, 1); auto * hi = ggml_new_tensor_2d(c, GGML_TYPE_I32, nt, 1);
    auto * y = ggml_flash_attn_ext(c, q, k, v, m, 1.0f/16.0f, 0.0f, 0.0f); ggml_flash_attn_ext_set_n_kv_max(y, top); ggml_prec_set_acc(y, GGML_PREC_F32);
    ggml_set_output(y); ggml_cgraph * gf = ggml_new_graph(c); ggml_build_forward_expand(gf, y); auto * b = ggml_backend_alloc_ctx_tensors(c, be); GGML_ASSERT(b);
    std::normal_distribution<float> nd; std::vector<float> f(256*nt*8); for (auto & x : f) x = nd(g); ggml_backend_tensor_set(q, f.data(), 0, ggml_nbytes(q));
    std::vector<uint8_t> kb(ggml_nbytes(k)); std::vector<float> row(256); for (auto * t : { k, v }) { for (int64_t i = 0; i < kv; ++i) { if (i < 512) for (auto & x : row) x = nd(g); else row[i % 256] = nd(g); ggml_quantize_chunk(GGML_TYPE_Q8_0, row.data(), kb.data() + i*ggml_row_size(GGML_TYPE_Q8_0, 256), 0, 1, 256, nullptr); } ggml_backend_tensor_set(t, kb.data(), 0, kb.size()); }
    std::vector<int32_t> P(kv), L(nt, 0), H(nt), T(top*nt); for (int64_t i = 0; i < kv; ++i) P[i] = (int) i; if (shuf) std::shuffle(P.begin(), P.end(), g); for (int64_t i = 5; i < kv; i += 991) P[i] = INT32_MIN; for (int64_t t = 0; t < nt; ++t) H[t] = (int) (kv - nt + t);
    for (int64_t t = 0; t < nt; ++t) { const int st = 1 + g() % (kv/top); const int o = g() % (kv - (int64_t) st*(top - 1)); for (int i = 0; i < top; ++i) T[t*top + i] = o + i*st; std::shuffle(T.begin() + t*top, T.begin() + (t+1)*top, g); }
    { std::vector<ggml_fp16_t> M(kv*nt, ggml_fp32_to_fp16(-INFINITY)); for (int64_t t = 0; t < nt; ++t) for (int i = 0; i < top; ++i) M[t*kv + T[t*top + i]] = 0; ggml_backend_tensor_set(m, M.data(), 0, ggml_nbytes(m)); }
    ggml_backend_tensor_set(cp, P.data(), 0, ggml_nbytes(cp)); ggml_backend_tensor_set(lo, L.data(), 0, ggml_nbytes(lo)); ggml_backend_tensor_set(hi, H.data(), 0, ggml_nbytes(hi)); ggml_backend_tensor_set(tk, T.data(), 0, ggml_nbytes(tk));
    auto run = [&] { GGML_ASSERT(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS); };
    if (bench) { for (int i = 0; i < 20; ++i) run(); ggml_backend_synchronize(be); auto t0 = std::chrono::steady_clock::now(); for (int i = 0; i < 300; ++i) run(); ggml_backend_synchronize(be); printf("fa kv %lld nt %lld: %.4f ms\n", (long long) kv, (long long) nt, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()/300); }
    else { run(); std::vector<uint32_t> o(ggml_nbytes(y)/4); ggml_backend_tensor_get(y, o.data(), 0, ggml_nbytes(y)); uint64_t h = 1469598103934665603ull; for (auto x : o) { h ^= x; h *= 1099511628211ull; } printf("fa kv %lld nt %lld shuf %d %016llx\n", (long long) kv, (long long) nt, shuf, (unsigned long long) h); }
    fflush(stdout); ggml_backend_buffer_free(b); ggml_free(c); ggml_backend_free(be); } }
