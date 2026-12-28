// lix: the 4-head / 128-dim lightning indexer of NemoChonk-Nano (one attention layer, one GPU), ggml HIP backend.
//   scores[n_kv, n_tok] = LIGHTNING_INDEXER(q F32 [128, 4, n_tok], keys Q8_0 [128, 1, n_kv], w F32 [4, n_tok], mask F16 [n_kv, n_tok])
// lix dump OUT   : every correctness case; one 64-bit hash per output to OUT
// lix bench R N  : R repeats of N evaluations of the bench graph; "wall_ms: <ms per evaluation>"
// lix profile    : a few evaluations of the bench graph
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static uint64_t rs = 1;
static inline uint64_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static inline double urand() { return (rnd() >> 11) * (1.0 / 9007199254740992.0); }
static std::vector<float> gauss(size_t n, float s) {
    std::vector<float> x(n);
    for (size_t i = 0; i < n; i += 2) {
        const double u1 = std::max(urand(), 1e-12), u2 = urand(), r = std::sqrt(-2.0 * std::log(u1));
        x[i] = (float) (s * r * std::cos(6.283185307179586 * u2));
        if (i + 1 < n) x[i + 1] = (float) (s * r * std::sin(6.283185307179586 * u2));
    }
    return x;
}

struct op_t { ggml_type tk; int64_t nkv, ntok, ns; ggml_tensor *q, *k, *w, *m, *y; };
struct net { ggml_context * ctx; ggml_backend_t be; ggml_backend_buffer_t buf; ggml_cgraph * gf; std::vector<op_t> P; };

// distinct ops share nothing, except that `rep` nodes of the same op are built on the same inputs (the decode launches)
static net build(std::vector<op_t> ops, uint32_t seed) {
    net n; n.P = ops;
    n.be = ggml_backend_cuda_init(0);
    if (!n.be) { fprintf(stderr, "no HIP backend\n"); exit(1); }
    ggml_init_params ip = { 256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    n.ctx = ggml_init(ip); n.gf = ggml_new_graph(n.ctx);
    for (op_t & p : n.P) {
        p.q = ggml_new_tensor_4d(n.ctx, GGML_TYPE_F32, 128, 4, p.ntok, p.ns);
        p.k = ggml_new_tensor_4d(n.ctx, p.tk, 128, 1, p.nkv, p.ns);
        p.w = ggml_new_tensor_4d(n.ctx, GGML_TYPE_F32, 4, p.ntok, 1, p.ns);
        p.m = ggml_new_tensor_4d(n.ctx, GGML_TYPE_F16, p.nkv, p.ntok, 1, p.ns);
        p.y = ggml_lightning_indexer(n.ctx, p.q, p.k, p.w, p.m);
        ggml_set_output(p.y); ggml_build_forward_expand(n.gf, p.y);
    }
    n.buf = ggml_backend_alloc_ctx_tensors(n.ctx, n.be);
    GGML_ASSERT(n.buf);
    rs = 0x9E3779B97F4A7C15ull ^ ((uint64_t) seed * 0x2545F4914F6CDD1Dull);
    for (op_t & p : n.P) {
        auto q = gauss(ggml_nelements(p.q), 1.0f); ggml_backend_tensor_set(p.q, q.data(), 0, ggml_nbytes(p.q));
        auto w = gauss(ggml_nelements(p.w), 0.05f); ggml_backend_tensor_set(p.w, w.data(), 0, ggml_nbytes(p.w));
        auto k = gauss(ggml_nelements(p.k), 1.0f); std::vector<uint8_t> kb(ggml_nbytes(p.k));
        if (p.tk == GGML_TYPE_F32) memcpy(kb.data(), k.data(), kb.size());
        else if (p.tk == GGML_TYPE_F16) ggml_fp32_to_fp16_row(k.data(), (ggml_fp16_t *) kb.data(), k.size());
        else ggml_quantize_chunk(p.tk, k.data(), kb.data(), 0, k.size() / 128, 128, nullptr);
        ggml_backend_tensor_set(p.k, kb.data(), 0, kb.size());
        // causal prefill mask: token t of the last ntok positions sees every key up to its own; a few scattered holes
        const ggml_fp16_t z = ggml_fp32_to_fp16(0.0f), inf = ggml_fp32_to_fp16(-INFINITY);
        std::vector<ggml_fp16_t> m(p.nkv);
        for (int64_t s = 0; s < p.ns; ++s) for (int64_t t = 0; t < p.ntok; ++t) {
            for (int64_t i = 0; i < p.nkv; ++i) m[i] = i <= p.nkv - p.ntok + t && (i % 977 != 13) ? z : inf;
            ggml_backend_tensor_set(p.m, m.data(), (s * p.ntok + t) * p.nkv * sizeof(ggml_fp16_t), p.nkv * sizeof(ggml_fp16_t));
        }
    }
    return n;
}
static void compute(net & n) { if (ggml_backend_graph_compute(n.be, n.gf) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); exit(1); } }
static void free_net(net & n) { ggml_backend_buffer_free(n.buf); ggml_free(n.ctx); ggml_backend_free(n.be); }
static uint64_t hash(const std::vector<uint32_t> & v) { uint64_t h = 1469598103934665603ull; for (uint32_t b : v) { h ^= b; h *= 1099511628211ull; } return h; }
static op_t mk(ggml_type t, int64_t kv, int64_t nt, int64_t ns = 1) { return { t, kv, nt, ns, 0, 0, 0, 0, 0 }; }

// one prefill launch (ubatch 1024) and 16 decode / verify launches (4 tokens) near 220K cells, as in the model
static net bench_net() { std::vector<op_t> o = { mk(GGML_TYPE_Q8_0, 221184, 1024) }; for (int i = 0; i < 16; ++i) o.push_back(mk(GGML_TYPE_Q8_0, 221184, 4)); return build(o, 7); }

int main(int argc, char ** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "dump" && argc > 2) {
        FILE * f = fopen(argv[2], "w"); if (!f) { perror("out"); return 1; }
        std::vector<op_t> C;
        for (ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_F32 })
            for (int64_t kv : { 65, 1000, 4096, 33024 }) for (int64_t nt : { 1, 4, 8, 17, 64, 250, 1024 }) if (nt <= kv) C.push_back(mk(t, kv, nt));
        for (ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_F16 }) { C.push_back(mk(t, 1000, 33, 2)); C.push_back(mk(t, 4096, 4, 4)); C.push_back(mk(t, 221184, 4)); C.push_back(mk(t, 221184, 256)); C.push_back(mk(t, 262144, 1024)); }
        for (size_t c = 0; c < C.size(); ++c) {
            net n = build({ C[c] }, 100 + (uint32_t) c);
            for (int rep = 0; rep < 2; ++rep) {
                compute(n); std::vector<uint32_t> v(ggml_nbytes(n.P[0].y) / 4);
                ggml_backend_tensor_get(n.P[0].y, v.data(), 0, v.size() * 4);
                fprintf(f, "%s kv%lld n%lld s%lld r%d %016llx\n", ggml_type_name(C[c].tk), (long long) C[c].nkv, (long long) C[c].ntok, (long long) C[c].ns, rep, (unsigned long long) hash(v));
            }
            free_net(n);
        }
        fclose(f); printf("dumped\n"); return 0;
    }
    if (mode == "bench" || mode == "profile") {
        const int R = mode == "bench" && argc > 2 ? atoi(argv[2]) : 1, N = mode == "bench" && argc > 3 ? atoi(argv[3]) : 5;
        net n = bench_net();
        for (int i = 0; i < 10; ++i) compute(n);
        ggml_backend_synchronize(n.be);
        for (int r = 0; r < R; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < N; ++i) compute(n);
            ggml_backend_synchronize(n.be);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
            if (mode == "bench") printf("wall_ms: %.6f\n", ms);
        }
        free_net(n); return 0;
    }
    fprintf(stderr, "usage: lix dump OUT | bench R N | profile\n"); return 2;
}
