// WIP NemoChonk prefill campaign (STEP 4) op-level MUL_MAT_ID benchmark / correctness harness.
//
// Measures one owner-dispatch MUL_MAT_ID at the NemoChonk routed-expert shapes:
//   up   : K=768  -> M=4096, b = [K, 1, T] (broadcast over the 10 used slots)
//   down : K=4096 -> M=768,  b = [K, 10, T] (per-slot activation from relu_sqr)
// with 512 experts, n_used=10, MXFP4 weight and F32/BF16 activation.  Token ids are assigned
// round-robin so every expert receives ceil/floor(T*n_used/512) rows (~rows_per_expert).
//
// Also runs the op on the CPU backend when --check is given and reports the NMSE / max abs diff
// against the CPU reference (the same comparison test-backend-ops uses).
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct shape {
    const char * name;
    int M;          // output rows per expert
    int K;          // inner dim
    int broadcast;  // 1 = b is [K,1,T] (up), 0 = b is [K,n_used,T] (down)
};

static uint32_t rng_state = 0x12345678u;
static uint32_t rng32() {
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state;
}
static float rngf() {
    return ((float) (rng32() >> 8) / 8388608.0f) - 1.0f;
}

static void fill_mxfp4(std::vector<uint8_t> & w, int K, int M, int E) {
    const size_t nblk_row = (size_t) K / 32;
    const size_t row_bytes = nblk_row * 17;
    w.resize((size_t) E * M * row_bytes);
    for (size_t i = 0; i < w.size();) {
        const uint8_t e = (uint8_t) (120 + (rng32() % 11)); // sane E8M0 exponent (not NaN/inf)
        w[i++] = e;
        for (int k = 0; k < 16; ++k) w[i++] = (uint8_t) rng32();
    }
}

static bool run_mmid(ggml_backend_t backend, const shape & s, int E, int n_used, int T,
                     ggml_type type_b, const std::vector<uint8_t> & wdata,
                     const std::vector<float> & bdata_f32, const std::vector<uint16_t> & bdata_bf16,
                     const std::vector<int32_t> & ids_data,
                     std::vector<float> * out, double * ms_out, int iters) {
    const int ne1 = s.broadcast ? 1 : n_used;
    const size_t ctx_mem = ggml_tensor_overhead() * 32 + ggml_graph_overhead() + 64 * 1024;
    ggml_init_params params = { ctx_mem, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) { fprintf(stderr, "ggml_init failed\n"); return false; }

    ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, s.K, s.M, E);
    ggml_tensor * b = ggml_new_tensor_3d(ctx, type_b, s.K, ne1, T);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, T);
    ggml_tensor * dst = ggml_mul_mat_id_ext(ctx, a, b, ids, nullptr, nullptr);
    ggml_set_name(a, "a");
    ggml_set_name(b, "b");
    ggml_set_name(ids, "ids");
    ggml_set_name(dst, "out");

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { fprintf(stderr, "alloc_ctx_tensors failed (M=%d K=%d T=%d)\n", s.M, s.K, T); ggml_free(ctx); return false; }

    ggml_backend_tensor_set(a, wdata.data(), 0, wdata.size());
    if (type_b == GGML_TYPE_F32) {
        ggml_backend_tensor_set(b, bdata_f32.data(), 0, bdata_f32.size() * sizeof(float));
    } else {
        ggml_backend_tensor_set(b, bdata_bf16.data(), 0, bdata_bf16.size() * sizeof(uint16_t));
    }
    ggml_backend_tensor_set(ids, ids_data.data(), 0, ids_data.size() * sizeof(int32_t));

    ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) { fprintf(stderr, "warmup compute failed %d\n", (int) st); return false; }
    ggml_backend_synchronize(backend);

    double best_ms = 1e30;
    for (int it = 0; it < iters; ++it) {
        const int64_t t0 = ggml_time_us();
        st = ggml_backend_graph_compute(backend, gf);
        if (st != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed %d\n", (int) st); return false; }
        ggml_backend_synchronize(backend);
        const int64_t t1 = ggml_time_us();
        const double ms = (double) (t1 - t0) / 1000.0;
        if (ms < best_ms) best_ms = ms;
    }
    if (ms_out) *ms_out = best_ms;

    if (out) {
        const size_t n = (size_t) s.M * n_used * T;
        out->resize(n);
        ggml_backend_tensor_get(dst, out->data(), 0, n * sizeof(float));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

static void usage(const char * prog) {
    printf("usage: %s [-s up|down|both] [--rows R ...] [-E 512] [-nused 10] [-type f32|bf16] [-iters 5] [--check] [--ids round|contig|random]\n", prog);
}

int main(int argc, char ** argv) {
    const int E = 512, n_used = 10;
    bool do_up = true, do_down = true;
    ggml_type type_b = GGML_TYPE_F32;
    int iters = 5;
    bool check = false;
    int ids_mode = 0; // 0 = round-robin (STEP 4 baseline), 1 = contiguous, 2 = balanced pseudo-random
    std::vector<int> rows_list = {32, 64, 128, 160, 240};

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char * n) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", n); exit(2); }
            return argv[++i];
        };
        if (arg == "-s") {
            const std::string v = need("-s");
            do_up = (v == "up" || v == "both");
            do_down = (v == "down" || v == "both");
        } else if (arg == "--rows") {
            rows_list.clear();
            const char * v = need("--rows");
            char * end = nullptr;
            while (*v) {
                rows_list.push_back((int) strtol(v, &end, 10));
                if (end == v) break;
                v = end;
                if (*v == ',') ++v;
            }
        } else if (arg == "-type") {
            const std::string v = need("-type");
            type_b = (v == "bf16") ? GGML_TYPE_BF16 : GGML_TYPE_F32;
        } else if (arg == "-iters") {
            iters = atoi(need("-iters"));
        } else if (arg == "--ids") {
            const std::string v = need("--ids");
            if (v == "round") ids_mode = 0;
            else if (v == "contig") ids_mode = 1;
            else if (v == "random") ids_mode = 2;
            else { fprintf(stderr, "unknown --ids %s\n", v.c_str()); return 2; }
        } else if (arg == "--check") {
            check = true;
        } else {
            usage(argv[0]);
            return 2;
        }
    }

    ggml_backend_load_all();
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!gpu) { fprintf(stderr, "no GPU backend available\n"); return 2; }
    ggml_backend_t cpu = check ? ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr) : nullptr;
    printf("backend: %s  type_b=%s\n", ggml_backend_name(gpu), type_b == GGML_TYPE_F32 ? "f32" : "bf16");

    const shape shapes[2] = {
        { "up",   4096,  768, 1 },
        { "down",  768, 4096, 0 },
    };

    // Weight data is shared per (M,K,E) and cached between rows for the two projections.
    for (const shape & s : shapes) {
        if ((s.broadcast && !do_up) || (!s.broadcast && !do_down)) continue;
        std::vector<uint8_t> wdata;
        rng_state = 0x12345678u ^ (uint32_t) (s.M * 131 + s.K);
        fill_mxfp4(wdata, s.K, s.M, E);
        const size_t wbytes = wdata.size();

        for (int R : rows_list) {
            const int T = (int) (((int64_t) R * E + n_used - 1) / n_used);
            const int ne1 = s.broadcast ? 1 : n_used;
            const size_t b_elems = (size_t) s.K * ne1 * T;
            const size_t o_elems = (size_t) s.M * n_used * T;

            std::vector<float> bdata_f32;
            std::vector<uint16_t> bdata_bf16;
            rng_state = 0x99u ^ (uint32_t) (s.M + T);
            if (type_b == GGML_TYPE_F32) {
                bdata_f32.resize(b_elems);
                for (size_t j = 0; j < b_elems; ++j) bdata_f32[j] = rngf();
            } else {
                bdata_bf16.resize(b_elems);
                for (size_t j = 0; j < b_elems; ++j) bdata_bf16[j] = ggml_fp32_to_bf16(rngf()).bits;
            }
            std::vector<int32_t> ids_data((size_t) n_used * T);
            if (ids_mode == 0) {
                for (int t = 0; t < T; ++t)
                    for (int j = 0; j < n_used; ++j)
                        ids_data[(size_t) t * n_used + j] = (t * n_used + j) % E;
            } else if (ids_mode == 1) {
                // contiguous per-expert row blocks (unrealistically perfect locality control)
                const int R = (int) (((int64_t) T * n_used + E - 1) / E);
                for (int r = 0; r < T * n_used; ++r) ids_data[(size_t) r] = std::min(E - 1, r / std::max(1, R));
            } else {
                // balanced pseudo-random routing (model-like): shuffle a balanced expert multiset
                std::vector<int32_t> pool((size_t) T * n_used);
                for (int r = 0; r < T * n_used; ++r) pool[r] = r % E;
                uint32_t st = 0x9e3779b9u ^ (uint32_t) T;
                for (int r = (int) pool.size() - 1; r > 0; --r) {
                    st = st * 1664525u + 1013904223u;
                    int k = (int) ((st >> 8) % (uint32_t) (r + 1));
                    std::swap(pool[r], pool[k]);
                }
                for (int r = 0; r < T * n_used; ++r) ids_data[(size_t) r] = pool[r];
            }

            std::vector<float> gpu_out;
            double ms = 0.0;
            if (!run_mmid(gpu, s, E, n_used, T, type_b, wdata, bdata_f32, bdata_bf16, ids_data,
                          check ? &gpu_out : nullptr, &ms, iters)) {
                continue;
            }
            const double flops = 2.0 * (double) s.M * s.K * n_used * T;
            printf("%-4s M=%4d K=%4d T=%5d rows/exp=%5.2f  %8.3f ms  %7.2f TFLOPS  act=%.2f MiB out=%.1f MiB w=%.1f MiB\n",
                   s.name, s.M, s.K, T, (double) T * n_used / E, ms, flops / (ms * 1e9),
                   (double) b_elems * (type_b == GGML_TYPE_F32 ? 4.0 : 2.0) / 1048576.0,
                   (double) o_elems * 4.0 / 1048576.0, (double) wbytes / 1048576.0);
            fflush(stdout);

            if (check && cpu) {
                std::vector<float> cpu_out;
                double cpu_ms = 0.0;
                if (!run_mmid(cpu, s, E, n_used, T, type_b, wdata, bdata_f32, bdata_bf16, ids_data,
                              &cpu_out, &cpu_ms, 1)) {
                    printf("  CPU check run failed\n");
                    continue;
                }
                double se = 0.0, sa = 0.0;
                for (size_t j = 0; j < gpu_out.size(); ++j) {
                    const double d = (double) gpu_out[j] - (double) cpu_out[j];
                    se += d * d;
                    sa += (double) cpu_out[j] * (double) cpu_out[j];
                    if ((size_t) j < 4 || d != 0.0) {
                        // count_nan handled below (only print first few mismatches if small)
                    }
                }
                const double nmse = sa > 0.0 ? se / sa : se;
                double maxabs = 0.0;
                for (size_t j = 0; j < gpu_out.size(); ++j) {
                    maxabs = std::max(maxabs, std::fabs((double) gpu_out[j] - (double) cpu_out[j]));
                }
                printf("  CPU check: NMSE=%.6e maxabs=%.6g cpu_ms=%.1f\n", nmse, maxabs, cpu_ms);
            }
        }
    }

    if (gpu) ggml_backend_free(gpu);
    if (cpu) ggml_backend_free(cpu);
    return 0;
}
