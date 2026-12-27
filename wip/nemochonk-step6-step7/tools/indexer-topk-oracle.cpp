// WIP NemoChonk prefill campaign (STEP 2) exact top-k oracle harness.
//
// Runs ggml_lightning_indexer_top_k (the new filtered/streamed op) and the dense reference
// (ggml_lightning_indexer + ggml_top_k) on identical synthetic inputs and compares each row's
// selected index set.  For the mask-only cases (q=k=w=0, so score == mask) it also compares both
// against a host reference with the dense tie rule (highest score, lowest column on ties).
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
#include <iterator>
#include <string>
#include <vector>

static std::vector<uint8_t> quant_q8_0(const std::vector<float> & src) {
    const size_t nblk = src.size() / 32;
    std::vector<uint8_t> out(nblk * 34);
    for (size_t b = 0; b < nblk; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[b*32 + i]));
        const float d = amax / 127.0f;
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        const ggml_fp16_t dh = ggml_fp32_to_fp16(d);
        memcpy(&out[b*34], &dh, 2);
        for (int i = 0; i < 32; ++i) {
            int v = (int) std::lrintf(src[b*32 + i] * id);
            v = std::max(-127, std::min(127, v));
            out[b*34 + 2 + i] = (uint8_t) (int8_t) v;
        }
    }
    return out;
}

struct case_inputs {
    int n_tokens = 0;
    int n_kv = 0;
    int top_k = 0;
    ggml_type key_type = GGML_TYPE_F16;
    bool mask_only = true;         // q = k = w = 0 -> score == mask
    int cap_override = 0;          // 0 = default
    std::vector<uint16_t> mask;    // F16 bits, [n_kv, n_tokens]
    std::vector<float> q;          // [128, 4, n_tokens, 1]
    std::vector<float> k;          // [n_embd per type, 1, n_kv, 1]
    std::vector<float> w;          // [4, n_tokens, 1, 1]
};

static ggml_fp16_t f16(float v) {
    return ggml_fp32_to_fp16(v);
}

static uint32_t ordered_bits(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

static float mask_value(const case_inputs & in, int row, int col) {
    return ggml_fp16_to_fp32(*(const ggml_fp16_t *) &in.mask[(size_t) row * in.n_kv + col]);
}

static bool run_op(ggml_backend_t backend, const case_inputs & in, bool new_op,
                   std::vector<int> & out) {
    const int n_embd = 128;
    const int n_head = 4;
    const int n_tokens = in.n_tokens;
    const int n_kv = in.n_kv;
    const int k = in.top_k;

    const size_t ctx_mem = ggml_tensor_overhead() * 32 + ggml_graph_overhead() + 1024 * 1024;
    ggml_init_params params = { ctx_mem, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) { fprintf(stderr, "ggml_init failed\n"); return false; }

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_embd, n_head, n_tokens, 1);
    ggml_tensor * kt = ggml_new_tensor_4d(ctx, in.key_type, n_embd, 1, n_kv, 1);
    ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_head, n_tokens, 1, 1);
    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_tokens, 1, 1);
    ggml_tensor * dst = nullptr;
    if (new_op) {
        dst = ggml_lightning_indexer_top_k(ctx, q, kt, w, m, k);
        if (in.cap_override > 0) {
            ggml_lightning_indexer_top_k_set_config(dst, 16, 0, in.cap_override);
        }
    } else {
        ggml_tensor * scores = ggml_lightning_indexer(ctx, q, kt, w, m);
        dst = ggml_top_k(ctx, scores, k);
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { fprintf(stderr, "alloc_ctx_tensors failed\n"); ggml_free(ctx); return false; }

    ggml_backend_tensor_memset(q, 0, 0, ggml_nbytes(q));
    ggml_backend_tensor_memset(w, 0, 0, ggml_nbytes(w));
    if (in.mask_only) {
        ggml_backend_tensor_memset(kt, 0, 0, ggml_nbytes(kt));
    } else {
        if (in.key_type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(kt, in.k.data(), 0, ggml_nbytes(kt));
        } else if (in.key_type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> kh(in.k.size());
            ggml_fp32_to_fp16_row(in.k.data(), kh.data(), (int64_t) in.k.size());
            ggml_backend_tensor_set(kt, kh.data(), 0, ggml_nbytes(kt));
        } else if (in.key_type == GGML_TYPE_Q8_0) {
            const std::vector<uint8_t> kh = quant_q8_0(in.k);
            ggml_backend_tensor_set(kt, kh.data(), 0, ggml_nbytes(kt));
        } else {
            fprintf(stderr, "unsupported harness key type\n");
            return false;
        }
        ggml_backend_tensor_set(q, in.q.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(w, in.w.data(), 0, ggml_nbytes(w));
    }
    ggml_backend_tensor_set(m, in.mask.data(), 0, ggml_nbytes(m));

    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed %d\n", (int) st); return false; }
    std::vector<int> host((size_t) k * n_tokens);
    ggml_backend_tensor_get(dst, host.data(), 0, (size_t) k * n_tokens * sizeof(int));
    out = std::move(host);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

static bool run_dense_scores(ggml_backend_t backend, const case_inputs & in, std::vector<float> & out) {
    const int n_embd = 128, n_head = 4;
    const size_t ctx_mem = ggml_tensor_overhead() * 32 + ggml_graph_overhead() + 1024 * 1024;
    ggml_init_params params = { ctx_mem, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_embd, n_head, in.n_tokens, 1);
    ggml_tensor * kt = ggml_new_tensor_4d(ctx, in.key_type, n_embd, 1, in.n_kv, 1);
    ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_head, in.n_tokens, 1, 1);
    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, in.n_kv, in.n_tokens, 1, 1);
    ggml_tensor * scores = ggml_lightning_indexer(ctx, q, kt, w, m);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, scores);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_memset(q, 0, 0, ggml_nbytes(q));
    ggml_backend_tensor_memset(w, 0, 0, ggml_nbytes(w));
    if (in.mask_only) {
        ggml_backend_tensor_memset(kt, 0, 0, ggml_nbytes(kt));
    } else {
        if (in.key_type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(kt, in.k.data(), 0, ggml_nbytes(kt));
        } else if (in.key_type == GGML_TYPE_Q8_0) {
            const std::vector<uint8_t> kh = quant_q8_0(in.k);
            ggml_backend_tensor_set(kt, kh.data(), 0, ggml_nbytes(kt));
        } else {
            std::vector<ggml_fp16_t> kh(in.k.size());
            ggml_fp32_to_fp16_row(in.k.data(), kh.data(), (int64_t) in.k.size());
            ggml_backend_tensor_set(kt, kh.data(), 0, ggml_nbytes(kt));
        }
        ggml_backend_tensor_set(q, in.q.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(w, in.w.data(), 0, ggml_nbytes(w));
    }
    ggml_backend_tensor_set(m, in.mask.data(), 0, ggml_nbytes(m));
    ggml_backend_graph_compute(backend, gf);
    out.resize((size_t) in.n_kv * in.n_tokens);
    ggml_backend_tensor_get(scores, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

static bool check_case(ggml_backend_t backend, const std::string & name, const case_inputs & in) {
    std::vector<int> ref, cand;
    if (!run_op(backend, in, false, ref)) { printf("FAIL %s: reference run failed\n", name.c_str()); return false; }
    if (!run_op(backend, in, true,  cand)) { printf("FAIL %s: candidate run failed\n", name.c_str()); return false; }

    bool ok = true;
    for (int t = 0; t < in.n_tokens && ok; ++t) {
        std::vector<int> r(ref.begin() + (size_t) t * in.top_k, ref.begin() + (size_t)(t + 1) * in.top_k);
        std::vector<int> c(cand.begin() + (size_t) t * in.top_k, cand.begin() + (size_t)(t + 1) * in.top_k);
        std::sort(r.begin(), r.end());
        std::sort(c.begin(), c.end());
        if (r != c) {
            std::vector<int> diff;
            std::set_symmetric_difference(r.begin(), r.end(), c.begin(), c.end(), std::back_inserter(diff));
            printf("FAIL %s: row %d candidate != dense reference (diff %zu)\n", name.c_str(), t, diff.size());
            printf("  diff:"); for (size_t i = 0; i < std::min<size_t>(32, diff.size()); ++i) printf(" %d", diff[i]); printf("\n");
            std::vector<float> sc;
            if (run_dense_scores(backend, in, sc)) {
                printf("  scores(row %d):", t);
                for (size_t i = 0; i < std::min<size_t>(32, diff.size()); ++i) {
                    printf(" %d=%g", diff[i], sc[(size_t)t*in.n_kv + diff[i]]);
                }
                printf("\n");
            }
            printf("  ref :"); for (int i = 0; i < std::min(16, in.top_k); ++i) printf(" %d", r[i]); printf("\n");
            printf("  cand:"); for (int i = 0; i < std::min(16, in.top_k); ++i) printf(" %d", c[i]); printf("\n");
            ok = false;
            break;
        }
        if (in.mask_only) {
            std::vector<int> idx(in.n_kv);
            for (int i = 0; i < in.n_kv; ++i) idx[i] = i;
            std::partial_sort(idx.begin(), idx.begin() + in.top_k, idx.end(), [&](int a, int b) {
                const uint32_t ka = ordered_bits(mask_value(in, t, a));
                const uint32_t kb = ordered_bits(mask_value(in, t, b));
                if (ka != kb) return ka > kb;
                return a < b;
            });
            std::vector<int> exp(idx.begin(), idx.begin() + in.top_k);
            std::sort(exp.begin(), exp.end());
            if (exp != c) {
                printf("FAIL %s: row %d candidate != host expected tie-order reference\n", name.c_str(), t);
                printf("  exp :"); for (int i = 0; i < std::min(16, in.top_k); ++i) printf(" %d", exp[i]); printf("\n");
                printf("  cand:"); for (int i = 0; i < std::min(16, in.top_k); ++i) printf(" %d", c[i]); printf("\n");
                ok = false;
                break;
            }
        }
    }
    if (ok) {
        printf("PASS %s (n_kv=%d n_tokens=%d top_k=%d type=%s mask_only=%d cap_override=%d)\n",
               name.c_str(), in.n_kv, in.n_tokens, in.top_k,
               in.key_type == GGML_TYPE_F32 ? "f32" : in.key_type == GGML_TYPE_F16 ? "f16" : in.key_type == GGML_TYPE_Q8_0 ? "q8_0" : "other",
               in.mask_only ? 1 : 0, in.cap_override);
    }
    return ok;
}

static case_inputs make_base(int n_kv, int n_tokens, int top_k, ggml_type key_type, bool mask_only) {
    case_inputs in;
    in.n_tokens = n_tokens;
    in.n_kv = n_kv;
    in.top_k = top_k;
    in.key_type = key_type;
    in.mask_only = mask_only;
    in.mask.assign((size_t) n_kv * n_tokens, f16(0.0f));
    if (!mask_only) {
        in.q.assign((size_t) 128 * 4 * n_tokens, 0.0f);
        in.w.assign((size_t) 4 * n_tokens, 0.0f);
        in.k.assign((size_t) 128 * n_kv, 0.0f);
        uint32_t st = 12345u;
        auto rnd = [&]() -> float {
            st = st * 1664525u + 1013904223u;
            return ((float) ((st >> 8) & 0xFFFF) / 32768.0f) - 1.0f;
        };
        for (auto & v : in.q) v = rnd();
        for (auto & v : in.w) v = rnd();
        for (auto & v : in.k) v = rnd();
    }
    return in;
}

static void set_mask_row(std::vector<uint16_t> & mask, int n_kv, int n_tokens, int row, const std::vector<float> & vals) {
    for (int col = 0; col < n_kv; ++col) {
        const float v = vals[(size_t) col % vals.size()];
        mask[(size_t) row * n_kv + col] = (uint16_t) f16(v);
    }
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!backend) {
        fprintf(stderr, "no GPU backend available\n");
        return 2;
    }
    printf("backend: %s\n", ggml_backend_name(backend));

    bool all_ok = true;

    // 1. n_kv == top_k boundary, all keys selected.
    {
        case_inputs in = make_base(2048, 2, 2048, GGML_TYPE_F16, true);
        set_mask_row(in.mask, in.n_kv, in.n_tokens, 0, { -65504.0f, -3.0f, -1.0f, 0.0f, 0.5f, 2.0f, 100.0f, 65504.0f });
        set_mask_row(in.mask, in.n_kv, in.n_tokens, 1, { 1.0f, -1.0f });
        all_ok &= check_case(backend, "boundary-2048-equal-k", in);
    }

    // 2. just above top_k: sampled threshold falls to -inf; finite candidates >= k.
    {
        case_inputs in = make_base(2049, 4, 2048, GGML_TYPE_F16, true);
        set_mask_row(in.mask, in.n_kv, in.n_tokens, 0, { -10.0f, -5.0f, 0.0f, 1.0f, 2.0f, 4.0f });
        set_mask_row(in.mask, in.n_kv, in.n_tokens, 1, { 100.0f, 100.0f, -100.0f, -100.0f });
        set_mask_row(in.mask, in.n_kv, in.n_tokens, 2, { -INFINITY, 0.0f, -INFINITY, 1.0f });
        set_mask_row(in.mask, in.n_kv, in.n_tokens, 3, { 0.0f });
        all_ok &= check_case(backend, "boundary-2049", in);
    }

    // 3. ties, repeats, negatives, extreme range and -inf at 4K.
    {
        case_inputs in = make_base(4096, 8, 2048, GGML_TYPE_F16, true);
        const std::vector<float> patterns[8] = {
            { -65504.0f, -100.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 65504.0f },
            { 3.0f, 2.0f, 1.0f, 0.0f, -1.0f, -2.0f, -3.0f },
            { 1.0f, -INFINITY, 1.0f, -INFINITY, 0.0f },
            { 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, -1.0f, -1.0f },
            { -0.5f, -0.25f, -0.125f, -0.0625f },
            { 65504.0f, -65504.0f, 65504.0f, -65504.0f },
            { -INFINITY },
            { 1.0f },
        };
        for (int t = 0; t < in.n_tokens; ++t) set_mask_row(in.mask, in.n_kv, in.n_tokens, t, patterns[t]);
        all_ok &= check_case(backend, "ties-range-neg-inf-4k", in);
    }

    // 4. early-token causal shape: one finite cell + -inf rest -> special -inf filler path.
    {
        case_inputs in = make_base(8192, 12, 2048, GGML_TYPE_F16, true);
        for (int t = 0; t < in.n_tokens; ++t) {
            for (int col = 0; col < in.n_kv; ++col) {
                in.mask[(size_t) t * in.n_kv + col] = (uint16_t) f16(col <= t ? (float) (col % 7) : -INFINITY);
            }
        }
        all_ok &= check_case(backend, "causal-special-fill", in);
    }

    // 5. 32K: candidate path + overflow fallback (all equal) + underflow fallback (high only at
    //    the first 192 sampled keys) + all -inf + random finite.
    {
        case_inputs in = make_base(32768, 6, 2048, GGML_TYPE_F16, true);
        set_mask_row(in.mask, in.n_kv, in.n_tokens, 0, { 0.0f });                 // all equal -> overflow -> fallback
        set_mask_row(in.mask, in.n_kv, in.n_tokens, 1, { -2.0f, -1.0f, 1.0f, 3.0f, 5.0f }); // candidate path
        set_mask_row(in.mask, in.n_kv, in.n_tokens, 2, { -INFINITY });             // all -inf -> special filler
        for (int t = 3; t < 6; ++t) {
            for (int col = 0; col < in.n_kv; ++col) {
                uint32_t h = (uint32_t) (col * 2654435761u + (uint32_t) t * 97u);
                const float v = (float) ((int) ((h >> 16) % 2001) - 1000) * 0.25f;
                in.mask[(size_t) t * in.n_kv + col] = (uint16_t) f16(v);
            }
        }
        // underflow row: only the first 192 sampled keys are high (rank r = 192 at S=16).
        for (int col = 0; col < in.n_kv; ++col) {
            const bool sampled_high = (col % 16 == 0) && (col / 16 < 192);
            in.mask[(size_t) 1 * in.n_kv + col] = (uint16_t) f16(sampled_high ? 100.0f : -100.0f);
        }
        all_ok &= check_case(backend, "32k-mixed-fallback-paths", in);
    }

    // 6. overflow test via tiny cap override (every row overflows -> exact fallback).
    {
        case_inputs in = make_base(8192, 8, 2048, GGML_TYPE_F16, true);
        for (int t = 0; t < in.n_tokens; ++t) {
            for (int col = 0; col < in.n_kv; ++col) {
                uint32_t h = (uint32_t) (col * 40503u + (uint32_t) t * 131u);
                const float v = (float) ((int) ((h >> 16) % 128) - 64);
                in.mask[(size_t) t * in.n_kv + col] = (uint16_t) f16(v);
            }
        }
        in.cap_override = 64;
        all_ok &= check_case(backend, "cap-overflow-fallback", in);
    }

    // 7. chunk boundary: n_tokens > 2048 tests repeated chunk launches.
    {
        case_inputs in = make_base(8192, 2055, 2048, GGML_TYPE_F16, true);
        for (int t = 0; t < in.n_tokens; ++t) {
            for (int col = 0; col < in.n_kv; ++col) {
                uint32_t h = (uint32_t) (col * 2246822519u + (uint32_t) t * 3266489917u);
                const float v = (float) ((int) ((h >> 16) % 64) - 32) * 0.5f;
                in.mask[(size_t) t * in.n_kv + col] = (uint16_t) f16(v);
            }
        }
        all_ok &= check_case(backend, "chunk-boundary-2055-tokens", in);
    }

    // 8. large n_kv boundaries: 131K and 300K.
    {
        case_inputs in = make_base(131072, 4, 2048, GGML_TYPE_F16, true);
        for (int t = 0; t < in.n_tokens; ++t) {
            for (int col = 0; col < in.n_kv; ++col) {
                uint32_t h = (uint32_t) (col * 2654435761u + (uint32_t) t * 17u);
                const float v = (float) ((int) ((h >> 16) % 1024) - 512) * 0.25f;
                in.mask[(size_t) t * in.n_kv + col] = (uint16_t) f16(v);
            }
        }
        all_ok &= check_case(backend, "131k-candidate", in);
    }
    {
        case_inputs in = make_base(300000, 2, 2048, GGML_TYPE_F16, true);
        for (int t = 0; t < in.n_tokens; ++t) {
            for (int col = 0; col < in.n_kv; ++col) {
                uint32_t h = (uint32_t) (col * 1597334677u + (uint32_t) t * 29u);
                const float v = (float) ((int) ((h >> 16) % 512) - 256) * 0.5f;
                in.mask[(size_t) t * in.n_kv + col] = (uint16_t) f16(v);
            }
        }
        all_ok &= check_case(backend, "300k-candidate", in);
    }

    // 10. non-zero random q/k/w (Q8_0 key, the model's cache type) against the generic tile path.
    {
        case_inputs in = make_base(8192, 16, 2048, GGML_TYPE_Q8_0, false);
        for (int t = 0; t < in.n_tokens; ++t) {
            for (int col = 0; col < in.n_kv; ++col) {
                in.mask[(size_t) t * in.n_kv + col] = (uint16_t) f16(col <= (t * 512 + 100) ? 0.0f : -INFINITY);
            }
        }
        all_ok &= check_case(backend, "random-qkw-q8_0", in);
    }

    // 11. r667 decode-width chunked path: random q/k/w Q8_0 at n_tokens 1, 4, 8 (tokens <= 7 take the
    //     warp-cooperative decode sample/filter/merge/sorted-select path; n_tokens 8 is the dense tile).
    for (int nt : { 1, 4, 8 }) {
        case_inputs in = make_base(8192, nt, 2048, GGML_TYPE_Q8_0, false);
        for (int t = 0; t < in.n_tokens; ++t) {
            for (int col = 0; col < in.n_kv; ++col) {
                in.mask[(size_t) t * in.n_kv + col] = (uint16_t) f16(col <= (t * 1000 + 100) ? 0.0f : -INFINITY);
            }
        }
        for (size_t i = 0; i < in.k.size(); ++i) {
            uint32_t h = (uint32_t) (i * 2654435761u + 12345u);
            in.k[i] = (float) ((int) ((h >> 16) % 2001) - 1000) * 0.002f;
        }
        for (size_t i = 0; i < in.q.size(); ++i) {
            uint32_t h = (uint32_t) (i * 2246822519u + 6789u);
            in.q[i] = (float) ((int) ((h >> 16) % 2001) - 1000) * 0.002f;
        }
        for (size_t i = 0; i < in.w.size(); ++i) {
            uint32_t h = (uint32_t) (i * 3266489917u + 111u);
            in.w[i] = (float) ((int) ((h >> 16) % 2001) - 1000) * 0.002f;
        }
        all_ok &= check_case(backend, "random-qkw-q8_0-decode-" + std::to_string(nt), in);
    }

    ggml_backend_free(backend);
    printf("%s\n", all_ok ? "ALL PASS" : "FAILURES");
    return all_ok ? 0 : 1;
}
