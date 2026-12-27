#include <string>
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

static std::vector<unsigned char> readf(const char * p, size_t n) {
    std::vector<unsigned char> b(n);
    FILE * f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    if (fread(b.data(), 1, n, f) != n) { fprintf(stderr,"short %s\n",p); exit(1); }
    fclose(f); return b;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);

    auto run = [&](int c, ggml_backend_t be, const char * tag) {
        ggml_init_params params = { 256*1024*1024, nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * q0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 256, 24, 10, 1);
        ggml_tensor * k0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 256, 4, 256, 1);
        ggml_tensor * v0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 256, 4, 256, 1);
        ggml_tensor * m  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, 10);
        ggml_tensor * q = ggml_permute(ctx, q0, 0, 2, 1, 3);
        ggml_tensor * k = ggml_permute(ctx, k0, 0, 2, 1, 3);
        ggml_tensor * v = ggml_permute(ctx, v0, 0, 2, 1, 3);
        ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/16.0f, 0.0f, 0.0f);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        ggml_backend_tensor_set(q0, readf((std::string("/tmp/fa_q_")+std::to_string(c)+".bin").c_str(), 245760).data(), 0, 245760);
        auto kb = readf((std::string("/tmp/fa_k_")+std::to_string(c)+".bin").c_str(), 20480);
        for (int t = 0; t < 10; ++t) ggml_backend_tensor_set(k0, kb.data() + t*2048, t*4*256*2, 2048);
        auto vb = readf((std::string("/tmp/fa_v_")+std::to_string(c)+".bin").c_str(), 20480);
        for (int t = 0; t < 10; ++t) ggml_backend_tensor_set(v0, vb.data() + t*2048, t*4*256*2, 2048);
        std::vector<ggml_fp16_t> mv(2560, 0xFC00);
        for (int qq = 0; qq < 10; ++qq) for (int kk = 0; kk <= qq; ++kk) mv[qq*256+kk] = 0;
        ggml_backend_tensor_set(m, mv.data(), 0, mv.size()*2);
        ggml_backend_graph_compute(be, gf);
        std::vector<float> o(ggml_nelements(out));
        ggml_backend_tensor_get(out, o.data(), 0, o.size()*4);
        std::string fn = std::string("/tmp/repro_out_")+tag+".bin";
        FILE * f = fopen(fn.c_str(), "wb"); fwrite(o.data(), 4, o.size(), f); fclose(f);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };
    run(0, backend, "gpu0");
    run(32, backend, "gpu32");
    ggml_backend_free(backend);
    ggml_backend_free(cpu);
    return 0;
}
