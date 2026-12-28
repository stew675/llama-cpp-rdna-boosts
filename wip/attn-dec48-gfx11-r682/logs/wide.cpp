// wide MODEL TEXT: time of one pass of W tokens after P tokens
#include "llama.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>
static void quiet(ggml_log_level, const char *, void *) {}
int main(int c, char ** v) {
    llama_log_set(quiet, nullptr); ggml_backend_load_all(); llama_backend_init();
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    llama_model * m = llama_model_load_from_file(v[1], mp); if (!m) return 1;
    std::string t; { FILE * f = fopen(v[2], "rb"); char b[65536]; size_t r; while ((r = fread(b, 1, sizeof b, f)) > 0) t.append(b, r); fclose(f); }
    const llama_vocab * vo = llama_model_get_vocab(m); std::vector<llama_token> tk(t.size() + 8);
    int n = llama_tokenize(vo, t.data(), t.size(), tk.data(), tk.size(), false, false);
    const int PS[] = {2048, 16000, 48000}; if (n < 48000 + 256) { printf("text %d tokens, too short\n", n); return 1; }
    llama_context_params cp = llama_context_default_params(); cp.n_ctx = 48000 + 512; cp.n_batch = 2048; cp.n_ubatch = 2048;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    llama_context * ctx = llama_init_from_model(m, cp); if (!ctx) { printf("ctx failed\n"); return 1; }
    llama_batch_ext * b = llama_batch_ext_init(ctx); llama_memory_t mem = llama_get_memory(ctx);
    const int W[] = {8,9,12,16,24,32,48,64,96,128,160,191};
    int done = 0;
    for (int P : PS) {
        for (int s = done; s < P; s += 2048) { llama_batch_ext_clear(b); for (int i = s; i < std::min(P, s + 2048); i++) { int x = llama_batch_ext_add_token(b, 0, tk[i]); llama_pos p = i; llama_batch_ext_set_pos(b, x, &p); } if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b)) { printf("prefill failed\n"); return 1; } }
        done = P; llama_synchronize(ctx); printf("P %6d", P);
        for (int w : W) { std::vector<double> d;
            for (int r = 0; r < 40; r++) {
                llama_batch_ext_clear(b);
                for (int j = 0; j < w; j++) { int x = llama_batch_ext_add_token(b, 0, tk[P + j]); llama_pos p = P + j; llama_batch_ext_set_pos(b, x, &p); if (w <= 16 || j == w - 1) llama_batch_ext_set_output_logits(b, x, true); }
                auto t0 = std::chrono::steady_clock::now();
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b)) { printf("decode failed %d\n", w); return 1; }
                llama_synchronize(ctx); if (r >= 10) d.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                llama_memory_seq_rm(mem, 0, P, -1);
            }
            std::sort(d.begin(), d.end()); printf("  %d:%.1f", w, d[d.size()/2]); fflush(stdout); }
        printf("\n");
    }
}
