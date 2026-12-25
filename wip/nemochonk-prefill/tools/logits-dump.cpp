// WIP NemoChonk prefill campaign (STEP 1) measurement harness: prefill a long prompt file and dump
// the final token's logits as raw float32.  Used for the dense-vs-sparse logits/KLD comparison at
// depths where llama-perplexity's --kl-divergence-base is too large to hold.
#include "llama.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static void usage(const char * prog) {
    printf("usage: %s -m model.gguf -f prompt.txt -o logits.bin [-c ctx] [-b batch] [-ub ubatch] [-ngl N] [-ncmoe N]\n", prog);
}

int main(int argc, char ** argv) {
    std::string model_path, prompt_path, out_path;
    int n_ctx_arg = 0, n_batch = 8192, n_ubatch = 8192, ngl = 99, ncmoe = 40;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char * name) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", name); exit(2); }
            return argv[++i];
        };
        if (a == "-m") model_path = need("-m");
        else if (a == "-f") prompt_path = need("-f");
        else if (a == "-o") out_path = need("-o");
        else if (a == "-c") n_ctx_arg = atoi(need("-c"));
        else if (a == "-b") n_batch = atoi(need("-b"));
        else if (a == "-ub") n_ubatch = atoi(need("-ub"));
        else if (a == "-ngl") ngl = atoi(need("-ngl"));
        else if (a == "-ncmoe") ncmoe = atoi(need("-ncmoe"));
        else { usage(argv[0]); return 2; }
    }
    if (model_path.empty() || prompt_path.empty() || out_path.empty()) {
        usage(argv[0]);
        return 2;
    }

    std::ifstream pf(prompt_path, std::ios::binary);
    if (!pf) { fprintf(stderr, "cannot open prompt %s\n", prompt_path.c_str()); return 2; }
    std::string prompt((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    mparams.host_experts_mode = LLAMA_HOST_EXPERTS_MODE_AUTO;
    mparams.host_experts_limit_gib = 0; // -lme auto
    mparams.n_cpu_moe_from_end = ncmoe;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const int n_prompt = -llama_tokenize(vocab, prompt.c_str(), prompt.size(), nullptr, 0, true, true);
    if (n_prompt <= 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
    std::vector<llama_token> tokens(n_prompt);
    if (llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens.data(), n_prompt, true, true) < 0) {
        fprintf(stderr, "tokenize fill failed\n");
        return 1;
    }
    fprintf(stderr, "prompt tokens = %d\n", n_prompt);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = n_ctx_arg > 0 ? n_ctx_arg : n_prompt + 1024;
    cparams.n_batch         = n_batch;
    cparams.n_ubatch        = n_ubatch;
    cparams.n_threads       = 8;
    cparams.n_threads_batch = 8;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k          = GGML_TYPE_Q8_0;
    cparams.type_v          = GGML_TYPE_Q8_0;
    cparams.no_perf         = true;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "context init failed\n"); return 1; }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    int n_pos = 0;
    while (n_pos < n_prompt) {
        const int n = std::min(n_ubatch, n_prompt - n_pos);
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[n_pos + i]);
            const llama_pos pos = n_pos + i;
            llama_batch_ext_set_pos(batch, idx, &pos);
        }
        const bool last_chunk = n_pos + n == n_prompt;
        if (last_chunk) {
            llama_batch_ext_set_output_logits(batch, n - 1, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            fprintf(stderr, "decode failed at pos %d n %d\n", n_pos, n);
            return 1;
        }
        n_pos += n;
        fprintf(stderr, "prefilled %d / %d\n", n_pos, n_prompt);
    }

    const int n_vocab = llama_vocab_n_tokens(vocab);
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) { fprintf(stderr, "no logits returned\n"); return 1; }
    std::ofstream out(out_path, std::ios::binary);
    if (!out) { fprintf(stderr, "cannot open output %s\n", out_path.c_str()); return 1; }
    out.write(reinterpret_cast<const char *>(logits), size_t(n_vocab) * sizeof(float));
    out.close();
    fprintf(stderr, "wrote %d logits to %s\n", n_vocab, out_path.c_str());

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
