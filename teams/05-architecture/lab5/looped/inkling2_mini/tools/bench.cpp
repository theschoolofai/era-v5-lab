// Speed bench at batch 1 with kv overrides: pp (prompt processing, one ubatch) and tg (token generation) tok/s, N reps.
// The prompt is the first --pp tokens of a text file (tokenized); tg continues greedily (argmax) for --tg tokens.
// Only llama_process + synchronize are timed (argmax is not).
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
using clk = std::chrono::steady_clock;
static double secs(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }
int main(int argc, char ** argv) {
    std::string mp_, text_path; int pp = 512, tg = 128, reps = 3, ngl = 99;
    std::vector<llama_model_kv_override> ovr;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i]; auto nx = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); } return std::string(argv[++i]); };
        if (a == "-m") mp_ = nx(); else if (a == "--text") text_path = nx(); else if (a == "--pp") pp = atoi(nx().c_str());
        else if (a == "--tg") tg = atoi(nx().c_str()); else if (a == "-r") reps = atoi(nx().c_str()); else if (a == "-ngl") ngl = atoi(nx().c_str());
        else if (a == "--override-kv") { std::string v = nx(); auto eq = v.find('='); auto col = v.find(':', eq); llama_model_kv_override o{};
            snprintf(o.key, sizeof(o.key), "%s", v.substr(0, eq).c_str()); std::string ty = v.substr(eq + 1, col - eq - 1), val = v.substr(col + 1);
            if (ty == "int") { o.tag = LLAMA_KV_OVERRIDE_TYPE_INT; o.val_i64 = atoll(val.c_str()); } else { o.tag = LLAMA_KV_OVERRIDE_TYPE_BOOL; o.val_bool = (val == "true"); } ovr.push_back(o); }
    }
    if (mp_.empty() || text_path.empty()) { fprintf(stderr, "usage: bench -m model --text file [--pp 512] [--tg 128] [-r 3] [-ngl 99] [--override-kv k=int:v|bool:v]\n"); return 2; }
    { llama_model_kv_override z{}; ovr.push_back(z); }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = ngl; mp.kv_overrides = ovr.data();
    auto tl = clk::now();
    llama_model * model = llama_model_load_from_file(mp_.c_str(), mp);
    if (!model) return 1;
    double t_load = secs(tl);
    const llama_vocab * vocab = llama_model_get_vocab(model); const int nv = llama_vocab_n_tokens(vocab);
    std::ifstream f(text_path); std::stringstream ss; ss << f.rdbuf(); std::string text = ss.str();
    std::vector<llama_token> toks(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), text.size(), toks.data(), toks.size(), true, false); toks.resize(n);
    if (n < pp) { fprintf(stderr, "text has only %d tokens\n", n); return 1; }
    toks.resize(pp);
    llama_context_params cp = llama_context_default_params(); cp.n_ctx = pp + tg + 8; cp.n_batch = pp; cp.n_ubatch = pp; cp.no_perf = false;
    llama_context * ctx = llama_init_from_model(model, cp); if (!ctx) return 1;
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    auto run = [&](int rep) {
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch_ext_clear(b);
        for (int i = 0; i < pp; i++) { int ix = llama_batch_ext_add_token(b, 0, toks[i]); llama_pos p = i; llama_batch_ext_set_pos(b, ix, &p); llama_batch_ext_set_output_logits(b, ix, i == pp - 1); }
        auto t = clk::now(); if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b)) exit(3); llama_synchronize(ctx); double tpp = secs(t);
        double ttg = 0; llama_token cur;
        { const float * l = llama_get_logits_ith(ctx, -1); cur = std::max_element(l, l + nv) - l; }
        for (int k = 0; k < tg; k++) {
            llama_batch_ext_clear(b); int ix = llama_batch_ext_add_token(b, 0, cur); llama_pos p = pp + k; llama_batch_ext_set_pos(b, ix, &p); llama_batch_ext_set_output_logits(b, ix, true);
            auto t2 = clk::now(); if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b)) exit(3); llama_synchronize(ctx); ttg += secs(t2);
            const float * l = llama_get_logits_ith(ctx, -1); cur = std::max_element(l, l + nv) - l;
        }
        if (rep >= 0) printf("{\"rep\":%d,\"pp_tokens\":%d,\"pp_s\":%.4f,\"pp_tps\":%.3f,\"tg_tokens\":%d,\"tg_s\":%.4f,\"tg_tps\":%.3f}\n", rep, pp, tpp, pp / tpp, tg, ttg, tg / ttg);
        fflush(stdout);
    };
    run(-1); // warmup
    for (int r = 0; r < reps; r++) run(r);
    printf("{\"load_s\":%.2f}\n", t_load);
    llama_batch_ext_free(b); llama_free(ctx); llama_model_free(model); return 0;
}
