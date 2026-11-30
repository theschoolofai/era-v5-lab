// Exact next-token NLL (nats) and covered UTF-8 bytes per document, using the llama.cpp C API.
// Input: the tab-separated file written by prep_data.py: one doc per line as "<slice>\t<id>\t<hex of utf-8 text>"
// Output: JSON lines with per-document results + one summary line (to --out).
// Chunking: each document's text tokens are split into windows of (ctx - n_bos) tokens; each window is
// prefixed with BOS when the vocab adds one; every window is evaluated from an empty KV cache. Scored tokens are all
// text tokens that have a preceding token in the window (so with BOS, every text token is scored). Inkling 2 adds no
// BOS, so the first token of each window has no prediction and is not scored.
// --precision N: significant digits of the doubles in the output (default 6, which is what the A1 files hold; the V1
// and N1 files were made with 17, which is the same code with precision 17).
// Changes against the tool that made the shipped A1/V1/N1 files (none changes a scored value): (1) the padded batch is
// clamped to the context (it could run past n_ctx when ctx is not a multiple of 128), (2) the round trip check compares
// the bytes of the pieces with the document, not only the lengths, (3) the unused per-thread vector is gone.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <string>
#include <thread>
#include <vector>

static std::string unhex(const std::string & h) {
    std::string o; o.reserve(h.size() / 2);
    for (size_t i = 0; i + 1 < h.size(); i += 2) o.push_back((char) strtol(h.substr(i, 2).c_str(), nullptr, 16));
    return o;
}
static std::string json_str(const std::string & s) {
    std::string o = "\"";
    for (char c : s) { if (c == '"' || c == '\\') { o.push_back('\\'); } o.push_back(c); }
    return o + "\"";
}

int main(int argc, char ** argv) {
    std::string model_path, data_path, out_path;
    int ctx = 2048, ngl = 99, nthr = 8, ubatch = 512, max_docs = -1, prec = 6;
    std::vector<llama_model_kv_override> ovr;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto nx = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); } return std::string(argv[++i]); };
        if (a == "-m") model_path = nx();
        else if (a == "--data") data_path = nx();
        else if (a == "--out") out_path = nx();
        else if (a == "-c") ctx = atoi(nx().c_str());
        else if (a == "-ngl") ngl = atoi(nx().c_str());
        else if (a == "-t") nthr = atoi(nx().c_str());
        else if (a == "-ub") ubatch = atoi(nx().c_str());
        else if (a == "--max-docs") max_docs = atoi(nx().c_str());
        else if (a == "--precision") prec = atoi(nx().c_str());
        else if (a == "--override-kv") { // key=int:value (int only; that is all this study needs)
            std::string v = nx(); auto eq = v.find('='); auto col = v.find(':', eq);
            llama_model_kv_override o{}; std::string key = v.substr(0, eq), ty = v.substr(eq + 1, col - eq - 1), val = v.substr(col + 1);
            snprintf(o.key, sizeof(o.key), "%s", key.c_str());
            if (ty == "int") { o.tag = LLAMA_KV_OVERRIDE_TYPE_INT; o.val_i64 = atoll(val.c_str()); }
            else if (ty == "bool") { o.tag = LLAMA_KV_OVERRIDE_TYPE_BOOL; o.val_bool = (val == "true" || val == "1"); }
            else { fprintf(stderr, "unsupported override type %s\n", ty.c_str()); return 2; }
            ovr.push_back(o);
        } else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (model_path.empty() || data_path.empty() || out_path.empty()) { fprintf(stderr, "usage: nll -m model --data file --out file [-c 2048] [-ub 512] [-ngl 99] [-t 8] [--max-docs N] [--precision 6] [--override-kv k=int:v|bool:v]\n"); return 2; }
    { llama_model_kv_override z{}; z.key[0] = 0; ovr.push_back(z); } // terminator

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    mp.kv_overrides = ovr.data();
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const bool add_bos = llama_vocab_get_add_bos(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = ctx; cp.n_batch = ubatch; cp.n_ubatch = ubatch; cp.no_perf = false;
    llama_context * lctx = llama_init_from_model(model, cp);
    if (!lctx) { fprintf(stderr, "ctx failed\n"); return 1; }
    llama_batch_ext * batch = llama_batch_ext_init(lctx);

    std::ifstream in(data_path);
    std::ofstream out(out_path);
    out.precision(prec);
    std::string line;
    double tot_nll = 0; long tot_tok = 0, tot_bytes = 0, tot_text_tokens = 0; int ndocs = 0, n_rt_bad = 0;
    auto t0 = std::chrono::steady_clock::now();
    while (std::getline(in, line)) {
        if (max_docs >= 0 && ndocs >= max_docs) break;
        auto p1 = line.find('\t'), p2 = line.find('\t', p1 + 1);
        std::string slice = line.substr(0, p1), id = line.substr(p1 + 1, p2 - p1 - 1), text = unhex(line.substr(p2 + 1));
        // tokenize without special insertion; BOS is added per window
        std::vector<llama_token> toks(text.size() + 16);
        int n = llama_tokenize(vocab, text.c_str(), text.size(), toks.data(), toks.size(), false, false);
        if (n < 0) { toks.resize(-n); n = llama_tokenize(vocab, text.c_str(), text.size(), toks.data(), toks.size(), false, false); }
        toks.resize(n);
        // bytes covered by each token
        std::vector<int> nb(n);
        std::string rt; rt.reserve(text.size());
        for (int i = 0; i < n; i++) { char buf[256]; int k = llama_token_to_piece(vocab, toks[i], buf, sizeof(buf), 0, false); if (k < 0) { fprintf(stderr, "piece fail\n"); return 1; } nb[i] = k; rt.append(buf, k); }
        bool rt_ok = (rt == text);   // byte-exact: the pieces spell the document
        if (!rt_ok) n_rt_bad++;
        const int nbos = add_bos ? 1 : 0;
        const int win = ctx - nbos;
        double d_nll = 0; long d_tok = 0, d_bytes = 0;
        for (int s = 0; s < n; s += win) {
            int m = std::min(win, n - s);
            std::vector<llama_token> w; if (add_bos) w.push_back(llama_vocab_bos(vocab));
            w.insert(w.end(), toks.begin() + s, toks.begin() + s + m);
            llama_memory_clear(llama_get_memory(lctx), true);
            const int L = (int) w.size();
            for (int b0 = 0; b0 < L; b0 += ubatch) {
                int bn = std::min(ubatch, L - b0);
                // row i predicts w[b0+i+1]; the last token of the window has no target
                int nrow = (b0 + bn < L) ? bn : bn - 1;
                // pad the batch at the END up to a multiple of 128 tokens: causal attention, causal short-conv and per-token
                // MoE routing make earlier outputs independent of later tokens, and it keeps Metal kernel shapes few.
                int bnp = std::min({ubatch, ((bn + 127) / 128) * 128, ctx - b0});   // never past n_ctx
                llama_batch_ext_clear(batch);
                for (int i = 0; i < bnp; i++) {
                    llama_token tk = i < bn ? w[b0 + i] : w[b0 + bn - 1];
                    int idx = llama_batch_ext_add_token(batch, 0, tk);
                    llama_pos pos = b0 + i; llama_batch_ext_set_pos(batch, idx, &pos);
                    llama_batch_ext_set_output_logits(batch, idx, i < nrow);
                }
                if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "decode failed doc %s\n", id.c_str()); return 1; }
                const float * lg = llama_get_logits(lctx);
                std::vector<double> sums(nthr, 0.0);
                auto work = [&](int t) {
                    for (int i = t; i < nrow; i += nthr) {
                        const float * r = lg + (size_t) i * n_vocab;
                        float mx = r[0]; for (int v = 1; v < n_vocab; v++) mx = std::max(mx, r[v]);
                        double se = 0; for (int v = 0; v < n_vocab; v++) se += std::exp((double) (r[v] - mx));
                        llama_token tgt = w[b0 + i + 1];
                        sums[t] += -((double) (r[tgt] - mx) - std::log(se));
                    }
                };
                std::vector<std::thread> th; for (int t = 1; t < nthr; t++) th.emplace_back(work, t); work(0); for (auto & x : th) x.join();
                for (double x : sums) d_nll += x;
                d_tok += nrow;
            }
            // scored tokens in this window are w[1..L-1] (with BOS: all m text tokens; without: m-1)
            for (int i = (add_bos ? 0 : 1); i < m; i++) d_bytes += nb[s + i];
        }
        tot_nll += d_nll; tot_tok += d_tok; tot_bytes += d_bytes; tot_text_tokens += n; ndocs++;
        out << "{\"slice\":" << json_str(slice) << ",\"id\":" << json_str(id) << ",\"doc_bytes\":" << text.size() << ",\"text_tokens\":" << n
            << ",\"scored_tokens\":" << d_tok << ",\"scored_bytes\":" << d_bytes << ",\"nll_nats\":" << d_nll << ",\"roundtrip_ok\":" << (rt_ok ? "true" : "false") << "}\n";
        out.flush();
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "doc %d %s/%s tok=%d  cum_tok=%ld  %.1fs  %.1f tok/s\n", ndocs, slice.c_str(), id.c_str(), n, tot_text_tokens, el, tot_text_tokens / el);
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    out << "{\"summary\":true,\"docs\":" << ndocs << ",\"scored_tokens\":" << tot_tok << ",\"scored_bytes\":" << tot_bytes << ",\"nll_nats\":" << tot_nll
        << ",\"text_tokens\":" << tot_text_tokens << ",\"roundtrip_bad_docs\":" << n_rt_bad << ",\"wall_s\":" << el << ",\"add_bos\":" << (add_bos ? "true" : "false") << ",\"n_vocab\":" << n_vocab << ",\"ctx\":" << ctx << "}\n";
    llama_batch_ext_free(batch); llama_free(lctx); llama_model_free(model);
    return 0;
}
