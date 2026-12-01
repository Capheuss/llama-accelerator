// #119: an early-started token job whose decode then fails must leave the engine's sequence as if it never ran.
// Greedy generation after a prompt, twice: the second time a decode at an existing position (the engine accepts it and
// runs the job, llama.cpp then rejects it) is sent in the middle; both generations must give the same tokens.
// Host, model backend (B = a shared-library host build):
//   g++ -std=c++17 -O1 -Iinclude -Iggml/include soc/tests/early_rollback.cpp -L$B/bin -lllama -lggml -lggml-base \
//       -Wl,-rpath,$B/bin -o early_rollback
//   SOC_ACCEL_BACKEND=model ./early_rollback <model.gguf>     (PASS, and the engine line shows replays=1)
#include "llama.h"
#include <cstdio>
#include <cstring>
#include <vector>
static llama_token greedy(llama_context * ctx, const llama_vocab * vocab) {
    const float * l = llama_get_logits_ith(ctx, -1);
    int best = 0; for (int i = 1; i < llama_vocab_n_tokens(vocab); i++) if (l[i] > l[best]) best = i;
    return best;
}
static int decode1(llama_context * ctx, llama_token t, llama_pos pos) {
    llama_batch b = llama_batch_init(1, 0, 1);
    b.token[0] = t; b.pos[0] = pos; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1; b.n_tokens = 1;
    int rc = llama_decode(ctx, b); llama_batch_free(b); return rc;
}
static std::vector<llama_token> run(llama_context * ctx, const llama_vocab * vocab, const std::vector<llama_token> & prompt, bool bad) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch b = llama_batch_init((int) prompt.size(), 0, 1);
    for (size_t i = 0; i < prompt.size(); i++) { b.token[i] = prompt[i]; b.pos[i] = (llama_pos) i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i + 1 == prompt.size(); }
    b.n_tokens = (int) prompt.size();
    if (llama_decode(ctx, b)) { printf("FAIL prompt decode\n"); return {}; }
    llama_batch_free(b);
    std::vector<llama_token> out;
    llama_pos pos = (llama_pos) prompt.size();
    for (int i = 0; i < 12; i++) {
        llama_token t = greedy(ctx, vocab);
        out.push_back(t);
        if (bad && i == 3) {
            int rc = decode1(ctx, t, pos - 1); // an existing position: the engine accepts it, llama.cpp rejects it
            printf("bad decode at pos %d (expected %d): rc %d\n", pos - 1, pos, rc);
            if (rc == 0) { printf("FAIL: the bad decode was accepted\n"); return {}; }
        }
        if (decode1(ctx, t, pos++)) { printf("FAIL decode\n"); return {}; }
    }
    return out;
}
int main(int argc, char ** argv) {
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 512; cp.n_threads = 1; cp.n_threads_batch = 1;
    llama_context * ctx = llama_init_from_model(model, cp);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const char * text = "Write a short paragraph about rivers.\n";
    std::vector<llama_token> prompt(64);
    int n = llama_tokenize(vocab, text, (int) strlen(text), prompt.data(), 64, true, true); prompt.resize(n);
    auto a = run(ctx, vocab, prompt, false);
    auto b = run(ctx, vocab, prompt, true);
    printf("tokens clean: "); for (auto t : a) printf("%d ", t); printf("\ntokens after the bad decode: "); for (auto t : b) printf("%d ", t); printf("\n");
    printf("%s\n", !a.empty() && a == b ? "PASS: identical" : "FAIL: different");
    llama_free(ctx); llama_model_free(model);
    return !(!a.empty() && a == b);
}
