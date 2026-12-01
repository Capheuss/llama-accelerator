// #119: the engine's next-token prefetch backs off for a sampler that is not greedy. After a prompt, N tokens are
// generated one llama_decode at a time, choosing the argmax (greedy) or the second-best logit (second, which misses
// every prefetched guess); second-greedy is two requests, second-best then greedy, each after its own prompt. The
// tokens go to stdout, one per line. prefetch_backoff.sh runs it and checks the engine's
// counters (stderr at exit) and that prefetch does not change the tokens.
// Host, model backend (B = a shared-library host build):
//   g++ -std=c++17 -O1 -Iinclude -Iggml/include soc/tests/prefetch_backoff.cpp -L$B/bin -lllama -lggml -lggml-base \
//       -Wl,-rpath,$B/bin -o prefetch_backoff
//   SOC_ACCEL_BACKEND=model SOC_ACCEL_PREFETCH=1 ./prefetch_backoff <model.gguf> greedy|second|second-greedy <N>
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static llama_token pick(llama_context * ctx, const llama_vocab * vocab, bool second) {
    const float * l = llama_get_logits_ith(ctx, -1);
    const int     n = llama_vocab_n_tokens(vocab);
    int best = 0, next = -1;
    for (int i = 1; i < n; i++) {
        if (l[i] > l[best]) { next = best; best = i; }
        else if (next < 0 || l[i] > l[next]) { next = i; }
    }
    return second ? next : best;
}

static int decode1(llama_context * ctx, llama_token t, llama_pos pos) {
    llama_batch b = llama_batch_init(1, 0, 1);
    b.token[0] = t; b.pos[0] = pos; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1; b.n_tokens = 1;
    const int rc = llama_decode(ctx, b);
    llama_batch_free(b);
    return rc;
}

int main(int argc, char ** argv) {
    if (argc != 4 || (strcmp(argv[2], "greedy") && strcmp(argv[2], "second") && strcmp(argv[2], "second-greedy"))) {
        fprintf(stderr, "usage: %s <model.gguf> greedy|second|second-greedy <N>\n", argv[0]);
        return 2;
    }
    const int n_gen = atoi(argv[3]);
    std::vector<bool> requests; // per request: second-best tokens
    if (!strcmp(argv[2], "second-greedy")) { requests = { true, false }; }
    else { requests = { !strcmp(argv[2], "second") }; }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.use_extra_bufts = false; // no weight repacking on the host, so the weights stay in host memory for the engine
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { printf("FAIL model load\n"); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 512; cp.n_threads = 1; cp.n_threads_batch = 1;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { printf("FAIL context\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const char * text = "Once upon a time there was a little robot who";
    std::vector<llama_token> prompt(64);
    const int np = llama_tokenize(vocab, text, (int) strlen(text), prompt.data(), (int) prompt.size(), true, false);
    if (np <= 0) { printf("FAIL tokenize\n"); return 1; }
    prompt.resize((size_t) np);
    for (const bool second : requests) {
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch b = llama_batch_init(np, 0, 1);
        for (int i = 0; i < np; i++) { b.token[i] = prompt[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i + 1 == np; }
        b.n_tokens = np;
        if (llama_decode(ctx, b)) { printf("FAIL prompt decode\n"); return 1; }
        llama_batch_free(b);
        llama_pos pos = np;
        for (int i = 0; i < n_gen; i++) {
            const llama_token t = pick(ctx, vocab, second);
            printf("%d\n", t);
            if (decode1(ctx, t, pos++)) { printf("FAIL decode\n"); return 1; }
        }
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
