// The engine's sequence bookkeeping (soc_accel_engine.c, INTERFACE.md 11.7) against a stub device that logs
// each token job: which jobs replay, which positions are kept, and which requests are refused.
#include "../ggml/src/ggml-cpu/soc-accel/soc_accel_engine.c"
#undef NDEBUG
#include <assert.h>

static struct { uint32_t tok, pos; bool out; } calls[64];
static int n_calls;
static int32_t stub_greedy = -1;
enum ggml_soc_accel_mode ggml_soc_accel_get_mode(void) { return GGML_SOC_ACCEL_VALIDATE; }
bool ggml_soc_accel_on_device(void) { return true; }
bool ggml_soc_accel_on_model(void) { return false; }
const char * soc_accel_dev_error(void) { return "stub"; }
uint32_t soc_accel_dev_v3_design(void) { return SOC_V3_DESIGN_A16Q4; }
int soc_accel_dev_engine_load(const void * i, uint32_t b, uint32_t l, uint32_t v) { (void) i; (void) b; (void) l; (void) v; return 0; }
int soc_accel_dev_engine_token(uint32_t tok, uint32_t pos, float * out) {
    assert(n_calls < 64);
    calls[n_calls].tok = tok, calls[n_calls].pos = pos, calls[n_calls].out = out != NULL;
    n_calls++;
    if (out) { out[0] = (float) tok; }
    return 0;
}
int soc_accel_dev_engine_token_start(uint32_t tok, uint32_t pos, float * out) {
    return soc_accel_dev_engine_token(tok, pos, out);
}
int soc_accel_dev_engine_token_finish(int32_t * greedy) {
    if (greedy) { *greedy = stub_greedy; }
    return 0;
}
int soc_accel_dev_engine_set_out(float * out) {
    if (out) { out[0] = (float) calls[n_calls - 1].tok; }
    return 0;
}

// Runs one token and checks the jobs it caused: replays (no output) then the token itself.
static void step(int32_t seq, int32_t pos, int32_t tok, const char * replays) {
    float out[1] = { -1 };
    const char * why = NULL;
    n_calls = 0;
    assert(token(seq, pos, tok, out, &why) == 0 && !why && out[0] == (float) tok);
    const int n = (int) strlen(replays);
    assert(n_calls == n + 1);
    for (int i = 0; i < n; i++) {
        assert(calls[i].tok == (uint32_t) replays[i] && calls[i].pos == (uint32_t) (pos - n + i) && !calls[i].out);
    }
    assert(calls[n].tok == (uint32_t) tok && calls[n].pos == (uint32_t) pos && calls[n].out);
}

static void refused(int32_t seq, int32_t pos) {
    const char * why = NULL;
    n_calls = 0;
    assert(token(seq, pos, 'z', NULL, &why) == -1 && why && n_calls == 0);
}

int main(void) {
    static int dummy;
    const void * mem = &dummy, * other = &n_calls;
    owner = mem, vocab = 256, on_device = true;
    hist = calloc(ENG_MAX_SEQ, sizeof(*hist));
    assert(hist);
    // seq 0: A B C D. Then seq 1 (another slot): A B X, written over the cache.
    for (int p = 0; p < 4; p++) { step(0, p, "ABCD"[p], ""); }
    for (int p = 0; p < 3; p++) { step(1, p, "ABX"[p], ""); }
    // back to seq 0: A B are shared and kept, C D replayed, then E
    step(0, 4, 'E', "CD");
    assert(n_replays == 1 && n_replayed == 2);
    // a rewind (llama.cpp dropped tokens): nothing to replay, the rest is simply overwritten
    step(0, 2, 'Y', "");
    // a position past the known tokens is refused, and so is one past a removal
    refused(0, 7);
    seq_rm(mem, 0, 1, -1);
    refused(0, 2);
    // seq_cp: seq 2 gets seq 1's tokens; seq 0 still holds A at 0, so B and X replay
    seq_cp(mem, 1, 2, -1, -1);
    step(2, 3, 'Z', "BX");
    // another context's edits are not the engine's
    seq_rm(other, -1, -1, -1);
    const int32_t * t = NULL;
    assert(history(2, &t) == 4 && t[0] == 'A' && t[3] == 'Z');
    // a restored history that differs from what the cache holds: from the first difference on, replayed
    const int32_t restored[3] = { 'A', 'B', 'Q' };
    set_history(2, restored, 3);
    step(2, 3, 'W', "Q");
    // a partial copy, seq_keep and seq_forget leave no known tokens
    seq_cp(mem, 2, 3, 1, 3);
    refused(3, 1);
    seq_keep(mem, 2);
    refused(1, 1);
    step(2, 4, 'V', "");
    seq_forget(mem, 2);
    refused(2, 1);
    step(2, 0, 'A', ""); // a new prompt starts at 0
    // limits
    refused(-1, 0);
    refused(0, (int32_t) SOC_V3_CTX);
    // validate: the same logits are clean; logits far apart are bad and NaN is bad
    float a[4] = { 1, 2, 3, 4 }, b[4] = { 1, 2, 3, 4 }, c[4] = { 4, 3, 2, 1 }, d[4] = { NAN, 0, 0, 0 };
    compare(a, b, 4);
    assert(v_tokens == 1 && v_bad == 0 && v_top == 0);
    compare(c, b, 4); /* logged: seq 2 pos 0, the last token run */
    assert(v_tokens == 2 && v_bad == 1 && v_top == 1 && last_seq == 2 && last_pos == 0);
    compare(d, b, 4);
    assert(v_bad == 2);
    float logits[256] = { 0 };
    const char * why = NULL;
    n_calls = 0;
    fused_argmax = true;
    stub_greedy = 7;
    assert(token_begin(2, 1, 'B', logits, &why) == 0);
    allow_prefetch();
    assert(finish_token(&why) == 0);
    assert(n_calls == 2 && calls[1].pos == 2 && calls[1].tok == 7 && !calls[1].out);
    assert(logits[0] == (float) 'B' && spec.active);
    free(hist);
    puts("engine bookkeeping: shared prefix kept, replay, rewind, unknown prefix refused, seq_rm/cp/keep/forget, restore, owner, validate PASS");
    return 0;
}
