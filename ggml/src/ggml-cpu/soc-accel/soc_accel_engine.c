// The v3 engine's token job for llama.cpp (#31 step 5): the model image, one job per token, and the
// bookkeeping that keeps the engine's single KV cache in step with llama.cpp's sequences (INTERFACE.md 11.7).
#include "soc_accel_engine.h"
#include "soc_accel.h"

#include "engine.h"
#include "model_gguf.h"
#include "soc_accel_v3.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ENG_MAX_SEQ 256 // LLAMA_MAX_SEQ
// Validate: a token is bad when the relative RMS between the engine's and the CPU's logits exceeds this. Against exact,
// ggml's CPU logits are off by 2.8e-2 to 2.9e-2 and the engine's by 1.7e-4, while broken engines start at 0.19
// (soc/hls/gemv_v3/engine/README.md, full pass vs double).
#define ENG_BAD_REL 0.1

static const void * owner;
static uint32_t     design, vocab;
static bool         on_device;
// Model backend: the golden engine on the host, from the same image the device gets.
static uint8_t *        image;
static soc_eng_model    model;
static soc_eng_tables * tables;
static soc_eng_kv       kv;
static int32_t          logits_x32[SOC_V3_VOCAB];
// hist[s][0 .. hist_n[s]): the tokens llama.cpp holds for sequence s; the KV cache holds held_n of held_seq's.
static int32_t (*hist)[SOC_V3_CTX];
static uint32_t hist_n[ENG_MAX_SEQ];
static int32_t  held_seq = -1;
static uint32_t held_n;
static uint64_t n_tokens, n_replays, n_replayed;
// #119: next-token prefetch. When a generated token's job finishes through finish_token (the logits are being read),
// the greedy argmax of its logits is started at the next position, while the server samples and does its per-token
// work. The next token_begin adopts that job if it asks for exactly that token there; anything else waits for the job
// and drops it. It only writes the KV record at the next position, which is not valid until a token runs there, so a
// dropped job leaves nothing wrong behind. On by default on the device; SOC_ACCEL_PREFETCH=0 turns it off, =1 also on
// the model backend (synchronous there: a test of the bookkeeping, not a speedup).
// A sampler that is not greedy (temperature, logit bias, grammar) mostly misses, and each miss makes the next token wait
// out the dropped job: after PF_MISS_LIMIT misses in a row it stops prefetching, and tries one prefetch every
// PF_REPROBE generated tokens until one hits again (greedy decoding hits, so the benchmark never backs off). Each
// new prompt starts it over (token()).
#define PF_MISS_LIMIT 4
#define PF_REPROBE    64
static bool     prefetch_on = true, prefetch_armed, fused_argmax;
static uint32_t pf_miss_run, pf_skipped;
static uint64_t n_prefetch_backoff;
static float *  cur_out; // the outstanding job's logits destination (NULL: not known yet)
static struct { bool active; int32_t seq, pos, tok; } spec;
static uint64_t n_prefetch, n_prefetch_hit, n_prefetch_miss;
static uint32_t n_norm_rescaled; // #119: norm vectors divided by a power of two to fit the engine's format
static int32_t  last_seq, last_pos; // the token compare() is called for
static uint64_t v_tokens, v_bad, v_top;
static double   v_max_rel;

static int finish(int32_t * greedy);
static bool model_unconverted;

static void print_stats(void) {
    (void) finish(NULL);
    fprintf(stderr, "soc_accel: engine backend=%s design=%u token_jobs=%" PRIu64 " replays=%" PRIu64 " replayed_tokens=%" PRIu64
            " norm_rescaled=%u prefetch=%s prefetched=%" PRIu64 " hits=%" PRIu64 " misses=%" PRIu64 " backed_off=%" PRIu64
            " fused_argmax=%s\n",
            on_device ? "device" : "model", design, n_tokens, n_replays, n_replayed, n_norm_rescaled, prefetch_on ? "on" : "off",
            n_prefetch, n_prefetch_hit, n_prefetch_miss, n_prefetch_backoff, fused_argmax ? "on" : "off");
    if (ggml_soc_accel_get_mode() == GGML_SOC_ACCEL_VALIDATE) {
        fprintf(stderr, "soc_accel: engine validated_tokens=%" PRIu64 " bad_tokens=%" PRIu64 " top1_differs=%" PRIu64 " max_rel_rms=%.3g\n",
                v_tokens, v_bad, v_top, v_max_rel);
    }
}

// Rows x cols of each matrix, as ggml holds them (ne0 = cols); 0 rows: the vocabulary.
static const struct { const char * suffix; int64_t cols, rows; } shapes[] = {
    { "attn_q.weight", SOC_V3_DIM, SOC_V3_DIM }, { "attn_k.weight", SOC_V3_DIM, SOC_V3_DIM },
    { "attn_v.weight", SOC_V3_DIM, SOC_V3_DIM }, { "attn_output.weight", SOC_V3_DIM, SOC_V3_DIM },
    { "ffn_gate.weight", SOC_V3_DIM, SOC_V3_FFN }, { "ffn_up.weight", SOC_V3_DIM, SOC_V3_FFN },
    { "ffn_down.weight", SOC_V3_FFN, SOC_V3_DIM }, { "attn_norm.weight", SOC_V3_DIM, 1 }, { "ffn_norm.weight", SOC_V3_DIM, 1 },
    { "token_embd.weight", SOC_V3_DIM, 0 }, { "output.weight", SOC_V3_DIM, 0 }, { "output_norm.weight", SOC_V3_DIM, 1 },
};

static const char * check_shapes(const struct ggml_soc_accel_engine_tensor * t, int n, uint32_t nv) {
    for (int i = 0; i < n; i++) {
        const char * dot = strncmp(t[i].name, "blk.", 4) ? t[i].name : strchr(t[i].name + 4, '.');
        if (!dot) { return "unexpected tensor name"; }
        if (dot != t[i].name) {
            if (atoi(t[i].name + 4) >= (int) SOC_V3_MAX_LAYERS) { return "more layers than the engine holds"; }
            dot++;
        }
        size_t k = 0;
        while (k < sizeof(shapes) / sizeof(shapes[0]) && strcmp(dot, shapes[k].suffix)) { k++; }
        if (k == sizeof(shapes) / sizeof(shapes[0])) { return "a tensor the engine does not run"; }
        const int64_t rows = shapes[k].rows ? shapes[k].rows : nv;
        if (t[i].ne[0] != shapes[k].cols || t[i].ne[1] != rows || t[i].ne[2] != 1 || t[i].ne[3] != 1 || !t[i].data) {
            return "a tensor shape differs from the engine's (288 wide, FFN 768)";
        }
        if (shapes[k].rows == 1 ? t[i].type != 0 : t[i].type != (int) soc_v3_weight_fmt(design)) {
            return "a tensor's type is not the loaded design's";
        }
    }
    return NULL;
}

static int load(const void * mem, const struct ggml_soc_accel_engine_tensor * t, int n, uint32_t nv, const char ** why) {
    if (owner) { *why = "the engine already serves another context"; return -1; }
    if (ggml_soc_accel_get_mode() == GGML_SOC_ACCEL_OFF) { *why = "SOC_ACCEL=off"; return -1; }
    const char * pf = getenv("SOC_ACCEL_PREFETCH");
    on_device = ggml_soc_accel_on_device();
    prefetch_on = pf && *pf ? strcmp(pf, "0") != 0 : on_device;
    const char * fused = getenv("SOC_ACCEL_FUSED_ARGMAX");
    fused_argmax = on_device && (!fused || strcmp(fused, "0") != 0);
    // #125: SOC_ACCEL_KV_BITS=8 runs the model backend's golden engine with an A8 KV cache (the v4 engine's, HW_CAPS
    // KV8); the device's engine has its own KV records, and the HAL never reads them (INTERFACE.md 11.7)
    const char * kvb = getenv("SOC_ACCEL_KV_BITS");
    if (kvb && *kvb) {
        const int b = atoi(kvb);
        if (on_device) {
            fprintf(stderr, "soc_accel: SOC_ACCEL_KV_BITS=%d ignored: the device's engine keeps its own KV records\n", b);
        } else if (b >= 2 && b <= 16) {
            soc_eng_kv_bits = b;
            fprintf(stderr, "soc_accel: model backend with %d-bit KV records\n", b);
        }
    }
    design    = on_device ? soc_accel_dev_v3_design() : 0;
    if (!on_device && ggml_soc_accel_on_model()) {
        // Model backend: the design whose weight format the model has.
        for (int i = 0; i < n; i++) {
            if (!strcmp(t[i].name, "token_embd.weight")) { design = t[i].type == SOC_FMT_Q4_0 ? SOC_V3_DESIGN_A16Q4 : SOC_V3_DESIGN_A16Q8; }
        }
    }
    if (!design) { *why = "no v3 core with the engine is loaded"; return -1; }
    if (n <= 0) { *why = "no tensors"; return -1; }
    if (nv == 0 || nv > SOC_V3_VOCAB) { *why = "vocabulary larger than the engine's 4,096"; return -1; }
    if ((*why = check_shapes(t, n, nv))) { return -1; }
    soc_gguf_tensor * g = calloc((size_t) n, sizeof(*g));
    if (!g) { *why = "out of memory"; return -1; }
    for (int i = 0; i < n; i++) {
        snprintf(g[i].name, sizeof(g[i].name), "%s", t[i].name);
        g[i].type = (uint32_t) t[i].type;
        for (int d = 0; d < 4; d++) { g[i].ne[d] = (uint64_t) t[i].ne[d]; }
        g[i].data = (uint8_t *) (uintptr_t) t[i].data; // read only
    }
    soc_eng_model m;
    const int packed = soc_eng_model_from_gguf_ex(g, n, &m, &n_norm_rescaled);
    free(g);
    if (packed == -2) { *why = "a norm weight is negative or not finite, which the engine's norm format cannot hold"; return -1; }
    if (packed != 0) { *why = "the model is missing a tensor the engine needs (output.weight is not tied)"; return -1; }
    const size_t bytes = soc_eng_image_bytes(m.fmt, m.layers, nv);
    image              = malloc(bytes);
    const bool built   = image && soc_eng_build_image(&m, design, nv, image, bytes) == bytes;
    const uint32_t layers = m.layers;
    soc_eng_model_free(&m);
    hist = calloc(ENG_MAX_SEQ, sizeof(*hist));
    if (!built || !hist) { *why = "cannot build the model image"; goto fail; }
    if (on_device) {
        if (soc_accel_dev_engine_load(image, (uint32_t) bytes, layers, nv) != 0) { *why = soc_accel_dev_error(); goto fail; }
        free(image);
        image = NULL;
    } else {
        uint32_t parsed_vocab = 0;
        tables = malloc(sizeof(*tables));
        if (!tables || soc_eng_parse_image(image, bytes, design, &model, &parsed_vocab) != SOC_ACCEL_OK) {
            *why = "the model image fails the engine's header checks";
            goto fail;
        }
        soc_eng_tables_init(tables);
        for (uint32_t l = 0; l < layers; l++) {
            kv.k[l] = calloc(SOC_V3_CTX, SOC_V3_KV_RECORD_BYTES);
            kv.v[l] = calloc(SOC_V3_CTX, SOC_V3_KV_RECORD_BYTES);
            if (!kv.k[l] || !kv.v[l]) { *why = "out of memory"; goto fail; } // shortcut: freed at exit
        }
    }
    owner = mem;
    vocab = nv;
    atexit(print_stats);
    return 0;
fail:
    free(image), free(tables), free(hist);
    image = NULL, tables = NULL, hist = NULL;
    return -1;
}

static bool validate(void) { return ggml_soc_accel_get_mode() == GGML_SOC_ACCEL_VALIDATE; }

// #119: the device's token job is asynchronous: run_async starts it and returns; finish() waits for it. Every entry
// point below that reads or changes the engine's state finishes an outstanding job first.
// Finishes the outstanding job; a prefetched one is dropped.
static int finish(int32_t * greedy) {
    const int rc = on_device ? soc_accel_dev_engine_token_finish(greedy) : 0;
    if (spec.active) {
        spec.active = false;
        n_prefetch_miss++;
        pf_miss_run++;
    }
    prefetch_armed = false;
    return rc;
}

// #119: whether to prefetch after this generated token: always while the guesses hit, then (after PF_MISS_LIMIT misses
// in a row) once every PF_REPROBE tokens.
static bool prefetch_backoff_allows(void) {
    if (pf_miss_run < PF_MISS_LIMIT) { return true; }
    if (++pf_skipped >= PF_REPROBE) {
        pf_skipped = 0;
        return true;
    }
    n_prefetch_backoff++;
    return false;
}

// The greedy choice over the converted logits, as common_sampler_greedy_select makes it without biases: the first index
// of the largest value; a NaN anywhere: the scalar rule.
static int32_t argmax_first(const float * v, uint32_t n) {
    uint32_t i = 0;
#if defined(__aarch64__)
    if (n >= 4 && n % 4 == 0) {
        float32x4_t m = vld1q_f32(v);
        for (i = 4; i < n; i += 4) { m = vmaxq_f32(m, vld1q_f32(v + i)); }
        const float mx = vmaxvq_f32(m);
        if (!isnan(mx)) {
            for (i = 0; i < n && v[i] != mx; i++) { }
            return (int32_t) i;
        }
    }
#endif
    int32_t best = 0;
    float   best_l = n ? v[0] : 0.0f;
    for (i = 1; i < n; i++) {
        if (v[i] > best_l) { best = (int32_t) i; best_l = v[i]; }
    }
    return best;
}

static int run(uint32_t tok, uint32_t pos, float * out) {
    n_tokens++;
    if (on_device) { return soc_accel_dev_engine_token(tok, pos, out); }
    soc_eng_forward(&model, tables, &kv, tok, pos, logits_x32, NULL);
    for (uint32_t i = 0; out && i < vocab; i++) { out[i] = soc_v3_logit_to_f32(logits_x32[i]); }
    model_unconverted = out == NULL;
    return 0;
}

static int run_async(uint32_t tok, uint32_t pos, float * out) {
    if (!on_device) { return run(tok, pos, out); }
    n_tokens++;
    cur_out = out;
    return soc_accel_dev_engine_token_start(tok, pos, out);
}

// One token of seq at pos; with async, the last job (the token itself) is left running and finish_token() completes
// it (its logits are in out only then). Replays of earlier tokens always run to completion first.
static void set_out(float * out);

static int token_impl(int32_t seq, int32_t pos, int32_t tok, float * out, const char ** why, bool async) {
    if (spec.active && async && seq == spec.seq && pos == spec.pos && tok == spec.tok && held_seq == seq &&
        held_n == (uint32_t) pos && hist_n[seq] == (uint32_t) pos) {
        // #119: the prefetched job is this token's: adopt it (its logits go to out, or to set_out's)
        spec.active = false;
        n_prefetch_hit++;
        pf_miss_run = 0, pf_skipped = 0;
        n_tokens++;
        cur_out = out;
        if (out) { set_out(out); }
        hist[seq][pos] = tok;
        hist_n[seq]    = (uint32_t) pos + 1;
        held_n         = (uint32_t) pos + 1;
        last_seq = seq, last_pos = pos;
        return 0;
    }
    if (finish(NULL) != 0) { *why = "token job failed"; return -1; }
    if (seq < 0 || seq >= ENG_MAX_SEQ || pos < 0 || pos >= (int32_t) SOC_V3_CTX || tok < 0 || (uint32_t) tok >= vocab) {
        *why = "sequence, position (512 at most) or token outside the engine";
        return -1;
    }
    if ((uint32_t) pos > hist_n[seq]) { *why = "the engine does not know this sequence's earlier tokens"; return -1; }
    // The KV cache must hold seq's tokens 0 .. pos - 1. Positions the held sequence shares are kept.
    uint32_t keep = 0;
    if (held_seq >= 0) {
        const uint32_t lim = held_n < (uint32_t) pos ? held_n : (uint32_t) pos;
        while (keep < lim && (held_seq == seq || hist[held_seq][keep] == hist[seq][keep])) { keep++; }
    }
    held_seq = seq;
    held_n   = keep;
    if (keep < (uint32_t) pos) { n_replays++; }
    for (; held_n < (uint32_t) pos; held_n++, n_replayed++) {
        if (run((uint32_t) hist[seq][held_n], held_n, NULL)) { *why = "token job failed"; return -1; }
    }
    if ((async ? run_async : run)((uint32_t) tok, (uint32_t) pos, out)) { *why = "token job failed"; return -1; }
    hist[seq][pos] = tok;
    hist_n[seq]    = (uint32_t) pos + 1;
    last_seq = seq, last_pos = pos;
    held_n         = (uint32_t) pos + 1;
    return 0;
}

static int token(int32_t seq, int32_t pos, int32_t tok, float * out, const char ** why) {
    // #119: a prompt token (every token of a multi-token batch but its last, which token_begin starts): a new request,
    // so the prefetch backoff starts over; a sampled request does not leave the next greedy one without prefetch
    pf_miss_run = 0, pf_skipped = 0;
    return token_impl(seq, pos, tok, out, why, false);
}
static int token_begin(int32_t seq, int32_t pos, int32_t tok, float * out, const char ** why) {
    return token_impl(seq, pos, tok, out, why, true);
}
// #119: the destination of the token begun with out NULL (token_begin): set while its job runs, or converted now if it
// has finished. The model backend's run() keeps the last token's X32 logits in logits_x32.
static void set_out(float * out) {
    if (on_device) {
        if (spec.active) { return; } // a prefetched job is no token's yet: nothing to give its logits to
        cur_out = out;
        (void) soc_accel_dev_engine_set_out(out);
        return;
    }
    if (spec.active) { return; }
    cur_out = out;
    if (!model_unconverted || !out) { return; }
    model_unconverted = false;
    for (uint32_t i = 0; i < vocab; i++) { out[i] = soc_v3_logit_to_f32(logits_x32[i]); }
}

static int finish_token(const char ** why) {
    float * const out = cur_out;
    const bool prefetch = prefetch_armed && prefetch_on && out && last_pos + 1 < (int32_t) SOC_V3_CTX &&
                          held_seq == last_seq && held_n == (uint32_t) last_pos + 1 && prefetch_backoff_allows();
    int32_t next = -1;
    if (finish(prefetch && fused_argmax ? &next : NULL) != 0) { *why = "token job failed"; return -1; }
    // #119: the next token's job, while the server samples this one
    if (prefetch) {
        if (next < 0) { next = argmax_first(out, vocab); }
        int rc;
        if (on_device) {
            rc = soc_accel_dev_engine_token_start((uint32_t) next, (uint32_t) last_pos + 1, NULL);
        } else {
            rc = run((uint32_t) next, (uint32_t) last_pos + 1, NULL);
            n_tokens--; // counted when adopted
        }
        if (rc == 0) {
            spec.active = true;
            spec.seq = last_seq, spec.pos = last_pos + 1, spec.tok = next;
            n_prefetch++;
        }
    }
    return 0;
}

// #119: the token just begun is a generated one (llama_decode's single-token path): prefetch after it
static void allow_prefetch(void) { prefetch_armed = true; }

static void compare(const float * e, const float * c, uint32_t n) {
    double d2 = 0, c2 = 0, dmax = 0;
    uint32_t te = 0, tc = 0;
    for (uint32_t i = 0; i < n; i++) {
        const double d = (double) e[i] - (double) c[i];
        d2 += d * d;
        c2 += (double) c[i] * (double) c[i];
        dmax = fabs(d) > dmax || isnan(d) ? fabs(d) : dmax;
        te = e[i] > e[te] ? i : te;
        tc = c[i] > c[tc] ? i : tc;
    }
    const double rel = c2 > 0 ? sqrt(d2 / c2) : sqrt(d2);
    v_tokens++;
    v_top += te != tc;
    if (!(rel <= ENG_BAD_REL)) { // NaN counts as bad
        v_bad++;
        // Enough to tell a real error from a small-magnitude token: the CPU logits' RMS sets the scale, and each
        // side's margin of its top token over the other side's shows whether the ranking was at stake.
        fprintf(stderr, "soc_accel: engine bad token: seq %d pos %d rel_rms %.3g cpu_rms %.3g max_abs_diff %.3g top engine %u (%.4g over %u) "
                "cpu %u (%.4g over %u)\n", last_seq, last_pos, rel, n ? sqrt(c2 / n) : 0.0, dmax, te, (double) e[te] - (double) e[tc], tc, tc,
                (double) c[tc] - (double) c[te], te);
    }
    v_max_rel = rel > v_max_rel || isnan(rel) ? rel : v_max_rel;
}

// Sequence edits apply only to the engine's context, and only once it has one.
static bool mine(const void * mem) { return owner && mem == owner; }

static void truncate_seq(int32_t s, uint32_t n) {
    if (hist_n[s] > n) { hist_n[s] = n; }
    if (s == held_seq && held_n > n) { held_n = n; }
}

static void seq_rm(const void * mem, int32_t seq, int32_t p0, int32_t p1) {
    if (!mine(mem)) { return; }
    (void) finish(NULL);
    // Tokens from p0 on are gone or no longer contiguous; a later job past p0 needs them and fails loudly.
    const uint32_t from = p0 < 0 ? 0 : (uint32_t) p0;
    (void) p1;
    for (int32_t s = 0; s < ENG_MAX_SEQ; s++) {
        if (seq < 0 || s == seq) { truncate_seq(s, from); }
    }
}

static void set_history(int32_t seq, const int32_t * t, uint32_t n) {
    if (!hist || seq < 0 || seq >= ENG_MAX_SEQ) { return; }
    (void) finish(NULL);
    if (n > SOC_V3_CTX) { n = 0; } // longer than the engine runs: unknown
    if (seq == held_seq) {
        uint32_t same = 0;
        while (same < held_n && same < n && hist[seq][same] == t[same]) { same++; }
        held_n = same;
    }
    memmove(hist[seq], t, n * sizeof(*t));
    hist_n[seq] = n;
}

static void seq_cp(const void * mem, int32_t src, int32_t dst, int32_t p0, int32_t p1) {
    if (!mine(mem) || src < 0 || src >= ENG_MAX_SEQ || dst < 0 || dst >= ENG_MAX_SEQ || src == dst) { return; }
    (void) finish(NULL);
    if (p0 <= 0 && p1 < 0) {
        set_history(dst, hist[src], hist_n[src]);
    } else {
        truncate_seq(dst, 0); // a partial copy: dst's tokens are no longer known
    }
}

static void seq_keep(const void * mem, int32_t seq) {
    if (!mine(mem)) { return; }
    (void) finish(NULL);
    for (int32_t s = 0; s < ENG_MAX_SEQ; s++) {
        if (s != seq) { truncate_seq(s, 0); }
    }
}

static void seq_forget(const void * mem, int32_t seq) { seq_rm(mem, seq, 0, -1); }

static uint32_t history(int32_t seq, const int32_t ** t) {
    // no finish(): hist is up to date once a job has started, and a prefetched job must survive llama_decode's read here
    if (!hist || seq < 0 || seq >= ENG_MAX_SEQ) { *t = NULL; return 0; }
    *t = hist[seq];
    return hist_n[seq];
}

static const struct ggml_soc_accel_engine_api api = {
    load, validate, token, compare, seq_rm, seq_cp, seq_keep, seq_forget, history, set_history, token_begin, finish_token,
    set_out, allow_prefetch,
};
const struct ggml_soc_accel_engine_api * ggml_soc_accel_get_engine_api(void) { return &api; }
