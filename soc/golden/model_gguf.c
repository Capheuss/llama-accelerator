/* GGUF to the engine's model (#81 Part B). See model_gguf.h. */
#include "model_gguf.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gemv_q8_0.h"

static int rd(FILE * f, void * p, size_t n) {
    return fread(p, 1, n, f) == n;
}

static int skip_value(FILE * f, uint32_t t) {
    static const int sz[] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    if (t == 8) {
        uint64_t n;
        return rd(f, &n, 8) && fseek(f, (long) n, SEEK_CUR) == 0;
    }
    if (t == 9) {
        uint32_t et;
        uint64_t n;
        if (!rd(f, &et, 4) || !rd(f, &n, 8)) {
            return 0;
        }
        for (uint64_t i = 0; i < n; i++) {
            if (!skip_value(f, et)) {
                return 0;
            }
        }
        return 1;
    }
    return t < 13 && fseek(f, sz[t], SEEK_CUR) == 0;
}

static uint64_t tensor_bytes(const soc_gguf_tensor * t) {
    const uint64_t n = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
    return t->type == 0 ? 4 * n : t->type == SOC_FMT_Q4_0 ? n / 32 * 18 : t->type == SOC_FMT_Q8_0 ? n / 32 * 34 : 0;
}

int soc_gguf_load(const char * path, soc_gguf_tensor * out, int max) {
    FILE *   f = fopen(path, "rb");
    char     magic[4];
    uint32_t ver, align = 32;
    uint64_t nt, nkv;
    if (!f || !rd(f, magic, 4) || memcmp(magic, "GGUF", 4) || !rd(f, &ver, 4) || !rd(f, &nt, 8) || !rd(f, &nkv, 8) ||
        nt > (uint64_t) max) {
        if (f) {
            fclose(f);
        }
        return -1;
    }
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl;
        char     key[256] = { 0 };
        uint32_t t;
        if (!rd(f, &kl, 8) || kl >= sizeof(key) || !rd(f, key, kl) || !rd(f, &t, 4)) {
            fclose(f);
            return -1;
        }
        if (!strcmp(key, "general.alignment") && t == 4) {
            rd(f, &align, 4);
        } else if (!skip_value(f, t)) {
            fclose(f);
            return -1;
        }
    }
    uint64_t * offs = calloc(nt ? nt : 1, sizeof(uint64_t));
    int        ok   = offs != NULL;
    for (uint64_t i = 0; ok && i < nt; i++) {
        uint64_t nl;
        uint32_t nd;
        memset(&out[i], 0, sizeof(out[i]));
        out[i].ne[0] = out[i].ne[1] = out[i].ne[2] = out[i].ne[3] = 1;
        ok = rd(f, &nl, 8) && nl < sizeof(out[i].name) && rd(f, out[i].name, nl) && rd(f, &nd, 4) && nd <= 4;
        for (uint32_t d = 0; ok && d < nd; d++) {
            ok = rd(f, &out[i].ne[d], 8);
        }
        ok = ok && rd(f, &out[i].type, 4) && rd(f, &offs[i], 8);
    }
    const long base = (ftell(f) + (long) align - 1) / (long) align * (long) align;
    for (uint64_t i = 0; ok && i < nt; i++) {
        const uint64_t nb = tensor_bytes(&out[i]);
        out[i].data       = nb ? malloc(nb) : NULL;
        ok = out[i].data && fseek(f, base + (long) offs[i], SEEK_SET) == 0 && rd(f, out[i].data, nb);
    }
    free(offs);
    fclose(f);
    return ok ? (int) nt : -1;
}

void soc_gguf_free(soc_gguf_tensor * t, int n) {
    for (int i = 0; i < n; i++) {
        free(t[i].data);
        t[i].data = NULL;
    }
}

const soc_gguf_tensor * soc_gguf_find(const soc_gguf_tensor * t, int n, const char * name) {
    for (int i = 0; i < n; i++) {
        if (!strcmp(t[i].name, name)) {
            return &t[i];
        }
    }
    return NULL;
}

const float * soc_gguf_f32(const soc_gguf_tensor * t, int n, const char * name) {
    const soc_gguf_tensor * x = soc_gguf_find(t, n, name);
    return x && x->type == 0 ? (const float *) (const void *) x->data : NULL;
}

uint8_t * soc_gguf_pack_matrix(const soc_gguf_tensor * t) {
    const uint32_t cols = (uint32_t) t->ne[0], rows = (uint32_t) t->ne[1], nb = cols / 32;
    const size_t   wb   = soc_weight_record_bytes(t->type, cols);
    uint8_t *      rec  = malloc(wb * rows);
    for (uint32_t r = 0; rec && r < rows; r++) {
        if (t->type == SOC_FMT_Q4_0) {
            soc_q4_0_pack_row(cols, (const soc_q4_0_block *) (const void *) (t->data + (size_t) r * nb * 18), rec + r * wb);
        } else {
            soc_gemv_pack_row(cols, (const soc_q8_0_block *) (const void *) (t->data + (size_t) r * nb * 34), rec + r * wb);
        }
    }
    return rec;
}

static int norm(const soc_gguf_tensor * t, int n, const char * name, uint32_t * w) {
    const float * f = soc_gguf_f32(t, n, name);
    for (uint32_t i = 0; f && i < SOC_ENG_DIM; i++) {
        w[i] = soc_eng_nw_from_f32(f[i]);
    }
    return f != NULL;
}

int soc_eng_model_from_gguf(const soc_gguf_tensor * t, int n, soc_eng_model * m) {
    memset(m, 0, sizeof(*m));
    const soc_gguf_tensor * embd = soc_gguf_find(t, n, "token_embd.weight"), *out = soc_gguf_find(t, n, "output.weight");
    if (!embd || !out || (embd->type != SOC_FMT_Q4_0 && embd->type != SOC_FMT_Q8_0) || out->type != embd->type) {
        return -1;
    }
    m->fmt  = embd->type;
    m->embd = soc_gguf_pack_matrix(embd);
    m->wout = soc_gguf_pack_matrix(out);
    int ok  = m->embd && m->wout && norm(t, n, "output_norm.weight", m->out_norm);
    static const char * const mats[] = { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down" };
    for (uint32_t l = 0; ok && l < SOC_ENG_MAX_LAYERS; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", l);
        if (!soc_gguf_find(t, n, nm)) {
            break;
        }
        soc_eng_layer *  L    = &m->layer[l];
        const uint8_t ** mp[] = { &L->wq, &L->wk, &L->wv, &L->wo, &L->wgate, &L->wup, &L->wdown };
        for (int k = 0; ok && k < 7; k++) {
            snprintf(nm, sizeof(nm), "blk.%u.%s.weight", l, mats[k]);
            const soc_gguf_tensor * w = soc_gguf_find(t, n, nm);
            ok                        = w && w->type == m->fmt && (*mp[k] = soc_gguf_pack_matrix(w)) != NULL;
        }
        snprintf(nm, sizeof(nm), "blk.%u.attn_norm.weight", l);
        ok = ok && norm(t, n, nm, L->attn_norm);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_norm.weight", l);
        ok        = ok && norm(t, n, nm, L->ffn_norm);
        m->layers = l + 1;
    }
    if (!ok || m->layers == 0) {
        soc_eng_model_free(m);
        return -1;
    }
    return 0;
}

void soc_eng_model_free(soc_eng_model * m) {
    for (uint32_t l = 0; l < SOC_ENG_MAX_LAYERS; l++) {
        soc_eng_layer * L = &m->layer[l];
        free((void *) L->wq), free((void *) L->wk), free((void *) L->wv), free((void *) L->wo);
        free((void *) L->wgate), free((void *) L->wup), free((void *) L->wdown);
    }
    free((void *) m->embd), free((void *) m->wout);
    memset(m, 0, sizeof(*m));
}
