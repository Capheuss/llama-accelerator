/* A16 vector files from #104's capture (#81): the same weights, with the activations taken from the
 * whole-model F32 reference tensors and converted by soc_a16_from_f32, as the no-quantizer path sees them.
 *
 *   make_a16_vectors IN_PHASE_DIR OUT_DIR
 *
 * IN_PHASE_DIR is one <model>/<prompt>/{pp,dec0} directory (its *.bin and ref/). Each GEMV's input
 * tensor: q/k/v attn_norm, o kqv_out, gate/up ffn_norm, down ffn_swiglu, output result_norm. A file's
 * vectors are the tensor's first or last tokens (prompt processing keeps only the last token after the
 * last layer's attention): the ones whose values the file's own Q8_0 activations dequantize to within
 * half a quantization step, which also checks the mapping. Writes SOCGEMV2 files with act_fmt A16: exact
 * results (soc_gemv_exact_job_act) and the double-precision order as the CPU reference. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dirent.h>

#include "gemv_exact.h"
#include "gemv_q8_0.h"

static void * xmalloc(size_t n) {
    void * p = calloc(1, n ? n : 1);
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    return p;
}

/* "blk.L.attn_q.weight.bin" -> "attn_norm-L"; NULL if not a known matrix. */
static int input_tensor(const char * file, char * out, size_t n) {
    static const struct {
        const char * w;
        const char * in;
    } map[] = { { "attn_q", "attn_norm" },   { "attn_k", "attn_norm" }, { "attn_v", "attn_norm" },
                { "attn_output", "kqv_out" }, { "ffn_gate", "ffn_norm" }, { "ffn_up", "ffn_norm" },
                { "ffn_down", "ffn_swiglu" } };
    if (!strcmp(file, "output.weight.bin")) {
        snprintf(out, n, "result_norm");
        return 1;
    }
    int  layer;
    char w[64];
    if (sscanf(file, "blk.%d.%63[^.].weight.bin", &layer, w) != 2) {
        return 0;
    }
    for (size_t i = 0; i < sizeof(map) / sizeof(map[0]); i++) {
        if (!strcmp(w, map[i].w)) {
            snprintf(out, n, "%s-%d", map[i].in, layer);
            return 1;
        }
    }
    return 0;
}

static int tensor_shape(const char * dir, const char * name, long * ne0, long * ne1) {
    char path[4096], line[256], nm[128];
    snprintf(path, sizeof(path), "%s/ref/shapes.txt", dir);
    FILE * f = fopen(path, "r");
    long   a, b, c, d;
    int    found = 0;
    while (f && fgets(line, sizeof(line), f)) {
        if (sscanf(line, "%127s %ld %ld %ld %ld", nm, &a, &b, &c, &d) == 5 && !strcmp(nm, name)) {
            *ne0 = a, *ne1 = b * c * d, found = 1;
        }
    }
    if (f) {
        fclose(f);
    }
    return found;
}

/* Q8_0 record dequantizes to x within half a step (plus FP16 rounding of the scale). */
static int matches(uint32_t cols, const uint8_t * rec, const float * x) {
    const int8_t * q = (const int8_t *) (rec + SOC_ACCEL_SCALE_BYTES(cols));
    for (uint32_t b = 0; b < cols / SOC_ACCEL_BLOCK; b++) {
        const float d = soc_fp16_to_fp32((uint16_t) (rec[2 * b] | (rec[2 * b + 1] << 8)));
        for (uint32_t j = 0; j < SOC_ACCEL_BLOCK; j++) {
            const uint32_t i = SOC_ACCEL_BLOCK * b + j;
            if (fabs((double) q[i] * d - x[i]) > 0.5 * fabs(d) + 1e-3 * fabs(x[i]) + 1e-30) {
                return 0;
            }
        }
    }
    return 1;
}

static int convert(const char * in_dir, const char * out_dir, const char * file) {
    char tensor[128], path[4096];
    if (!input_tensor(file, tensor, sizeof(tensor))) {
        printf("FAIL %s: no input tensor known for this matrix\n", file);
        return 0;
    }
    snprintf(path, sizeof(path), "%s/%s", in_dir, file);
    FILE *               f = fopen(path, "rb");
    soc_gemv_vec2_header h;
    if (!f || fread(&h, sizeof(h), 1, f) != 1 || memcmp(h.magic, SOC_GEMV_VEC2_MAGIC, 8) || h.act_fmt != SOC_ACT_Q8_0 ||
        !soc_weight_record_bytes(h.fmt, h.cols) || h.vecs == 0 || h.vecs > SOC_ACCEL_MAX_VECS) {
        printf("FAIL %s: not a Q8_0-activation SOCGEMV2 file\n", path);
        if (f) {
            fclose(f);
        }
        return 0;
    }
    const size_t wb = soc_weight_record_bytes(h.fmt, h.cols), qb = SOC_ACCEL_RECORD_BYTES(h.cols);
    const size_t ab = SOC_A16_RECORD_BYTES(h.cols);
    uint8_t *    W  = xmalloc((size_t) h.rows * wb);
    uint8_t *    Q  = xmalloc(h.vecs * qb);
    int          ok = fread(W, wb, h.rows, f) == h.rows && fread(Q, qb, h.vecs, f) == h.vecs;
    fclose(f);
    long ne0 = 0, ne1 = 0;
    ok = ok && tensor_shape(in_dir, tensor, &ne0, &ne1) && ne0 == (long) h.cols && ne1 >= (long) h.vecs;
    float * X = xmalloc((size_t) (ne1 > 0 ? ne1 : 1) * h.cols * sizeof(float));
    if (ok) {
        snprintf(path, sizeof(path), "%s/ref/%s.f32", in_dir, tensor);
        FILE * t = fopen(path, "rb");
        ok       = t && fread(X, sizeof(float) * h.cols, (size_t) ne1, t) == (size_t) ne1;
        if (t) {
            fclose(t);
        }
    }
    if (!ok) {
        printf("FAIL %s: cannot read it or its input tensor %s\n", file, tensor);
        free(W), free(Q), free(X);
        return 0;
    }
    /* first or last tokens: the ones the file's activations came from */
    long first = -1;
    for (int k = 0; k < 2 && first < 0; k++) {
        const long s = k == 0 ? 0 : ne1 - h.vecs;
        int        all = 1;
        for (uint32_t v = 0; v < h.vecs && all; v++) {
            all = matches(h.cols, Q + v * qb, X + (size_t) (s + v) * h.cols);
        }
        first = all ? s : -1;
    }
    if (first < 0) {
        printf("FAIL %s: no tokens of %s (%ld) match the file's activations\n", file, tensor, ne1);
        free(W), free(Q), free(X);
        return 0;
    }
    uint8_t * A = xmalloc(h.vecs * ab);
    for (uint32_t v = 0; v < h.vecs; v++) {
        soc_a16_from_f32(h.cols, X + (size_t) (first + v) * h.cols, A + v * ab);
    }
    const size_t stride = SOC_GEMV_RES_STRIDE(h.rows), n = (size_t) h.rows * h.vecs;
    float *      R = xmalloc(h.vecs * stride * sizeof(float));
    float *      E = xmalloc(n * sizeof(float));
    float *      C = xmalloc(n * sizeof(float));
    soc_gemv_exact_job_act(h.fmt, SOC_ACT_A16, h.rows, h.cols, h.vecs, W, A, R);
    for (uint32_t v = 0; v < h.vecs; v++) {
        for (uint32_t r = 0; r < h.rows; r++) {
            E[(size_t) v * h.rows + r] = R[v * stride + r];
            C[(size_t) v * h.rows + r] = (float) soc_gemv_row_a16_double(h.fmt, h.cols, W + r * wb, A + v * ab);
        }
    }
    h.act_fmt = SOC_ACT_A16;
    snprintf(path, sizeof(path), "%s/%s", out_dir, file);
    FILE * o = fopen(path, "wb");
    ok       = o && fwrite(&h, sizeof(h), 1, o) == 1 && fwrite(W, wb, h.rows, o) == h.rows &&
         fwrite(A, ab, h.vecs, o) == h.vecs && fwrite(E, sizeof(float), n, o) == n && fwrite(C, sizeof(float), n, o) == n;
    ok = (o && fclose(o) == 0) && ok;
    printf("%s %s: %s x A16 %u x %u, %u vec(s) from %s tokens %ld..%ld\n", ok ? "ok  " : "FAIL", file,
           h.fmt == SOC_FMT_Q8_0 ? "Q8_0" : "Q4_0", h.rows, h.cols, h.vecs, tensor, first, first + h.vecs - 1);
    free(W), free(Q), free(X), free(A), free(R), free(E), free(C);
    return ok;
}

static int by_name(const void * a, const void * b) {
    return strcmp(*(char * const *) a, *(char * const *) b);
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s IN_PHASE_DIR OUT_DIR\n", argv[0]);
        return 2;
    }
    DIR * d = opendir(argv[1]);
    if (!d) {
        perror(argv[1]);
        return 2;
    }
    char ** names = NULL;
    size_t  n = 0, bad = 0;
    for (struct dirent * e; (e = readdir(d));) {
        const size_t l = strlen(e->d_name);
        if (l > 4 && !strcmp(e->d_name + l - 4, ".bin")) {
            names      = realloc(names, (n + 1) * sizeof(*names));
            names[n++] = strdup(e->d_name);
        }
    }
    closedir(d);
    qsort(names, n, sizeof(*names), by_name);
    for (size_t i = 0; i < n; i++) {
        bad += !convert(argv[1], argv[2], names[i]);
        free(names[i]);
    }
    free(names);
    printf("%zu files, %zu failed\nRESULT: %s\n", n, bad, bad || !n ? "FAIL" : "PASS");
    return bad || !n;
}
