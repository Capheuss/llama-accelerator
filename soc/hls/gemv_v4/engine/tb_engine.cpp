/* Testbench of the HLS engine (#81 Part B) with a design's core (A16Q4 by default): real prompt tokens
 * through the design's top level (soc_gemv, FLAGS = SOC_V3_FLAG_TOKEN) and through the golden soc_eng_forward, from the same model image, and
 * every token's logits and K and V records must be bit exact. Then the header checks.
 *
 *   tb_engine MODEL.gguf RUN_DIR [N]
 *     MODEL.gguf  a model of the design's format (accel-lm-5M-QAT-Q4_0.gguf for A16Q4)
 *     RUN_DIR     one of #104's <model>/<prompt> directories: its run.txt gives the prompt's tokens
 *     N           tokens to run (default 8; positions 0 .. N-1)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "engine_core.h"
#include "model_gguf.h"
#include "soc_gemv.h"

/* The token job through the design's top level, as the board runs it (and as co-simulation must). */
/* #125: the weight reader's master (memw) gets its own copy of the memory, as co-simulation copies each
 * m_axi port's array in and out separately; the model image, all it reads, never changes. */
static std::vector<soc_beat_t> g_memw;

static uint32_t token_job(std::vector<soc_beat_t> & mem, uint32_t token, uint32_t pos, uint32_t img, uint32_t kv, uint32_t lg) {
    uint32_t ver = 0, caps = 0;
    if (g_memw.size() != mem.size()) {
        g_memw = mem;
    }
    const uint32_t rc = soc_gemv(mem.data(), token, pos, img, kv, lg, 0, 0, SOC_V3_FLAG_TOKEN, 1, &ver, &caps, g_memw.data());
    if (ver != SOC_V3_VERSION || !(caps & SOC_V3_CAP_ENGINE)) {
        printf("FAIL identity: HW_VERSION 0x%08x HW_CAPS 0x%08x\n", ver, caps);
        return 0xffffffffu;
    }
    return rc;
}

static int g_fail, g_checks;

static void check(bool ok, const char * what) {
    g_checks++;
    if (!ok) {
        g_fail++;
    }
    printf("%-4s %s\n", ok ? "ok" : "FAIL", what);
}

static void put(std::vector<soc_beat_t> & mem, uint64_t addr, const uint8_t * p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        mem[(addr + i) / 16](8 * ((addr + i) % 16) + 7, 8 * ((addr + i) % 16)) = p[i];
    }
}

static uint8_t get(const std::vector<soc_beat_t> & mem, uint64_t a) {
    return (uint8_t) mem[a / 16](8 * (a % 16) + 7, 8 * (a % 16)).to_uint();
}

static uint32_t tokens(const char * run_dir, uint32_t * tok, uint32_t max) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/run.txt", run_dir);
    FILE *   f = fopen(path, "r");
    char     line[16384];
    uint32_t n = 0;
    while (f && fgets(line, sizeof(line), f)) {
        if (!strncmp(line, "tokens ", 7)) {
            char * p = line + 7, *e;
            for (unsigned long v; n < max && (v = strtoul(p, &e, 10), e != p); p = e) {
                tok[n++] = (uint32_t) v;
            }
        }
    }
    if (f) {
        fclose(f);
    }
    return n;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL.gguf RUN_DIR [N]\n", argv[0]);
        return 2;
    }
    const uint32_t         N = argc > 3 ? (uint32_t) atoi(argv[3]) : 8;
    static soc_gguf_tensor ts[64];
    const int              nt = soc_gguf_load(argv[1], ts, 64);
    static soc_eng_model   M, MI;
    if (nt <= 0 || soc_eng_model_from_gguf(ts, nt, &M) != 0 || M.fmt != core_fmt()) {
        printf("FAIL cannot load %s as a model of this design's format\n", argv[1]);
        return 1;
    }
    uint32_t tok[SOC_V3_CTX];
    const uint32_t ntok = tokens(argv[2], tok, SOC_V3_CTX);
    if (ntok < N) {
        printf("FAIL %s has %u tokens, %u asked\n", argv[2], ntok, N);
        return 1;
    }
    /* DDR: the image, the KV cache and the logits, each 4 KB aligned */
    const size_t   isz = soc_eng_image_bytes(M.fmt, M.layers, SOC_V3_VOCAB);
    const uint32_t IMG = 0x1000, KV = (uint32_t) ((IMG + isz + 4095) & ~(size_t) 4095);
    const uint32_t LOG = (uint32_t) ((KV + SOC_V3_KV_BYTES + 4095) & ~(uint64_t) 4095);
    std::vector<uint8_t>    image(isz);
    /* at least the m_axi depth: co-simulation's wrapper copies SOC_GEMV_COSIM_BEATS beats in and out of it (a
     * smaller vector, as accel-lm-5M Q4_0's 431,376 beats against 1 M, made it read past the end and crash) */
    const size_t            need = (LOG + SOC_V3_LOGITS_BYTES) / 16 + 16;
    std::vector<soc_beat_t> mem(need > (size_t) SOC_GEMV_COSIM_BEATS ? need : (size_t) SOC_GEMV_COSIM_BEATS);
    uint32_t                vocab = 0;
    check(soc_eng_build_image(&M, core_design(), SOC_V3_VOCAB, image.data(), isz) == isz &&
              soc_eng_parse_image(image.data(), isz, core_design(), &MI, &vocab) == SOC_ACCEL_OK,
          "model image built and parsed");
    put(mem, IMG, image.data(), isz);

    static soc_eng_tables T;
    soc_eng_tables_init(&T);
    /* #125: an A8 KV build (HW_CAPS KV8) against the golden model at 8 bits, records compared at their size */
    soc_eng_kv_bits   = (SOC_GEMV_CAPS & SOC_V3_CAP_KV8) ? 8 : 16;
    const uint32_t rb = SOC_V3_KV_RECORD_BYTES_FOR(SOC_GEMV_CAPS);
    printf("KV records: %s, %u bytes\n", rb == SOC_V3_KV8_RECORD_BYTES ? "A8" : "A16", rb);
    soc_eng_kv kvg;
    for (uint32_t l = 0; l < MI.layers; l++) {
        kvg.k[l] = (uint8_t *) calloc(SOC_V3_CTX, SOC_V3_KV_RECORD_BYTES);
        kvg.v[l] = (uint8_t *) calloc(SOC_V3_CTX, SOC_V3_KV_RECORD_BYTES);
    }
    for (uint32_t pos = 0; pos < N; pos++) {
        int32_t        want[SOC_V3_VOCAB];
        const uint32_t rc = token_job(mem, tok[pos], pos, IMG, KV, LOG);
        soc_eng_forward(&MI, &T, &kvg, tok[pos], pos, want, NULL);
        uint32_t bad = 0, kvbad = 0, first = 0;
        for (uint32_t i = 0; i < SOC_V3_VOCAB; i++) {
            uint32_t got = 0;
            for (int b = 0; b < 4; b++) {
                got |= (uint32_t) get(mem, LOG + 4ull * i + b) << (8 * b);
            }
            if (got != (uint32_t) want[i] && bad++ == 0) {
                first = i;
            }
        }
        for (uint32_t l = 0; l < MI.layers; l++) {
            for (uint32_t b = 0; b < rb; b++) {
                kvbad += get(mem, SOC_V3_KV_KR((uint64_t) KV, l, pos, rb) + b) != kvg.k[l][(size_t) pos * rb + b];
                kvbad += get(mem, SOC_V3_KV_VR((uint64_t) KV, l, pos, rb) + b) != kvg.v[l][(size_t) pos * rb + b];
            }
        }
        if (getenv("TB_DIFF") && (bad || kvbad)) { /* which record goes wrong first, and how */
            for (uint32_t l = 0; l < MI.layers; l++) {
                for (int kv2 = 0; kv2 < 2; kv2++) {
                    const uint64_t a  = kv2 ? SOC_V3_KV_VR((uint64_t) KV, l, pos, rb) : SOC_V3_KV_KR((uint64_t) KV, l, pos, rb);
                    const uint8_t *g  = (kv2 ? kvg.v[l] : kvg.k[l]) + (size_t) pos * rb;
                    uint32_t       nd = 0;
                    for (uint32_t b = 0; b < rb; b++) {
                        nd += get(mem, a + b) != g[b];
                    }
                    printf("diff layer %u %c: %u of %u bytes differ;", l, kv2 ? 'V' : 'K', nd, rb);
                    for (uint32_t b = 0, shown = 0; b < rb && shown < 12; b++) {
                        if (get(mem, a + b) != g[b]) {
                            printf(" [%u] %02x/%02x", b, get(mem, a + b), g[b]);
                            shown++;
                        }
                    }
                    printf("\n");
                }
            }
            printf("diff logits got/want:");
            for (uint32_t i = 0; i < 6; i++) {
                uint32_t got = 0;
                for (int b = 0; b < 4; b++) {
                    got |= (uint32_t) get(mem, LOG + 4ull * i + b) << (8 * b);
                }
                printf(" %08x/%08x", got, (uint32_t) want[i]);
            }
            printf("\n");
        }
        char what[200];
        snprintf(what, sizeof(what), "token %u at position %u: rc %u, %u of 4096 logits differ (first %u), %u KV bytes differ",
                 tok[pos], pos, rc, bad, first, kvbad);
        check(rc == SOC_ACCEL_OK && bad == 0 && kvbad == 0, what);
    }
    /* header checks: a corrupted field gives ERR_MODEL and writes nothing */
    static const struct {
        uint32_t off, val;
        const char * what;
    } bad[] = { { 0, 0x4C444F4D, "magic" },        { 12, 3, "design" },         { 24, 256, "dim" },
                { 20, 7, "layers 7" },              { 48, 1, "epsilon" },        { 68 + 4 * 2, 8, "wq inside the header" },
                { 300, 1, "reserved" } };
    for (const auto & b : bad) {
        uint8_t saved[4];
        for (int k = 0; k < 4; k++) {
            saved[k] = get(mem, IMG + b.off + k);
        }
        const uint8_t v[4] = { (uint8_t) b.val, (uint8_t) (b.val >> 8), (uint8_t) (b.val >> 16), (uint8_t) (b.val >> 24) };
        put(mem, IMG + b.off, v, 4);
        g_memw.clear(); /* the reader's copy of the corrupted image (it is never started: the header check fails first) */
        const uint8_t before = get(mem, LOG);
        const uint32_t rc    = token_job(mem, tok[0], 0, IMG, KV, LOG);
        put(mem, IMG + b.off, saved, 4);
        g_memw.clear();
        char what[96];
        snprintf(what, sizeof(what), "header check: %s gives ERR_MODEL (rc %u)", b.what, rc);
        check(rc == SOC_ACCEL_ERR_MODEL && get(mem, LOG) == before, what);
    }
    printf("%d checks, %d failed\nRESULT: %s\n", g_checks, g_fail, g_fail ? "FAIL" : "PASS");
    soc_eng_model_free(&M);
    soc_gguf_free(ts, nt);
    return g_fail != 0;
}
