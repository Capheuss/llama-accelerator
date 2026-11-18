// The exact golden model against Lab 2 part 5's quants_hls_fixed (#104): the HLS fixed-point dot product
// (ap_fixed<107,59>, rounded once) that #81's option B is taken from, run in C simulation.
//
//   test_lab2_fixed CASE_FILE      (written by test_gemv_exact --cases)
//
// Every Q8_0 case with at most Q8_HLS_MAX_ELEMENTS (4,096) columns must give the same FP32 bits.
// Lab 2 has no Q4_0 path and no Inf/NaN handling, so Q4_0 cases are skipped (the case file has no Inf/NaN).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "quants_hls_fixed.h"

static_assert(sizeof(half) == 2, "half must be the 16-bit FP16 storage");

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s CASE_FILE\n", argv[0]);
        return 2;
    }
    FILE * f = fopen(argv[1], "rb");
    char   magic[8];
    if (!f || fread(magic, 8, 1, f) != 1 || memcmp(magic, "SOCEXCT1", 8) != 0) {
        printf("FAIL %s: not a case file\n", argv[1]);
        return 1;
    }
    long     n = 0, bad = 0, skipped = 0;
    uint32_t hdr[3];
    while (fread(hdr, sizeof(hdr), 1, f) == 1) {
        const uint32_t fmt = hdr[0], cols = hdr[1], nb = cols / 32;
        const uint32_t sb = (2 * nb + 15) / 16 * 16, wlen = sb + (fmt == 8 ? cols : cols / 2), alen = sb + cols;
        std::vector<uint8_t> w(wlen), a(alen);
        if (fread(w.data(), 1, wlen, f) != wlen || fread(a.data(), 1, alen, f) != alen) {
            printf("FAIL truncated case file\n");
            return 1;
        }
        if (fmt != 8 || cols > Q8_HLS_MAX_ELEMENTS) {
            skipped++;
            continue;
        }
        static int8_t x[Q8_HLS_MAX_ELEMENTS], y[Q8_HLS_MAX_ELEMENTS];
        static half   dx[Q8_HLS_MAX_BLOCKS], dy[Q8_HLS_MAX_BLOCKS];
        memcpy(x, w.data() + sb, cols);
        memcpy(y, a.data() + sb, cols);
        for (uint32_t b = 0; b < nb; b++) {
            memcpy(&dx[b], w.data() + 2 * b, 2);
            memcpy(&dy[b], a.data() + 2 * b, 2);
        }
        const float r = quants_hls_fixed((int) cols, x, y, dx, dy);
        uint32_t    bits;
        memcpy(&bits, &r, 4);
        n++;
        if (bits != hdr[2]) {
            if (++bad <= 10) {
                printf("FAIL case %ld: %u cols: golden 0x%08x, Lab 2 fixed 0x%08x\n", n, cols, hdr[2], bits);
            }
        }
    }
    fclose(f);
    printf("Lab 2 quants_hls_fixed: %ld Q8_0 cases, %ld differ (%ld skipped: Q4_0 or more than %d columns)\n", n, bad,
           skipped, Q8_HLS_MAX_ELEMENTS);
    printf("RESULT: %s\n", bad || !n ? "FAIL" : "PASS");
    return bad || !n;
}
