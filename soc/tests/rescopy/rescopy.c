/* #75 step 3: what the HAL pays to copy a GEMV job's results into ggml's dst, per result layout.
 *
 *   rescopy [--repeat 9] [--csv file] [--label text] [--cached]
 *
 * The source is a /dev/soc_accel buffer (#64), non-cacheable, as the HAL reads it (INTERFACE.md 6.2
 * step 8); --cached uses a malloc buffer instead (host runs, and for comparison). The destination is a
 * cached heap buffer laid out as ggml's mul_mat output: dst(r, v) = dst[v * rows + r], each vector
 * contiguous. For model M's matrices at 1 to 8 vectors it times:
 *
 *   memcpy       today's layout (v1, m1): one memcpy per vector
 *   scalar       interleaved (m2): dst[v * rows + r] = src[r * vecs + v], plain loop
 *   neon         interleaved: NEON structure loads (ld2, ld3, ld4) and unzips, straight from the source;
 *                5 and 7 vectors fall back to the scalar loop
 *   two-pass     interleaved: one memcpy of the whole result area into cached scratch, then the neon
 *                de-interleave from there
 *
 * Every method's output is checked against the expected values before it is timed. Never maps the
 * register window, so any bitstream (or the idle hls_macc design) may be loaded.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "soc_accel_uapi.h"

#if defined(__aarch64__)
#    include <arm_neon.h>
#endif

#define MAX_ROWS 65536u
#define MAX_VECS 8u

typedef void (*copy_fn)(float * dst, const float * src, uint32_t rows, uint32_t vecs, float * scratch);

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

/* Per-vector layout: array v at v * stride floats, stride = round_up(rows, 4) (SOC_ACCEL_RESULT_BYTES). */
static uint32_t stride_of(uint32_t rows) {
    return (rows + 3u) & ~3u;
}

static void copy_memcpy(float * dst, const float * src, uint32_t rows, uint32_t vecs, float * scratch) {
    (void) scratch;
    const uint32_t st = stride_of(rows);
    for (uint32_t v = 0; v < vecs; v++) {
        memcpy(dst + (size_t) v * rows, src + (size_t) v * st, (size_t) rows * 4);
    }
}

static void deint_scalar(float * dst, const float * src, uint32_t rows, uint32_t vecs, float * scratch) {
    (void) scratch;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t v = 0; v < vecs; v++) {
            dst[(size_t) v * rows + r] = src[(size_t) r * vecs + v];
        }
    }
}

#if defined(__aarch64__)
/* 4 rows per step; the rows % 4 tail goes through the scalar loop. */
static void deint_neon(float * dst, const float * src, uint32_t rows, uint32_t vecs, float * scratch) {
    (void) scratch;
    const uint32_t r4 = rows & ~3u;
    uint32_t       r  = 0;
    switch (vecs) {
        case 1:
            memcpy(dst, src, (size_t) rows * 4);
            return;
        case 2:
            for (; r < r4; r += 4) {
                const float32x4x2_t a = vld2q_f32(src + (size_t) r * 2);
                vst1q_f32(dst + r, a.val[0]);
                vst1q_f32(dst + rows + r, a.val[1]);
            }
            break;
        case 3:
            for (; r < r4; r += 4) {
                const float32x4x3_t a = vld3q_f32(src + (size_t) r * 3);
                for (int v = 0; v < 3; v++) {
                    vst1q_f32(dst + (size_t) v * rows + r, a.val[v]);
                }
            }
            break;
        case 4:
            for (; r < r4; r += 4) {
                const float32x4x4_t a = vld4q_f32(src + (size_t) r * 4);
                for (int v = 0; v < 4; v++) {
                    vst1q_f32(dst + (size_t) v * rows + r, a.val[v]);
                }
            }
            break;
        case 6:
            /* vld3 over 2 rows: val[k] = (r0 v_k, r0 v_k+3, r1 v_k, r1 v_k+3); two loads, then unzip. */
            for (; r < r4; r += 4) {
                const float32x4x3_t a = vld3q_f32(src + (size_t) r * 6);
                const float32x4x3_t b = vld3q_f32(src + (size_t) r * 6 + 12);
                for (int k = 0; k < 3; k++) {
                    vst1q_f32(dst + (size_t) k * rows + r, vuzp1q_f32(a.val[k], b.val[k]));
                    vst1q_f32(dst + (size_t) (k + 3) * rows + r, vuzp2q_f32(a.val[k], b.val[k]));
                }
            }
            break;
        case 8:
            /* vld4 over 2 rows: val[k] = (r0 v_k, r0 v_k+4, r1 v_k, r1 v_k+4); two loads, then unzip. */
            for (; r < r4; r += 4) {
                const float32x4x4_t a = vld4q_f32(src + (size_t) r * 8);
                const float32x4x4_t b = vld4q_f32(src + (size_t) r * 8 + 16);
                for (int k = 0; k < 4; k++) {
                    vst1q_f32(dst + (size_t) k * rows + r, vuzp1q_f32(a.val[k], b.val[k]));
                    vst1q_f32(dst + (size_t) (k + 4) * rows + r, vuzp2q_f32(a.val[k], b.val[k]));
                }
            }
            break;
        default: /* 5, 7: no structure load fits */
            break;
    }
    for (; r < rows; r++) {
        for (uint32_t v = 0; v < vecs; v++) {
            dst[(size_t) v * rows + r] = src[(size_t) r * vecs + v];
        }
    }
}

static void deint_two_pass(float * dst, const float * src, uint32_t rows, uint32_t vecs, float * scratch) {
    memcpy(scratch, src, (size_t) rows * vecs * 4);
    deint_neon(dst, scratch, rows, vecs, NULL);
}
#endif

/* Fills src in the given layout with a value unique to (r, v) and checks dst after a copy. */
static float val(uint32_t r, uint32_t v) {
    return (float) (r * 16u + v) + 0.25f;
}

static void fill(float * src, uint32_t rows, uint32_t vecs, int interleaved) {
    const uint32_t st = stride_of(rows);
    for (uint32_t v = 0; v < vecs; v++) {
        for (uint32_t r = 0; r < rows; r++) {
            src[interleaved ? (size_t) r * vecs + v : (size_t) v * st + r] = val(r, v);
        }
    }
}

static int check(const float * dst, uint32_t rows, uint32_t vecs) {
    for (uint32_t v = 0; v < vecs; v++) {
        for (uint32_t r = 0; r < rows; r++) {
            if (dst[(size_t) v * rows + r] != val(r, v)) {
                return 0;
            }
        }
    }
    return 1;
}

static int cmp_d(const void * a, const void * b) {
    const double x = *(const double *) a, y = *(const double *) b;
    return x < y ? -1 : x > y;
}

static float * open_source(int cached, size_t bytes, int * fd_out) {
    if (cached) {
        void * p = NULL;
        return posix_memalign(&p, 64, bytes) == 0 ? (float *) p : NULL;
    }
    const int fd = open(SOC_ACCEL_DEVICE, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        fprintf(stderr, "open %s: %s (or use --cached)\n", SOC_ACCEL_DEVICE, strerror(errno));
        return NULL;
    }
    struct soc_accel_alloc a;
    memset(&a, 0, sizeof(a));
    a.size = bytes;
    if (ioctl(fd, SOC_ACCEL_IOC_ALLOC, &a) < 0) {
        fprintf(stderr, "SOC_ACCEL_IOC_ALLOC %zu: %s\n", bytes, strerror(errno));
        return NULL;
    }
    void * m = mmap(NULL, (size_t) a.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) a.mmap_offset);
    if (m == MAP_FAILED) {
        fprintf(stderr, "mmap: %s\n", strerror(errno));
        return NULL;
    }
    *fd_out = fd;
    printf("source: %s buffer, %llu bytes at bus address 0x%llx (non-cacheable)\n", SOC_ACCEL_DEVICE,
           (unsigned long long) a.size, (unsigned long long) a.dma_addr);
    return (float *) m;
}

int main(int argc, char ** argv) {
    int          repeat = 9, cached = 0;
    const char * csv_path = NULL;
    const char * label    = "";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--repeat") && i + 1 < argc) {
            repeat = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--csv") && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (!strcmp(argv[i], "--label") && i + 1 < argc) {
            label = argv[++i];
        } else if (!strcmp(argv[i], "--cached")) {
            cached = 1;
        } else {
            fprintf(stderr, "usage: %s [--repeat 9] [--csv file] [--label text] [--cached]\n", argv[0]);
            return 2;
        }
    }
    if (repeat < 1 || repeat > 64) {
        return 2;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    const size_t bytes = (size_t) MAX_VECS * stride_of(MAX_ROWS) * 4;
    int          fd    = -1;
    float *      src   = open_source(cached, bytes, &fd);
    float *      dst   = malloc(bytes);
    float *      scr   = malloc(bytes);
    if (!src || !dst || !scr) {
        printf("RESULT: FAIL (no buffers)\n");
        return 1;
    }
    if (cached) {
        printf("source: malloc buffer, %zu bytes (cached)\n", bytes);
    }
    long khz = 0;
    FILE * f = fopen("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", "r");
    if (f) {
        if (fscanf(f, "%ld", &khz) != 1) {
            khz = 0;
        }
        fclose(f);
    }
    const int cpus = (int) sysconf(_SC_NPROCESSORS_ONLN);
    printf("rescopy: %d CPU(s) at %ld MHz, %d repeats, best and median in us\n", cpus, khz / 1000, repeat);
    FILE * csv = NULL;
    if (csv_path) {
        const int fresh = access(csv_path, F_OK) != 0;
        csv             = fopen(csv_path, "a");
        if (!csv) {
            fprintf(stderr, "%s: %s\n", csv_path, strerror(errno));
            return 2;
        }
        if (fresh) {
            fprintf(csv, "matrix,rows,vecs,method,layout,source,cpus,cpu_mhz,repeat,us_best,us_median,"
                         "ns_per_result_median,label\n");
        }
    }

    struct {
        const char * name;
        copy_fn      fn;
        int          interleaved;
    } methods[] = {
        { "memcpy", copy_memcpy, 0 },
        { "scalar", deint_scalar, 1 },
#if defined(__aarch64__)
        { "neon", deint_neon, 1 },
        { "two-pass", deint_two_pass, 1 },
#endif
    };
    const int nm = (int) (sizeof(methods) / sizeof(methods[0]));
    struct {
        const char * name;
        uint32_t     rows;
    } shapes[] = { { "output", 65536 }, { "gate/up", 2560 }, { "down", 896 } };

    int fails = 0;
    printf("%-8s %6s %4s  %-9s %10s %10s %8s\n", "matrix", "rows", "vecs", "method", "best us", "median us",
           "ns/res");
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
        for (uint32_t vecs = 1; vecs <= MAX_VECS; vecs++) {
            const uint32_t rows = shapes[s].rows;
            for (int m = 0; m < nm; m++) {
                fill(src, rows, vecs, methods[m].interleaved);
                memset(dst, 0, (size_t) rows * vecs * 4);
                methods[m].fn(dst, src, rows, vecs, scr);
                if (!check(dst, rows, vecs)) {
                    printf("FAIL %s %u x %u vecs: wrong output\n", methods[m].name, rows, vecs);
                    fails++;
                    continue;
                }
                double us[64];
                for (int k = 0; k < repeat; k++) {
                    const double t0 = now_us();
                    methods[m].fn(dst, src, rows, vecs, scr);
                    us[k] = now_us() - t0;
                }
                qsort(us, repeat, sizeof(us[0]), cmp_d);
                const double med = us[repeat / 2];
                printf("%-8s %6u %4u  %-9s %10.1f %10.1f %8.2f\n", shapes[s].name, rows, vecs, methods[m].name,
                       us[0], med, med * 1e3 / ((double) rows * vecs));
                if (csv) {
                    fprintf(csv, "%s,%u,%u,%s,%s,%s,%d,%ld,%d,%.2f,%.2f,%.3f,%s\n", shapes[s].name, rows, vecs,
                            methods[m].name, methods[m].interleaved ? "interleaved" : "per-vector",
                            cached ? "cached" : "soc_accel", cpus, khz / 1000, repeat, us[0], med,
                            med * 1e3 / ((double) rows * vecs), label);
                }
            }
        }
    }
    if (csv) {
        fclose(csv);
    }
    if (fd >= 0) {
        close(fd); /* frees the buffer: no register was mapped */
    }
    printf("RESULT: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
