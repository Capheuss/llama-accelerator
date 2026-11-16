/* #16: DDR read test with the ddr_reader IP (soc/hls/ddr_reader), through soc_accel.ko (#64).
 *
 *   ddr_test [--mb 700] [--chunk 128] [--mhz F] [--repeat 5] [--load] [--cpu] [--csv file] [--label text]
 *
 * 1. Places --mb MiB in buffers the way the HAL will (ask for --chunk MiB, halve on failure down to
 *    4 MiB), and fills them with a word pattern unique to each bus address.
 * 2. Checksums: ranges at the start, middle and end of every buffer, every whole buffer, lengths
 *    that are not a multiple of the burst, ranges across 4 KB boundaries, on each port and on both
 *    at once. A read from a wrong physical address gives a different checksum.
 * 3. Bandwidth: one port, the other port, both at once, at 4 KiB to 64 MiB per port; and the whole
 *    allocation read back to back as one stream (one port, then split across both), the way decode
 *    reads every weight once per token. GB/s from the IP's cycle counter (with --mhz, the PL clock)
 *    and from wall time.
 * 4. --load: the same with a child process copying 64 MiB back and forth on the CPU the whole time.
 * 5. --cpu: CPU sequential read bandwidth of a cached 256 MiB heap buffer, 1 thread and every online CPU
 *    (at most 16).
 *
 * Rows of the results go to --csv (soc/model/ddr_bandwidth.csv's columns). Exit 0 only if every
 * checksum matched. Stops at once if a job times out, writing no register again.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "accel_dev.h"
#include "ddr_reader_regs.h"

#define MIB       (1024u * 1024u)
#define PAGE      4096u
#define BEAT      16u
#define MAX_BUFS  128
#define DDR_ID_V  0xDD160001u

typedef struct {
    accel_buf  b;
    uint64_t * page_sum; /* per 4 KiB page: sum and XOR of its 64-bit words */
    uint64_t * page_xor;
} buf_t;

typedef struct {
    uint32_t addr, beats;
} range_t;

typedef struct {
    uint64_t sum[2], x[2], cycles;
    double   us;
} result_t;

static buf_t  bufs[MAX_BUFS];
static int    nbufs;
static int    g_checks, g_fail;
static double g_mhz;
static int    g_repeat = 5, g_load;
static FILE * g_csv;
static const char * g_label = "";
static uint32_t     g_burst, g_outstanding;
static pid_t        g_load_pid = -1; /* the --load child, killed on every exit path */
static int          g_skipped;

static uint64_t word_at(uint64_t a) {
    return (a ^ 0x5A5A5A5A00000000ull) * 0x9E3779B97F4A7C15ull;
}

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

static uint64_t rd64(uint32_t off) {
    return (uint64_t) accel_rd(off) | ((uint64_t) accel_rd(off + 4) << 32);
}

/* Expected sum and XOR of [off, off + len) of buffer i: whole pages from the tables, the rest word by word. */
static void expect(const buf_t * b, size_t off, size_t len, uint64_t * sum, uint64_t * x) {
    *sum = 0;
    *x   = 0;
    size_t       o   = off;
    const size_t end = off + len;
    while (o < end) {
        if (o % PAGE == 0 && end - o >= PAGE) {
            *sum += b->page_sum[o / PAGE];
            *x ^= b->page_xor[o / PAGE];
            o += PAGE;
        } else {
            const uint64_t w = word_at((uint64_t) b->b.bus + o);
            *sum += w;
            *x ^= w;
            o += 8;
        }
    }
}

/* Runs one job; returns 0, or -1 on a timeout (the IP is then still busy). */
static int run_job(range_t r0, range_t r1, result_t * res) {
    if ((accel_rd(DDR_AP_CTRL) & (DDR_AP_START | DDR_AP_IDLE)) != DDR_AP_IDLE) {
        printf("FAIL the IP is not idle before a job\n");
        return -1;
    }
    accel_wr(DDR_ADDR0, r0.addr);
    accel_wr(DDR_BEATS0, r0.beats);
    accel_wr(DDR_ADDR1, r1.addr);
    accel_wr(DDR_BEATS1, r1.beats);
    accel_mb();
    /* At least 100 MB/s per port, plus 10 ms: far below anything a working port does. */
    const double most    = (double) (r0.beats > r1.beats ? r0.beats : r1.beats) * BEAT;
    const double timeout = 10e3 + most / 100.0;
    const double t0      = now_us();
    accel_wr(DDR_AP_CTRL, DDR_AP_START);
    for (;;) {
        const uint32_t c = accel_rd(DDR_AP_CTRL);
        const double   t = now_us();
        if ((c & (DDR_AP_START | DDR_AP_IDLE)) == DDR_AP_IDLE) {
            res->us = t - t0;
            break;
        }
        if (t - t0 > timeout) {
            printf("FAIL timeout after %.0f us (limit %.0f us), AP_CTRL 0x%x: the IP is stuck; stopping\n", t - t0,
                   timeout, c);
            return -1;
        }
    }
    accel_mb();
    res->sum[0] = rd64(DDR_SUM0);
    res->x[0]   = rd64(DDR_XOR0);
    res->sum[1] = rd64(DDR_SUM1);
    res->x[1]   = rd64(DDR_XOR1);
    res->cycles = rd64(DDR_CYCLES);
    return 0;
}

static void stop_load(void) {
    if (g_load_pid > 0) {
        kill(g_load_pid, SIGKILL);
        waitpid(g_load_pid, NULL, 0);
        g_load_pid = -1;
    }
}

static void die_timeout(void) {
    stop_load();
    printf("%d checks, %d failed\nRESULT: FAIL (timeout)\n", g_checks, g_fail + 1);
    exit(1);
}

static range_t rng(int i, size_t off, size_t len) {
    range_t r = { bufs[i].b.bus + (uint32_t) off, (uint32_t) (len / BEAT) };
    return r;
}

/* One checksum job: port 0 reads (i0, off0, len0) and port 1 (i1, off1, len1); len 0 leaves it idle. */
static void check(const char * what, int i0, size_t off0, size_t len0, int i1, size_t off1, size_t len1) {
    /* A range past its buffer's end would read memory nobody filled (and index past page_sum). */
    if (off0 + len0 > bufs[i0].b.size || off1 + len1 > bufs[i1].b.size) {
        g_skipped++;
        printf("skip %-28s buffer %d (%zu B) or %d (%zu B) too small\n", what, i0, bufs[i0].b.size, i1,
               bufs[i1].b.size);
        return;
    }
    result_t r;
    if (run_job(rng(i0, off0, len0), rng(i1, off1, len1), &r) < 0) {
        die_timeout();
    }
    uint64_t es[2], ex[2];
    expect(&bufs[i0], off0, len0, &es[0], &ex[0]);
    expect(&bufs[i1], off1, len1, &es[1], &ex[1]);
    const int ok = r.sum[0] == es[0] && r.x[0] == ex[0] && r.sum[1] == es[1] && r.x[1] == ex[1];
    g_checks++;
    g_fail += !ok;
    if (!ok || len0 + len1 >= 16 * MIB) {
        printf("%s %-28s port0 0x%08x+%-10zu port1 0x%08x+%-10zu %8.0f us\n", ok ? "PASS" : "FAIL", what,
               bufs[i0].b.bus + (uint32_t) off0, len0, bufs[i1].b.bus + (uint32_t) off1, len1, r.us);
    }
    if (!ok) {
        printf("     got  sum %016llx %016llx  xor %016llx %016llx\n", (unsigned long long) r.sum[0],
               (unsigned long long) r.sum[1], (unsigned long long) r.x[0], (unsigned long long) r.x[1]);
        printf("     want sum %016llx %016llx  xor %016llx %016llx\n", (unsigned long long) es[0],
               (unsigned long long) es[1], (unsigned long long) ex[0], (unsigned long long) ex[1]);
    }
}

static void checksums(void) {
    printf("\n== checksums\n");
    const size_t odd[] = { BEAT, 3 * BEAT, 255 * BEAT, 257 * BEAT, 4097 * BEAT, 65537 * BEAT };
    for (int i = 0; i < nbufs; i++) {
        const size_t sz  = bufs[i].b.size;
        const size_t mid = (sz / 2) & ~(size_t) (PAGE - 1);
        const int    j   = (i + 1) % nbufs;
        check("start, 1 MiB, port 0", i, 0, MIB, 0, 0, 0);
        check("middle, 1 MiB, port 1", 0, 0, 0, i, mid, MIB);
        check("end, 1 MiB, port 0", i, sz - MIB, MIB, 0, 0, 0);
        check("end, 1 MiB, port 1", 0, 0, 0, i, sz - MIB, MIB);
        for (size_t k = 0; k < sizeof(odd) / sizeof(odd[0]); k++) {
            /* Start 48 bytes before a 4 KB boundary, so every one crosses at least one. */
            check("odd length, both ports", i, mid - 48, odd[k], j, PAGE - 48, odd[k]);
        }
        check("whole buffer, port 0", i, 0, sz, 0, 0, 0);
        check("whole buffer, port 1", 0, 0, 0, i, 0, sz);
        check("halves, both ports", i, 0, sz / 2, i, sz / 2, sz - sz / 2);
    }
    size_t total = 0;
    for (int i = 0; i < nbufs; i++) {
        total += bufs[i].b.size;
    }
    printf("%d checksum jobs over %d buffers (%zu MiB, every buffer whole on each port), %d failed, %d skipped\n",
           g_checks, nbufs, total / MIB, g_fail, g_skipped);
}

static int cmp_u64(const void * a, const void * b) {
    const uint64_t x = *(const uint64_t *) a, y = *(const uint64_t *) b;
    return x < y ? -1 : x > y;
}

static int cmp_d(const void * a, const void * b) {
    const double x = *(const double *) a, y = *(const double *) b;
    return x < y ? -1 : x > y;
}

static int  g_cpus;
static long g_cpu_khz;

static void csv_row(const char * kind, const char * ports, size_t per_port, size_t total, uint64_t cyc_best,
                    uint64_t cyc_med, double us_best, double us_med) {
    const double gb_c_best = g_mhz > 0 && cyc_best ? total * g_mhz * 1e6 / cyc_best / 1e9 : 0;
    const double gb_c_med  = g_mhz > 0 && cyc_med ? total * g_mhz * 1e6 / cyc_med / 1e9 : 0;
    const double gb_w_best = total / us_best / 1e3;
    const double gb_w_med  = total / us_med / 1e3;
    printf("%-7s %-5s %10zu B/port  cycles best %11llu med %11llu  %6.3f GB/s (cycles)  %6.3f GB/s (wall, best)"
           "  %5.3f (wall, median)\n",
           kind, ports, per_port, (unsigned long long) cyc_best, (unsigned long long) cyc_med, gb_c_best, gb_w_best,
           gb_w_med);
    if (g_csv) {
        fprintf(g_csv, "%s,%s,%zu,%zu,%.1f,%u,%u,%d,%d,%ld,%d,%llu,%llu,%.4f,%.4f,%.4f,%.4f,%s\n", kind, ports, per_port,
                total, g_mhz, g_burst, g_outstanding, g_load, g_cpus, g_cpu_khz / 1000, g_repeat,
                (unsigned long long) cyc_best, (unsigned long long) cyc_med, gb_c_best, gb_c_med, gb_w_best, gb_w_med,
                g_label);
        fflush(g_csv);
    }
}

/* Repeats a set of jobs g_repeat times; reports the best and median total cycles and wall time. */
static void measure(const char * kind, const char * ports, size_t per_port, int njobs, const range_t * r0,
                    const range_t * r1) {
    uint64_t cyc[64];
    double   us[64];
    size_t   total = 0;
    for (int k = 0; k < njobs; k++) {
        total += (size_t) (r0[k].beats + r1[k].beats) * BEAT;
    }
    for (int rep = 0; rep < g_repeat; rep++) {
        cyc[rep] = 0;
        us[rep]  = 0;
        for (int k = 0; k < njobs; k++) {
            result_t r;
            if (run_job(r0[k], r1[k], &r) < 0) {
                die_timeout();
            }
            cyc[rep] += r.cycles;
            us[rep] += r.us;
        }
    }
    qsort(cyc, g_repeat, sizeof(cyc[0]), cmp_u64);
    qsort(us, g_repeat, sizeof(us[0]), cmp_d);
    csv_row(kind, ports, per_port, total, cyc[0], cyc[g_repeat / 2], us[0], us[g_repeat / 2]);
}

static void bandwidth(void) {
    printf("\n== bandwidth (%d repeats; GB/s = 1e9 bytes/s)%s\n", g_repeat, g_load ? ", CPU load running" : "");
    /* The two largest buffers, so both ports read different memory. */
    int a = 0, b = nbufs > 1 ? 1 : 0;
    for (int i = 0; i < nbufs; i++) {
        if (bufs[i].b.size > bufs[a].b.size) {
            a = i;
        }
    }
    for (int i = 0; i < nbufs; i++) {
        if (i != a && (b == a || bufs[i].b.size > bufs[b].b.size)) {
            b = i;
        }
    }
    const size_t room = b == a ? bufs[a].b.size / 2 : bufs[b].b.size;
    const size_t base_b = b == a ? bufs[a].b.size / 2 : 0;
    static const size_t sizes[] = { 4096, 65536, MIB, 16 * MIB, 64 * MIB };
    const range_t       none    = { 0, 0 };
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        const size_t len = sizes[s];
        if (len > room || len > bufs[a].b.size) {
            continue;
        }
        const range_t p = rng(a, 0, len), q = rng(b, base_b, len);
        measure("burst", "0", len, 1, &p, &none);
        measure("burst", "1", len, 1, &none, &q);
        measure("burst", "both", len, 1, &p, &q);
    }
    /* The whole allocation once, one job per buffer: one port, then each buffer split over both. */
    range_t s0[MAX_BUFS] = { { 0, 0 } }, s1[MAX_BUFS] = { { 0, 0 } }, z[MAX_BUFS] = { { 0, 0 } };
    size_t  total = 0;
    const int n   = nbufs < 64 ? nbufs : 64;
    for (int i = 0; i < n; i++) {
        z[i]  = none;
        s0[i] = rng(i, 0, bufs[i].b.size);
        total += bufs[i].b.size;
    }
    measure("stream", "0", total, n, s0, z);
    for (int i = 0; i < n; i++) {
        const size_t sz = bufs[i].b.size;
        const size_t lo = (sz / 2) & ~(size_t) (PAGE - 1);
        s0[i]           = rng(i, 0, lo);
        s1[i]           = rng(i, lo, sz - lo);
    }
    measure("stream", "both", total / 2, n, s0, s1);
}

/* --cpu: sequential read of a cached heap buffer by T threads, each its own slice. */
typedef struct {
    const uint64_t * p;
    size_t           n;
    uint64_t         sum;
} slice_t;

static void * sum_slice(void * arg) {
    slice_t *        s  = arg;
    uint64_t         a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    const uint64_t * p  = s->p;
    for (size_t i = 0; i + 4 <= s->n; i += 4) {
        a0 += p[i];
        a1 += p[i + 1];
        a2 += p[i + 2];
        a3 += p[i + 3];
    }
    s->sum = a0 + a1 + a2 + a3;
    return NULL;
}

static void cpu_bandwidth(void) {
    const size_t bytes = 256 * (size_t) MIB;
    uint64_t *   m     = malloc(bytes);
    if (!m) {
        printf("FAIL --cpu: no %zu MiB of heap\n", bytes / MIB);
        g_fail++;
        return;
    }
    for (size_t i = 0; i < bytes / 8; i++) {
        m[i] = i;
    }
    printf("\n== CPU sequential read, %zu MiB cached heap buffer\n", bytes / MIB);
    const int most = g_cpus < 16 ? g_cpus : 16;
    int       counts[2] = { 1, most }, nc = most > 1 ? 2 : 1;
    for (int c = 0; c < nc; c++) {
        const int T = counts[c];
        double    us[64];
        for (int rep = 0; rep < g_repeat; rep++) {
            pthread_t th[16];
            slice_t   sl[16] = { { NULL, 0, 0 } };
            const double t0 = now_us();
            for (int t = 0; t < T; t++) {
                sl[t].p = m + (bytes / 8 / T) * t;
                sl[t].n = bytes / 8 / T;
                pthread_create(&th[t], NULL, sum_slice, &sl[t]);
            }
            uint64_t s = 0;
            for (int t = 0; t < T; t++) {
                pthread_join(th[t], NULL);
                s += sl[t].sum;
            }
            us[rep] = now_us() - t0;
            if (s == 1) {
                printf("(unlikely sum)\n"); /* keeps the sum live */
            }
        }
        qsort(us, g_repeat, sizeof(us[0]), cmp_d);
        char ports[16];
        snprintf(ports, sizeof(ports), "cpu%d", T);
        const double mhz = g_mhz;
        g_mhz            = 0; /* no cycle count for the CPU */
        csv_row("cpu", ports, bytes / T, bytes, 0, 0, us[0], us[g_repeat / 2]);
        g_mhz = mhz;
    }
    free(m);
}

static pid_t start_load(void) {
    const pid_t parent = getpid();
    const pid_t pid    = fork();
    if (pid == 0) {
        /* Die with ddr_test whatever ends it (timeout, signal, crash): the child holds a copy of the
         * /dev/soc_accel fd and mappings, and a stray one keeps rmmod soc_accel from working. */
        if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() != parent) {
            _exit(1);
        }
        const size_t n = 32 * (size_t) MIB;
        char *       x = malloc(n), *y = malloc(n);
        if (!x || !y) {
            _exit(1);
        }
        memset(x, 1, n);
        memset(y, 2, n);
        for (;;) {
            memcpy(y, x, n);
            memcpy(x, y, n);
        }
    }
    return pid;
}

static void usage(const char * argv0) {
    fprintf(stderr,
            "usage: %s [--mb 700] [--chunk 128] [--mhz F] [--repeat 5] [--load] [--cpu] [--csv file] [--label text]\n",
            argv0);
    exit(2);
}

int main(int argc, char ** argv) {
    size_t mb = 700, chunk = 128;
    int    cpu = 0;
    const char * csv_path = NULL;
    for (int i = 1; i < argc; i++) {
        const int more = i + 1 < argc;
        if (!strcmp(argv[i], "--mb") && more) {
            mb = strtoul(argv[++i], NULL, 0);
        } else if (!strcmp(argv[i], "--chunk") && more) {
            chunk = strtoul(argv[++i], NULL, 0);
        } else if (!strcmp(argv[i], "--mhz") && more) {
            g_mhz = strtod(argv[++i], NULL);
        } else if (!strcmp(argv[i], "--repeat") && more) {
            g_repeat = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--csv") && more) {
            csv_path = argv[++i];
        } else if (!strcmp(argv[i], "--label") && more) {
            g_label = argv[++i];
        } else if (!strcmp(argv[i], "--load")) {
            g_load = 1;
        } else if (!strcmp(argv[i], "--cpu")) {
            cpu = 1;
        } else {
            usage(argv[0]);
        }
    }
    if (g_repeat < 1 || g_repeat > 64 || mb < 4 || chunk < 4) {
        usage(argv[0]);
    }
    /* Every buffer a multiple of 4 MiB, the smallest the halving tries: no tiny last piece. */
    mb = (mb + 3) / 4 * 4;
    setvbuf(stdout, NULL, _IOLBF, 0);
    g_cpus = (int) sysconf(_SC_NPROCESSORS_ONLN);
    FILE * f = fopen("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", "r");
    if (f) {
        if (fscanf(f, "%ld", &g_cpu_khz) != 1) {
            g_cpu_khz = 0;
        }
        fclose(f);
    }
    if (csv_path) {
        const int fresh = access(csv_path, F_OK) != 0;
        g_csv           = fopen(csv_path, "a");
        if (!g_csv) {
            fprintf(stderr, "%s: %s\n", csv_path, strerror(errno));
            return 2;
        }
        if (fresh) {
            fprintf(g_csv, "kind,ports,bytes_per_port,bytes_total,pl_mhz,burst_beats,outstanding,cpu_load,cpus,"
                           "cpu_mhz,repeat,cycles_best,cycles_median,gbps_cycles_best,gbps_cycles_median,"
                           "gbps_wall_best,gbps_wall_median,label\n");
        }
    }

    char err[256];
    if (accel_dev_open(err, sizeof(err)) < 0) {
        printf("FAIL %s\nRESULT: FAIL\n", err);
        return 1;
    }
    /* ID and CFG are outputs: valid after a job. A probe job (both ports idle) touches no memory. */
    const range_t idle = { 0, 0 };
    result_t      probe;
    if (run_job(idle, idle, &probe) < 0) {
        printf("RESULT: FAIL (the probe job did not finish: is the ddr_reader bitstream loaded?)\n");
        return 1;
    }
    const uint32_t id = accel_rd(DDR_ID), cfg = accel_rd(DDR_CFG);
    if (id != DDR_ID_V) {
        printf("FAIL ID register 0x%08x, want 0x%08x: is the ddr_reader bitstream loaded?\nRESULT: FAIL\n", id,
               DDR_ID_V);
        return 1;
    }
    g_burst       = cfg & 0xFFFF;
    g_outstanding = cfg >> 16;
    printf("ddr_reader on %s: burst %u beats, %u outstanding reads; PL clock %s%.1f MHz; %d CPUs at %ld MHz\n",
           accel_dev_name(), g_burst, g_outstanding, g_mhz > 0 ? "" : "unknown, ", g_mhz, g_cpus, g_cpu_khz / 1000);

    size_t placed = 0, want = mb * MIB, try_sz = chunk * MIB;
    double t0 = now_us();
    while (placed < want && try_sz >= 4 * MIB && nbufs < MAX_BUFS) {
        const size_t sz = try_sz < want - placed ? try_sz : want - placed;
        if (accel_dev_alloc(sz, &bufs[nbufs].b) < 0) {
            try_sz /= 2;
            continue;
        }
        placed += bufs[nbufs].b.size;
        nbufs++;
    }
    printf("ALLOC %zu MiB in %d buffers in %.2f s:", placed / MIB, nbufs, (now_us() - t0) / 1e6);
    for (int i = 0; i < nbufs; i++) {
        printf(" %zu@0x%08x", bufs[i].b.size / MIB, bufs[i].b.bus);
    }
    printf("\n");
    if (placed < want || nbufs == 0) {
        printf("FAIL placed %zu of %zu MiB\nRESULT: FAIL\n", placed / MIB, mb);
        return 1;
    }

    /* Fill from a cached staging page, and keep each page's sum and XOR for the expected checksums. */
    t0 = now_us();
    static uint64_t stage[PAGE / 8];
    for (int i = 0; i < nbufs; i++) {
        buf_t *      b     = &bufs[i];
        const size_t pages = b->b.size / PAGE;
        b->page_sum        = malloc(pages * 8);
        b->page_xor        = malloc(pages * 8);
        if (!b->page_sum || !b->page_xor) {
            printf("FAIL out of memory for the checksum tables\n");
            return 1;
        }
        for (size_t pg = 0; pg < pages; pg++) {
            uint64_t s = 0, x = 0;
            for (size_t w = 0; w < PAGE / 8; w++) {
                stage[w] = word_at((uint64_t) b->b.bus + pg * PAGE + w * 8);
                s += stage[w];
                x ^= stage[w];
            }
            memcpy(b->b.cpu + pg * PAGE, stage, PAGE);
            b->page_sum[pg] = s;
            b->page_xor[pg] = x;
        }
    }
    accel_mb();
    printf("fill: %zu MiB in %.2f s\n", placed / MIB, (now_us() - t0) / 1e6);

    if (g_load) {
        g_load_pid = start_load();
        printf("CPU load: pid %d copying 64 MiB back and forth\n", (int) g_load_pid);
    }
    checksums();
    bandwidth();
    if (g_load_pid > 0) {
        stop_load();
        g_load = 0; /* the CPU measurement below runs without it */
    }
    if (cpu) {
        cpu_bandwidth();
    }
    if (g_csv) {
        fclose(g_csv);
    }
    printf("\n%d checksum jobs, %d failed, %d skipped\nRESULT: %s\n", g_checks, g_fail, g_skipped,
           g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
