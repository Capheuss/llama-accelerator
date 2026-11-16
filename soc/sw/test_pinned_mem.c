/* Standalone test of the pinned memory helper (issue #11).
 *
 * Allocates huge pages, checks their physical addresses, proves them by reading the same bytes
 * back through /dev/mem, times the allocation and a fill by memcpy, and reports how memory is
 * laid out. Run as root on the board; on the host or without root use --fallback.
 * Exit status 0 only if every check that ran passed.
 */
#define _GNU_SOURCE
#include "pinned_mem.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

/* <linux/dma-heap.h> is missing from older kernel headers (5.6+); the ABI is fixed. */
struct soc_dma_heap_alloc {
    uint64_t len;
    uint32_t fd;
    uint32_t fd_flags;
    uint64_t heap_flags;
};
#define SOC_DMA_HEAP_IOCTL_ALLOC _IOWR('H', 0x0, struct soc_dma_heap_alloc)

#define PL_LIMIT  0x80000000ull /* the PL reaches low DDR, 0..2 GB */
#define SRC_BYTES ((size_t) 64 << 20)

static volatile sig_atomic_t g_stop;
static int                   g_fail;

/* SIGINT/SIGTERM only set g_stop. Every phase checks it, so an interrupted run frees the huge
 * pages (and takes its sysctl raise off) within one chunk or one 64 MB copy. An interrupt during
 * soc_pm_alloc itself is seen as soon as it returns. */
#define STOP_POINT(phase)                                \
    do {                                                 \
        if (g_stop) {                                    \
            printf("interrupted during %s\n", (phase)); \
            goto out;                                    \
        }                                                \
    } while (0)

static void on_signal(int sig) {
    (void) sig;
    g_stop = 1;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1e-9 * (double) ts.tv_nsec;
}

static void check(int ok, const char * what) {
    printf("%-58s %s\n", what, ok ? "PASS" : "FAIL");
    if (!ok) {
        g_fail = 1;
    }
}

static void print_stats(const char * when) {
    soc_pm_stats st;
    soc_pm_read_stats(&st);
    printf("hugepages %-14s nr=%ld overcommit=%ld total=%ld free=%ld rsvd=%ld surp=%ld free_2m_blocks=%ld\n", when,
           st.nr_hugepages, st.nr_overcommit, st.total, st.free, st.rsvd, st.surp, st.free_2m_blocks);
}

/* Pattern word for a physical address: different in every 8-byte word and every run. */
static uint64_t pattern(uint64_t pa, uint64_t seed) {
    uint64_t x = pa ^ seed;
    x ^= x >> 31;
    x *= 0x9E3779B97F4A7C15ull;
    return x ^ (x >> 29);
}

/* Compare a chunk's bytes through /dev/mem (uncached, O_SYNC) with the pattern.
 * full: every word; otherwise the first 64 bytes of every 4 KB page. Returns mismatches. */
static long devmem_compare(int fd, uint64_t pa, uint64_t seed, int full) {
    void * p = mmap(NULL, SOC_PM_CHUNK_BYTES, PROT_READ, MAP_SHARED, fd, (off_t) pa);
    if (p == MAP_FAILED) {
        printf("  mmap /dev/mem at 0x%09" PRIx64 ": %s\n", pa, strerror(errno));
        return -1;
    }
    const volatile uint64_t * w   = p;
    long                      bad = 0;
    size_t                    n   = SOC_PM_CHUNK_BYTES / 8;
    for (size_t i = 0; i < n; i++) {
        if (!full && (i % 512) >= 8) {
            i += 512 - 8 - 1; /* skip to the next 4 KB page */
            continue;
        }
        if (w[i] != pattern(pa + 8 * i, seed)) {
            if (bad < 3) {
                printf("  mismatch at pa 0x%09" PRIx64 ": got %016" PRIx64 "\n", pa + 8 * i, (uint64_t) w[i]);
            }
            bad++;
        }
    }
    munmap(p, SOC_PM_CHUNK_BYTES);
    return bad;
}

/* Largest allocation, in MB, the dma-heap gives (binary search), or -errno. */
static long dma_heap_max_mb(const char * path, long hi_mb) {
    int heap = open(path, O_RDWR);
    if (heap < 0) {
        return -errno;
    }
    long lo = 0, hi = hi_mb;
    while (lo < hi) {
        long                      mid = (lo + hi + 1) / 2;
        struct soc_dma_heap_alloc a   = { (uint64_t) mid << 20, 0, O_RDWR | O_CLOEXEC, 0 };
        if (ioctl(heap, SOC_DMA_HEAP_IOCTL_ALLOC, &a) == 0) {
            close((int) a.fd);
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    close(heap);
    return lo;
}

/* Chunk table logic on a made-up table, so it is tested without root or huge pages. */
static void self_test(void) {
    static const uint64_t mb = 1ull << 20;
    soc_pm_chunk          c[6];
    const uint64_t        pa[6] = { 256 * mb, 258 * mb, 260 * mb, 768 * mb, SOC_PM_PA_UNKNOWN, 1024 * mb };
    soc_pinned_mem        pm;
    memset(&pm, 0, sizeof(pm));
    pm.base     = (uint8_t *) (uintptr_t) 0x40000000u;
    pm.n_chunks = 6;
    pm.chunks   = c;
    for (size_t i = 0; i < 6; i++) {
        c[i].va = pm.base + i * SOC_PM_CHUNK_BYTES;
        c[i].pa = pa[i];
    }
    size_t first[8], len[8];
    size_t runs = soc_pm_runs(&pm, first, len, 8);
    check(runs == 4 && first[0] == 0 && len[0] == 3 && first[1] == 3 && len[1] == 1 && first[2] == 4 &&
              len[2] == 1 && first[3] == 5 && len[3] == 1,
          "self test: runs of a made-up chunk table");
    check(soc_pm_runs(&pm, first, len, 2) == 4, "self test: run count when the output is short");
    check(soc_pm_pa(&pm, pm.base + 2 * SOC_PM_CHUNK_BYTES + 0x1234) == 260 * mb + 0x1234 &&
              soc_pm_pa(&pm, pm.base + 4 * SOC_PM_CHUNK_BYTES) == SOC_PM_PA_UNKNOWN &&
              soc_pm_pa(&pm, pm.base - 1) == SOC_PM_PA_UNKNOWN &&
              soc_pm_pa(&pm, pm.base + 6 * SOC_PM_CHUNK_BYTES) == SOC_PM_PA_UNKNOWN,
          "self test: soc_pm_pa offsets and bounds");
}

static void usage(const char * argv0) {
    printf("usage: %s [options]\n"
           "  --mb N            pinned memory to ask for, MB (default 700, rounded up to 2 MB)\n"
           "  --pool            grow nr_hugepages (default: nr_overcommit_hugepages)\n"
           "  --compact         compact memory first (root)\n"
           "  --drop-caches     drop the clean page cache first (root)\n"
           "  --partial         keep what is granted if it is less than asked for\n"
           "  --fallback        accept ordinary memory (host tests, no root)\n"
           "  --hold S          keep the memory S seconds, re-checking addresses every 10 s\n"
           "  --cma BASE:MB     report chunks inside the CMA region (from dmesg)\n"
           "  --no-devmem       skip the /dev/mem read-back\n"
           "  --dma-heap PATH   also find the largest buffer PATH gives (e.g. /dev/dma_heap/reserved)\n",
           argv0);
}

int main(int argc, char ** argv) {
    size_t       mb = 700;
    unsigned     flags = 0;
    long         hold = 0;
    uint64_t     cma_base = 0, cma_bytes = 0;
    int          devmem = 1;
    const char * heap   = NULL;

    for (int i = 1; i < argc; i++) {
        const char * a = argv[i];
        if (!strcmp(a, "--mb") && i + 1 < argc) {
            mb = strtoul(argv[++i], NULL, 0);
        } else if (!strcmp(a, "--pool")) {
            flags |= SOC_PM_POOL;
        } else if (!strcmp(a, "--compact")) {
            flags |= SOC_PM_COMPACT;
        } else if (!strcmp(a, "--drop-caches")) {
            flags |= SOC_PM_DROP_CACHES;
        } else if (!strcmp(a, "--partial")) {
            flags |= SOC_PM_ALLOW_PARTIAL;
        } else if (!strcmp(a, "--fallback")) {
            flags |= SOC_PM_ALLOW_FALLBACK;
        } else if (!strcmp(a, "--hold") && i + 1 < argc) {
            hold = strtol(argv[++i], NULL, 0);
        } else if (!strcmp(a, "--cma") && i + 1 < argc) {
            char * end;
            cma_base  = strtoull(argv[++i], &end, 0);
            cma_bytes = (*end == ':' ? strtoull(end + 1, NULL, 0) : 0) << 20;
        } else if (!strcmp(a, "--no-devmem")) {
            devmem = 0;
        } else if (!strcmp(a, "--dma-heap") && i + 1 < argc) {
            heap = argv[++i];
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    /* If the reader of stdout (tee in the board script) is gone, a write must not kill the test
     * before it frees: the write just fails. */
    signal(SIGPIPE, SIG_IGN);

    self_test();
    size_t n = (mb + 1) / 2;
    printf("pinned memory test: %zu chunks of 2 MB (%zu MB), uid %d\n", n, n * 2, (int) getuid());
    print_stats("before");

    soc_pinned_mem pm;
    double         t0 = now_s();
    int            rc = soc_pm_alloc(&pm, n, flags);
    double         t1 = now_s();
    print_stats("after alloc");
    if (pm.error[0]) {
        printf("note: %s\n", pm.error);
    }
    if (rc != 0) {
        printf("soc_pm_alloc: %s after %.3f s\n", strerror(-rc), t1 - t0);
        check(0, "allocate");
        return 1;
    }
    const char * kind = pm.kind == SOC_PM_HUGE ? "huge pages" : "ordinary memory (fallback)";
    printf("granted %zu of %zu chunks (%zu MB) as %s in %.3f s, mlock %s, physical addresses %s\n", pm.n_chunks,
           pm.requested, pm.n_chunks * 2, kind, t1 - t0, pm.locked ? "ok" : "failed",
           pm.pa_known ? "known" : "unknown");
    size_t bytes = pm.n_chunks * SOC_PM_CHUNK_BYTES;
    /* soc_pm_alloc keeps exactly the chunks it maps: the alignment slack and any partial
     * shortfall of the address reservation are given back. */
    check(pm.n_chunks > 0 && (uint8_t *) pm.reserved == pm.base && pm.reserved_bytes == bytes,
          "reservation trimmed to the granted chunks");
    STOP_POINT("allocation");

    /* Fill by memcpy, as model load will: from an ordinary 64 MB buffer, repeatedly. */
    uint8_t * src = malloc(SRC_BYTES);
    if (!src) {
        printf("no memory for the 64 MB source buffer\n");
        g_fail = 1;
        goto out;
    }
    memset(src, 0x5A, SRC_BYTES);
    double t2 = now_s();
    for (size_t off = 0; off < bytes && !g_stop; off += SRC_BYTES) {
        memcpy(pm.base + off, src, bytes - off < SRC_BYTES ? bytes - off : SRC_BYTES);
    }
    double t3 = now_s();
    free(src);
    STOP_POINT("the fill");
    printf("fill %zu MB by memcpy: %.3f s (%.0f MB/s)\n", bytes >> 20, t3 - t2, (double) (bytes >> 20) / (t3 - t2));

    if (pm.pa_known) {
        uint64_t lo = UINT64_MAX, hi = 0;
        size_t   in_cma = 0;
        for (size_t i = 0; i < pm.n_chunks; i++) {
            uint64_t pa = pm.chunks[i].pa;
            lo          = pa < lo ? pa : lo;
            hi          = pa > hi ? pa : hi;
            if (cma_bytes && pa < cma_base + cma_bytes && pa + SOC_PM_CHUNK_BYTES > cma_base) {
                in_cma++;
            }
        }
        printf("physical range 0x%09" PRIx64 " .. 0x%09" PRIx64 "\n", lo, hi + SOC_PM_CHUNK_BYTES);
        check(hi + SOC_PM_CHUNK_BYTES <= PL_LIMIT, "all chunks below 2 GB (reachable by the PL)");
        check(soc_pm_pa(&pm, pm.base + bytes - 1) == pm.chunks[pm.n_chunks - 1].pa + SOC_PM_CHUNK_BYTES - 1,
              "soc_pm_pa agrees with the chunk table");
        if (cma_bytes) {
            printf("chunks inside CMA 0x%09" PRIx64 " + %" PRIu64 " MB: %zu\n", cma_base, cma_bytes >> 20, in_cma);
        }

        size_t * first = calloc(pm.n_chunks, sizeof(size_t));
        size_t * len   = calloc(pm.n_chunks, sizeof(size_t));
        size_t   runs = 0, longest = 0, single = 0, covered = 0;
        if (first && len) {
            runs = soc_pm_runs(&pm, first, len, pm.n_chunks);
            for (size_t r = 0; r < runs; r++) {
                longest = len[r] > longest ? len[r] : longest;
                single += len[r] == 1;
                covered += len[r];
            }
        }
        free(first);
        free(len);
        check(covered == pm.n_chunks, "runs cover every chunk once");
        printf("physically contiguous runs: %zu (longest %zu chunks = %zu MB, %zu single chunks)\n", runs, longest,
               longest * 2, single);

        int moved = soc_pm_recheck(&pm);
        check(moved == 0, "addresses unchanged after fill");
    }

    if (pm.pa_known && devmem) {
        /* Write a pattern, push it to DDR, then read DDR through an uncached /dev/mem mapping. */
        uint64_t seed = (uint64_t) time(NULL) * 0x100000001B3ull;
        double   t4   = now_s();
        for (size_t c = 0; c < pm.n_chunks && !g_stop; c++) {
            uint64_t * w = (uint64_t *) pm.chunks[c].va;
            for (size_t i = 0; i < SOC_PM_CHUNK_BYTES / 8; i++) {
                w[i] = pattern(pm.chunks[c].pa + 8 * i, seed);
            }
        }
        STOP_POINT("the pattern write");
        soc_pm_clean(pm.base, bytes);
        double t5 = now_s();
        printf("pattern write and cache clean: %.3f s\n", t5 - t4);

        int fd = open("/dev/mem", O_RDONLY | O_SYNC);
        if (fd < 0) {
            printf("open /dev/mem: %s\n", strerror(errno));
            check(0, "read-back through /dev/mem");
        } else {
            long   bad = 0, checked = 0;
            size_t full_idx[3] = { 0, pm.n_chunks / 2, pm.n_chunks - 1 };
            for (size_t c = 0; c < pm.n_chunks && !g_stop; c++) {
                int full = c == full_idx[0] || c == full_idx[1] || c == full_idx[2];
                long r   = devmem_compare(fd, pm.chunks[c].pa, seed, full);
                bad += r < 0 ? 1 : r;
                checked++;
            }
            close(fd);
            STOP_POINT("the /dev/mem read-back");
            printf("read-back: %ld chunks (3 in full, the rest 64 B of every 4 KB page) in %.3f s, %ld mismatches\n",
                   checked, now_s() - t5, bad);
            check(bad == 0, "read-back through /dev/mem matches");
        }
    } else if (pm.kind == SOC_PM_HUGE || devmem) {
        printf("read-back through /dev/mem skipped: %s\n", pm.pa_known ? "--no-devmem" : "no physical addresses");
    }

    for (long t = 0; t < hold; t += 10) {
        sleep(hold - t < 10 ? (unsigned) (hold - t) : 10u);
        STOP_POINT("the hold");
        if (pm.pa_known) {
            int moved = soc_pm_recheck(&pm);
            printf("hold %lds: %d chunks moved\n", t + 10 < hold ? t + 10 : hold, moved);
            if (moved != 0) {
                g_fail = 1;
            }
        }
    }

out:;
    double t6 = now_s();
    soc_pm_free(&pm);
    printf("free: %.3f s\n", now_s() - t6);
    print_stats("after free");
    if (g_stop) {
        printf("RESULT: INTERRUPTED\n");
        return 130;
    }

    if (heap) {
        long m = dma_heap_max_mb(heap, 256);
        if (m < 0) {
            printf("dma-heap %s: %s\n", heap, strerror((int) -m));
        } else {
            printf("dma-heap %s: largest buffer %ld MB\n", heap, m);
        }
    }

    printf("%s\n", g_fail ? "RESULT: FAIL" : "RESULT: PASS");
    return g_fail;
}
