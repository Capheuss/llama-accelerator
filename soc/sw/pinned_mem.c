/* Pinned memory for the GEMV accelerator. See pinned_mem.h. */
#define _GNU_SOURCE
#include "pinned_mem.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef MAP_HUGETLB
#    define MAP_HUGETLB 0x40000
#endif

#define SYSCTL_NR       "/proc/sys/vm/nr_hugepages"
#define SYSCTL_OVER     "/proc/sys/vm/nr_overcommit_hugepages"
#define SYSCTL_COMPACT  "/proc/sys/vm/compact_memory"
#define SYSCTL_DROP     "/proc/sys/vm/drop_caches"
#define PAGEMAP_PRESENT (1ull << 63)
#define PAGEMAP_PFN     ((1ull << 55) - 1)

/* Append a problem to pm->error, so the first cause is not lost behind its consequences. */
static void set_error(soc_pinned_mem * pm, const char * fmt, ...) {
    size_t used = strlen(pm->error);
    if (used > 0 && used + 2 < sizeof(pm->error)) {
        memcpy(pm->error + used, "; ", 3);
        used += 2;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(pm->error + used, sizeof(pm->error) - used, fmt, ap);
    va_end(ap);
}

static long read_long(const char * path) {
    FILE * f = fopen(path, "r");
    long   v = -1;
    if (f) {
        if (fscanf(f, "%ld", &v) != 1) {
            v = -1;
        }
        fclose(f);
    }
    return v;
}

static int write_long(const char * path, long v) {
    char buf[32];
    int  n  = snprintf(buf, sizeof(buf), "%ld\n", v);
    int  fd = open(path, O_WRONLY);
    if (fd < 0) {
        return -errno;
    }
    int rc = write(fd, buf, (size_t) n) == n ? 0 : -errno;
    close(fd);
    return rc;
}

void soc_pm_read_stats(soc_pm_stats * st) {
    st->nr_hugepages   = read_long(SYSCTL_NR);
    st->nr_overcommit  = read_long(SYSCTL_OVER);
    st->total          = -1;
    st->free           = -1;
    st->rsvd           = -1;
    st->surp           = -1;
    st->free_2m_blocks = -1;

    char   line[256];
    FILE * f = fopen("/proc/meminfo", "r");
    if (f) {
        while (fgets(line, sizeof(line), f)) {
            long v;
            if (sscanf(line, "HugePages_Total: %ld", &v) == 1) {
                st->total = v;
            } else if (sscanf(line, "HugePages_Free: %ld", &v) == 1) {
                st->free = v;
            } else if (sscanf(line, "HugePages_Rsvd: %ld", &v) == 1) {
                st->rsvd = v;
            } else if (sscanf(line, "HugePages_Surp: %ld", &v) == 1) {
                st->surp = v;
            }
        }
        fclose(f);
    }

    /* "Node 0, zone   DMA32  c0 c1 ... c10": count of free blocks of each order */
    f = fopen("/proc/buddyinfo", "r");
    if (f) {
        long blocks = 0;
        while (fgets(line, sizeof(line), f)) {
            char * p = strstr(line, "zone");
            if (!p) {
                continue;
            }
            p += 4;
            while (*p == ' ') {
                p++;
            }
            while (*p && *p != ' ') {
                p++; /* zone name */
            }
            for (int order = 0;; order++) {
                char * end;
                long   c = strtol(p, &end, 10);
                if (end == p) {
                    break;
                }
                p = end;
                if (order >= 9) {
                    blocks += c << (order - 9);
                }
            }
        }
        fclose(f);
        st->free_2m_blocks = blocks;
    }
}

uint64_t soc_pm_virt_to_phys(const void * va) {
    long page = sysconf(_SC_PAGESIZE);
    int  fd   = open("/proc/self/pagemap", O_RDONLY);
    if (fd < 0) {
        return SOC_PM_PA_UNKNOWN;
    }
    uint64_t  entry = 0;
    uintptr_t v     = (uintptr_t) va;
    off_t     off   = (off_t) (v / (uintptr_t) page) * (off_t) sizeof(entry);
    ssize_t   n     = pread(fd, &entry, sizeof(entry), off);
    close(fd);
    /* Without CAP_SYS_ADMIN the kernel reports present pages with PFN 0. */
    if (n != (ssize_t) sizeof(entry) || !(entry & PAGEMAP_PRESENT) || (entry & PAGEMAP_PFN) == 0) {
        return SOC_PM_PA_UNKNOWN;
    }
    return (entry & PAGEMAP_PFN) * (uint64_t) page + (v % (uintptr_t) page);
}

/* Physical address of a chunk, checking that its last 4 KB page follows on from the first. */
static uint64_t chunk_pa(const uint8_t * va) {
    uint64_t first = soc_pm_virt_to_phys(va);
    uint64_t last  = soc_pm_virt_to_phys(va + SOC_PM_CHUNK_BYTES - 1);
    if (first == SOC_PM_PA_UNKNOWN || last != first + SOC_PM_CHUNK_BYTES - 1) {
        return SOC_PM_PA_UNKNOWN;
    }
    return first;
}

/* Hold a virtual range big enough for n chunks at a 2 MB aligned base. */
static uint8_t * reserve_range(soc_pinned_mem * pm, size_t n_chunks) {
    size_t bytes = (n_chunks + 1) * SOC_PM_CHUNK_BYTES;
    void * p     = mmap(NULL, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        return NULL;
    }
    pm->reserved       = p;
    pm->reserved_bytes = bytes;
    uintptr_t base     = ((uintptr_t) p + SOC_PM_CHUNK_BYTES - 1) & ~(uintptr_t) (SOC_PM_CHUNK_BYTES - 1);
    return (uint8_t *) base;
}

static void release_range(soc_pinned_mem * pm) {
    if (pm->reserved) {
        munmap(pm->reserved, pm->reserved_bytes);
    }
    pm->reserved       = NULL;
    pm->reserved_bytes = 0;
    pm->base           = NULL;
    pm->n_chunks       = 0;
}

static void restore_sysctls(soc_pinned_mem * pm) {
    if (pm->saved_nr_hugepages >= 0) {
        write_long(SYSCTL_NR, pm->saved_nr_hugepages);
    }
    if (pm->saved_nr_overcommit >= 0) {
        write_long(SYSCTL_OVER, pm->saved_nr_overcommit);
    }
    pm->saved_nr_hugepages  = -1;
    pm->saved_nr_overcommit = -1;
}

/* Map up to n huge chunks one at a time, so a shortage shows as a count instead of a failure.
 * Returns the number mapped. */
static size_t map_huge(soc_pinned_mem * pm, size_t n_chunks) {
    uint8_t * base = reserve_range(pm, n_chunks);
    if (!base) {
        set_error(pm, "reserving %zu MB of address space failed: %s", n_chunks * 2, strerror(errno));
        return 0;
    }
    pm->base = base;
    size_t got = 0;
    for (; got < n_chunks; got++) {
        void * want = base + got * SOC_PM_CHUNK_BYTES;
        void * p    = mmap(want, SOC_PM_CHUNK_BYTES, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_FIXED | MAP_POPULATE, -1, 0);
        if (p == MAP_FAILED) {
            set_error(pm, "huge page %zu of %zu: %s", got + 1, n_chunks, strerror(errno));
            break;
        }
    }
    pm->n_chunks = got;
    return got;
}

static int map_fallback(soc_pinned_mem * pm, size_t n_chunks) {
    uint8_t * base = reserve_range(pm, n_chunks);
    if (!base) {
        return -errno;
    }
    void * p = mmap(base, n_chunks * SOC_PM_CHUNK_BYTES, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_POPULATE, -1, 0);
    if (p == MAP_FAILED) {
        int rc = -errno;
        release_range(pm);
        return rc;
    }
    pm->base     = base;
    pm->n_chunks = n_chunks;
    pm->kind     = SOC_PM_FALLBACK;
    return 0;
}

static int fill_chunks(soc_pinned_mem * pm) {
    pm->chunks = calloc(pm->n_chunks, sizeof(*pm->chunks));
    if (!pm->chunks) {
        return -ENOMEM;
    }
    pm->locked   = mlock(pm->base, pm->n_chunks * SOC_PM_CHUNK_BYTES) == 0;
    pm->pa_known = pm->kind == SOC_PM_HUGE;
    for (size_t i = 0; i < pm->n_chunks; i++) {
        pm->chunks[i].va = pm->base + i * SOC_PM_CHUNK_BYTES;
        pm->chunks[i].pa = pm->kind == SOC_PM_HUGE ? chunk_pa(pm->chunks[i].va) : SOC_PM_PA_UNKNOWN;
        if (pm->chunks[i].pa == SOC_PM_PA_UNKNOWN) {
            pm->pa_known = 0;
        }
    }
    return 0;
}

int soc_pm_alloc(soc_pinned_mem * pm, size_t n_chunks, unsigned flags) {
    memset(pm, 0, sizeof(*pm));
    pm->saved_nr_hugepages  = -1;
    pm->saved_nr_overcommit = -1;
    pm->requested           = n_chunks;
    if (n_chunks == 0) {
        set_error(pm, "no chunks asked for");
        return -EINVAL;
    }

    if (flags & SOC_PM_DROP_CACHES) {
        sync();
        int rc = write_long(SYSCTL_DROP, 1);
        if (rc != 0) {
            set_error(pm, "drop_caches: %s", strerror(-rc));
        }
    }
    if (flags & SOC_PM_COMPACT) {
        int rc = write_long(SYSCTL_COMPACT, 1);
        if (rc != 0) {
            set_error(pm, "compact_memory: %s", strerror(-rc));
        }
    }

    /* Raise the limit by what the free pool cannot cover. Overcommit (surplus) pages go back to
     * the kernel as soon as they are unmapped, even if the process dies; pool pages stay
     * reserved until nr_hugepages is lowered again. */
    soc_pm_stats st;
    soc_pm_read_stats(&st);
    long avail = st.free >= 0 && st.rsvd >= 0 ? st.free - st.rsvd : 0;
    long need  = (long) n_chunks - (avail > 0 ? avail : 0);
    if (need > 0) {
        const char * path = (flags & SOC_PM_POOL) ? SYSCTL_NR : SYSCTL_OVER;
        long         cur  = (flags & SOC_PM_POOL) ? st.nr_hugepages : st.nr_overcommit;
        int          rc   = cur >= 0 ? write_long(path, cur + need) : -ENOENT;
        if (rc == 0) {
            if (flags & SOC_PM_POOL) {
                pm->saved_nr_hugepages = cur;
            } else {
                pm->saved_nr_overcommit = cur;
            }
        } else {
            set_error(pm, "cannot raise %s: %s", path, strerror(-rc));
        }
    }

    pm->kind  = SOC_PM_HUGE;
    size_t got = map_huge(pm, n_chunks);
    int    ok  = got > 0 && (got == n_chunks || (flags & SOC_PM_ALLOW_PARTIAL));
    if (ok) {
        /* Give back any part of the reservation that is not used. */
        if (got < n_chunks) {
            uint8_t * end  = pm->base + got * SOC_PM_CHUNK_BYTES;
            uint8_t * rend = (uint8_t *) pm->reserved + pm->reserved_bytes;
            munmap(end, (size_t) (rend - end));
            pm->reserved_bytes = (size_t) (end - (uint8_t *) pm->reserved);
        }
        int rc = fill_chunks(pm);
        if (rc != 0) {
            soc_pm_free(pm);
            return rc;
        }
        if (pm->pa_known) {
            return 0;
        }
        set_error(pm, "no physical addresses from /proc/self/pagemap (needs root)");
        if (flags & SOC_PM_ALLOW_FALLBACK) {
            return 0;
        }
        soc_pm_free(pm);
        return -EPERM;
    }

    /* Not enough huge pages: give back what was mapped. */
    release_range(pm);
    restore_sysctls(pm);
    if (!(flags & SOC_PM_ALLOW_FALLBACK)) {
        pm->kind = SOC_PM_NONE;
        return -ENOMEM;
    }
    int rc = map_fallback(pm, n_chunks);
    if (rc == 0) {
        rc = fill_chunks(pm);
    }
    if (rc != 0) {
        soc_pm_free(pm);
    }
    return rc;
}

void soc_pm_free(soc_pinned_mem * pm) {
    release_range(pm);
    restore_sysctls(pm);
    free(pm->chunks);
    pm->chunks   = NULL;
    pm->kind     = SOC_PM_NONE;
    pm->pa_known = 0;
    pm->locked   = 0;
}

uint64_t soc_pm_pa(const soc_pinned_mem * pm, const void * va) {
    uintptr_t v    = (uintptr_t) va;
    uintptr_t base = (uintptr_t) pm->base;
    if (!pm->chunks || v < base || v - base >= pm->n_chunks * SOC_PM_CHUNK_BYTES) {
        return SOC_PM_PA_UNKNOWN;
    }
    uintptr_t off = v - base;
    uint64_t  pa  = pm->chunks[off >> SOC_PM_CHUNK_SHIFT].pa;
    return pa == SOC_PM_PA_UNKNOWN ? pa : pa + (off & (SOC_PM_CHUNK_BYTES - 1));
}

int soc_pm_recheck(soc_pinned_mem * pm) {
    if (pm->kind != SOC_PM_HUGE || !pm->pa_known) {
        return -EINVAL;
    }
    int changed = 0;
    for (size_t i = 0; i < pm->n_chunks; i++) {
        uint64_t pa = chunk_pa(pm->chunks[i].va);
        if (pa != pm->chunks[i].pa) {
            changed++;
        }
    }
    return changed;
}

size_t soc_pm_runs(const soc_pinned_mem * pm, size_t * first, size_t * len, size_t max_runs) {
    size_t runs = 0;
    for (size_t i = 0; i < pm->n_chunks;) {
        size_t j = i + 1;
        while (j < pm->n_chunks && pm->chunks[j - 1].pa != SOC_PM_PA_UNKNOWN &&
               pm->chunks[j].pa == pm->chunks[j - 1].pa + SOC_PM_CHUNK_BYTES) {
            j++;
        }
        if (runs < max_runs) {
            first[runs] = i;
            len[runs]   = j - i;
        }
        runs++;
        i = j;
    }
    return runs;
}

#if defined(__aarch64__)
static size_t dcache_line(void) {
    uint64_t ctr;
    __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
    return (size_t) 4 << ((ctr >> 16) & 0xF);
}

void soc_pm_clean(const void * va, size_t len) {
    size_t    line = dcache_line();
    uintptr_t p    = (uintptr_t) va & ~(uintptr_t) (line - 1);
    for (; p < (uintptr_t) va + len; p += line) {
        __asm__ volatile("dc cvac, %0" : : "r"(p) : "memory");
    }
    __asm__ volatile("dsb sy" : : : "memory");
}

void soc_pm_inval(const void * va, size_t len) {
    size_t    line = dcache_line();
    uintptr_t p    = (uintptr_t) va & ~(uintptr_t) (line - 1);
    for (; p < (uintptr_t) va + len; p += line) {
        __asm__ volatile("dc civac, %0" : : "r"(p) : "memory");
    }
    __asm__ volatile("dsb sy" : : : "memory");
}
#else
void soc_pm_clean(const void * va, size_t len) {
    (void) va;
    (void) len;
}

void soc_pm_inval(const void * va, size_t len) {
    (void) va;
    (void) len;
}
#endif
