/* Pinned memory for the GEMV accelerator: 2 MB huge pages with known physical addresses.
 *
 * The accelerator reads weights, activations and results by physical address
 * (soc/docs/INTERFACE.md section 4). This helper reserves 2 MB huge pages, maps them as one
 * virtually contiguous region, and reports each chunk's physical address from
 * /proc/self/pagemap. Pages overlapping CMA are rejected and held until allocation finishes,
 * because CMA can migrate borrowed huge pages. CMA is discovered from debugfs or the kernel
 * log, or supplied as SOC_PM_CMA=BASE:MB. Missing range information refuses physical memory.
 * Results on the board: soc/sw/BRINGUP.md.
 *
 * Needs root on the board: raising the huge-page limits, and reading physical addresses from
 * pagemap (the kernel reports 0 to other users). With SOC_PM_ALLOW_FALLBACK, a run without
 * huge pages or without root gets ordinary memory with unknown physical addresses, for host
 * tests. Such memory must never be handed to the accelerator.
 */
#ifndef SOC_PINNED_MEM_H
#define SOC_PINNED_MEM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SOC_PM_CHUNK_SHIFT 21u
#define SOC_PM_CHUNK_BYTES ((size_t) 1 << SOC_PM_CHUNK_SHIFT)
#define SOC_PM_PA_UNKNOWN  UINT64_MAX
#ifndef SOC_PM_LOCK_FILE
#    define SOC_PM_LOCK_FILE "/run/soc-pinned-mem.lock" /* 0600, root only, like the sysctls */
#endif

/* soc_pm_alloc flags */
#define SOC_PM_ALLOW_FALLBACK (1u << 0) /* ordinary memory if huge pages or root are missing */
#define SOC_PM_ALLOW_PARTIAL  (1u << 1) /* keep fewer chunks than asked instead of failing */
#define SOC_PM_POOL           (1u << 2) /* grow nr_hugepages instead of nr_overcommit_hugepages */
#define SOC_PM_COMPACT        (1u << 3) /* compact memory before allocating (root) */
#define SOC_PM_DROP_CACHES    (1u << 4) /* drop the clean page cache before allocating (root) */

enum soc_pm_kind {
    SOC_PM_NONE     = 0,
    SOC_PM_HUGE     = 1, /* 2 MB huge pages; physical addresses known if pa_known */
    SOC_PM_FALLBACK = 2, /* ordinary memory; not usable by the accelerator */
};

typedef struct {
    void *   va;
    uint64_t pa; /* SOC_PM_PA_UNKNOWN when pagemap gave no address */
} soc_pm_chunk;

typedef struct {
    enum soc_pm_kind kind;
    int              pa_known;  /* every chunk has a physical address */
    int              locked;    /* mlock succeeded */
    size_t           n_chunks;  /* chunks mapped */
    size_t           requested; /* chunks asked for */
    uint8_t *        base;      /* n_chunks * SOC_PM_CHUNK_BYTES, 2 MB aligned */
    soc_pm_chunk *   chunks;
    /* pages this allocation added to each sysctl, taken off again on free; 0 if untouched.
     * Relative, so another process's raise in between is kept. */
    long             raised_nr_hugepages;
    long             raised_nr_overcommit;
    void *           reserved;       /* virtual range held for the mapping; after a successful
                                        alloc it is exactly base .. base + n_chunks chunks */
    size_t           reserved_bytes;
    char             error[256];     /* problems met, in order, e.g. why huge pages were not used */
} soc_pinned_mem;

/* Map n_chunks chunks of 2 MB. Returns 0 on success, otherwise -errno; pm->error says why.
 * Without SOC_PM_ALLOW_PARTIAL, getting fewer than n_chunks huge pages is a failure (or a
 * fallback, with SOC_PM_ALLOW_FALLBACK). */
int  soc_pm_alloc(soc_pinned_mem * pm, size_t n_chunks, unsigned flags);
/* Unmap, give the huge pages back to the kernel, and take this allocation's raise off the
 * sysctls (never below 0). Safe to call twice. Users of this helper serialize their sysctl
 * updates with flock on SOC_PM_LOCK_FILE. */
void soc_pm_free(soc_pinned_mem * pm);

/* Physical address of a byte in the region, from the chunk table. SOC_PM_PA_UNKNOWN if
 * outside the region or unknown. */
uint64_t soc_pm_pa(const soc_pinned_mem * pm, const void * va);

/* Re-read pagemap for every chunk. Returns how many chunks changed address (expected: 0),
 * or -errno. Also checks each chunk is 512 consecutive 4 KB frames. */
int soc_pm_recheck(soc_pinned_mem * pm);

/* Physical address of one virtual address via /proc/self/pagemap, any memory.
 * SOC_PM_PA_UNKNOWN if not present or not readable. */
uint64_t soc_pm_virt_to_phys(const void * va);

/* Runs of physically adjacent chunks (chunk i+1 starts where chunk i ends). Writes the start
 * chunk index and length of each run, at most max_runs of them; returns the number of runs.
 * v1 hardware has no address translation, so one job covers at most one run
 * (INTERFACE.md section 4.4). */
size_t soc_pm_runs(const soc_pinned_mem * pm, size_t * first, size_t * len, size_t max_runs);

/* Cache maintenance for the non-coherent HP port. clean: write dirty lines to DDR before the
 * accelerator reads (DC CVAC). inval: clean and invalidate before the CPU reads what the
 * accelerator wrote (DC CIVAC). No-ops on hosts other than AArch64. */
void soc_pm_clean(const void * va, size_t len);
void soc_pm_inval(const void * va, size_t len);

/* Huge-page counters from /proc/meminfo and /proc/sys/vm, for reports. Missing values are -1. */
typedef struct {
    long nr_hugepages;
    long nr_overcommit;
    long total;
    long free;
    long rsvd;
    long surp;
    long free_2m_blocks; /* free buddy blocks of order >= 9, in 2 MB units (/proc/buddyinfo) */
} soc_pm_stats;
void soc_pm_read_stats(soc_pm_stats * st);

#ifdef __cplusplus
}
#endif

#endif /* SOC_PINNED_MEM_H */
