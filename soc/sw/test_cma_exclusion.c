#define _GNU_SOURCE
#define SOC_PM_LOCK_FILE "/tmp/soc-cma-exclusion-test.lock"
#include <sys/types.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
static void * fake_mmap(void *, size_t, int, int, int, off_t);
static int fake_munmap(void *, size_t);
static ssize_t fake_pread(int, void *, size_t, off_t);
static int fake_open(const char *, int, ...);
#define mmap fake_mmap
#define munmap fake_munmap
#define pread fake_pread
#define open fake_open
#include "pinned_mem.c"
#undef mmap
#undef munmap
#undef pread
#undef open
#undef NDEBUG
#include <assert.h>

static void * candidates[3];
static size_t allocated;
static int refused_held;

static void * fake_mmap(void * addr, size_t size, int prot, int flags, int fd, off_t offset) {
    if (flags & MAP_HUGETLB) {
        assert(allocated < 3);
        if (allocated) { assert(refused_held); }
        void * p = mmap(addr, size, prot, flags & ~MAP_HUGETLB, fd, offset);
        assert(p != MAP_FAILED);
        memset(p, (int) allocated + 1, size);
        candidates[allocated++] = p;
        if (allocated == 1) { refused_held = 1; }
        return p;
    }
    return mmap(addr, size, prot, flags, fd, offset);
}
static int fake_munmap(void * addr, size_t size) {
    if (addr == candidates[0]) {
        assert(allocated == 3);
        refused_held = 0;
    }
    return munmap(addr, size);
}
static ssize_t fake_pread(int fd, void * data, size_t size, off_t offset) {
    (void) fd;
    assert(size == sizeof(uint64_t));
    uintptr_t va = (uintptr_t) (offset / 8) * 4096;
    for (size_t i = 0; i < allocated; i++) {
        uintptr_t base = (uintptr_t) candidates[i];
        if (va >= base && va - base < SOC_PM_CHUNK_BYTES) {
            uint64_t pa = i ? 0x800000 + (i - 1) * SOC_PM_CHUNK_BYTES : 0x400000;
            *(uint64_t *) data = PAGEMAP_PRESENT | ((pa + va - base) / 4096);
            return sizeof(uint64_t);
        }
    }
    assert(0);
    return -1;
}
static int fake_open(const char * path, int flags, ...) {
    if (!strcmp(path, SYSCTL_OVER) && (flags & O_WRONLY)) { return open("/dev/null", flags); }
    return open(path, flags, 0600);
}
int main(void) {
    assert(sysconf(_SC_PAGESIZE) == 4096);
    setenv("SOC_PM_CMA", "0x400000:2", 1);
    soc_pinned_mem pm = {0};
    assert(map_huge_no_cma(&pm, 2) == 2);
    assert(allocated == 3 && !refused_held);
    assert(pm.base[0] == 2 && pm.base[SOC_PM_CHUNK_BYTES] == 3);
    soc_pm_free(&pm);
    uint64_t start, bytes;
    setenv("SOC_PM_CMA", "bad", 1);
    assert(cma_range(&start, &bytes) == -EINVAL);
    setenv("SOC_PM_CMA", "0xffffffffffffffff:2", 1);
    assert(cma_range(&start, &bytes) == -EINVAL);
    puts("CMA exclusion: rejected page held through replacement allocation; accepted pages compacted; invalid ranges refused PASS");
    return 0;
}
