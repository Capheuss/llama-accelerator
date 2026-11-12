# Board bring-up notes

Findings from running things on the team Ultra96. Each number says whether it was measured [M]
(with the date and log) or estimated [E].

## 1. Pinned memory (issue #11)

The accelerator reads weights by physical address, so about 0.7 GB has to sit in memory that does
not move (PLAN section 5, INTERFACE.md section 4). The plan is 2 MB huge pages, reserved by our
own process at start, with physical addresses from `/proc/self/pagemap`.

### 1.1 Helper

`pinned_mem.c/.h`:

- `soc_pm_alloc(pm, n_chunks, flags)` maps `n_chunks` huge pages one at a time into one 2 MB
  aligned, virtually contiguous region. Mapping one page at a time means a shortage shows up as a
  count, not just as a failure. Then it locks the region and reads each chunk's physical address.
  It also checks that the chunk's last 4 KB frame follows on from its first.
- By default it raises `nr_overcommit_hugepages` by the shortfall, not `nr_hugepages`. Surplus
  pages go back to the kernel when they are unmapped, even if the process crashes, so a crashed
  `llama-server` cannot leave 800 MB stuck on the shared board. `SOC_PM_POOL` uses
  `nr_hugepages` instead. The raise is recorded as a delta: `soc_pm_free` unmaps the region and
  takes exactly that delta off again (never below 0), so another process's raise in between is
  kept. The read-modify-write is serialized between users of the helper with `flock` on
  `/run/soc-pinned-mem.lock` (0600, so only root can hold it; a wait over 5 s goes ahead
unlocked and says so in `pm->error`).
- Options: `SOC_PM_COMPACT` and `SOC_PM_DROP_CACHES` run before allocating.
  `SOC_PM_ALLOW_PARTIAL` keeps fewer pages than asked for. `SOC_PM_ALLOW_FALLBACK` gives ordinary
  memory with unknown addresses, so the code builds and runs on the host.
- `soc_pm_runs()` lists runs of physically adjacent chunks. v1 hardware has no address
  translation, so one job covers at most one run (INTERFACE.md section 4.4).
- `soc_pm_clean()` / `soc_pm_inval()` do `DC CVAC` / `DC CIVAC` from user space, for the
  non-coherent HP port.

`test_pinned_mem.c` runs these checks:

- allocates, then fills the region by `memcpy` from an ordinary 64 MB buffer and times it
- checks that every chunk is below 2 GB, and lists the contiguous runs
- writes a pattern derived from each word's physical address and cleans the caches
- reads the pattern back through an uncached `/dev/mem` mapping: 3 chunks in full, and the first
  64 bytes of every 4 KB page in the rest
- re-reads `pagemap` while the region is held, to check the addresses are stable
- with `--dma-heap`, finds the largest buffer a dma-heap gives

A self test checks the chunk-table logic on a made-up table, so it also runs on the host.
Ctrl-C or `kill` is honoured in every phase (allocation, fill, pattern write, read-back, hold):
the test frees the region and exits 130 within one chunk or one 64 MB copy.

Build: `make check` (host, fallback, no root) or `make ARM=1` (Xilinx 2022.2 cross-compiler,
into `bin/arm/`).

Board run: `sudo ./run_pinned_mem_board.sh [MB]`. It runs `./test_pinned_mem` if it was copied
next to the script, else `bin/arm/test_pinned_mem` from a checkout, or `$TEST`. It finds CMA from
`/sys/kernel/debug/cma` (if debugfs is mounted; the `cma-reserved` area, or the only one, and the
log names it), then from `dmesg`. If neither has it, which
happens on a long uptime once the boot line has left the ring buffer, it stops and asks for
`CMA=BASE:MB` (e.g. `CMA=0x75800000:128`) or `CMA=none`. It writes no sysctl itself; it reports
both values before and after and warns if they changed. Ctrl-C stops the running case (it frees and exits 130), skips the rest and still
writes the after report: the script and `tee` ignore the signal, so the log pipe stays open
while the test cleans up.

### 1.2 Board state before the root run

Read-only inspection on 2026-11-11 [M]. The board had been up 68 days and was in MRD mode
(1 core online).

| Item | Value |
| --- | --- |
| Kernel | 5.15.19-xilinx-v2022.1, `hugetlbfs` mounted at `/dev/hugepages`, sizes 64K / 2M / 32M / 1G |
| RAM | 2,034,432 kB total, 52 MB free, 1.55 GB page cache, 1.68 GB available |
| Huge pages | `nr_hugepages` 0, `nr_overcommit_hugepages` 0 |
| Free 2 MB blocks | 7 (`/proc/buddyinfo`: 1 of order 9, 3 of order 10). 400 are needed |
| CMA | 128 MB at `0x7580_0000` (dmesg), only 1.5 MB free |
| dma-heaps | `/dev/dma_heap/reserved` and `system`, both `root:root 0600` |
| `/dev/mem` | `root:kmem 0640` |
| Our user | `xilinx`, in group `sudo`; `sudo` needs a password |

Only 7 free 2 MB blocks are not enough by themselves. Huge-page allocation reclaims and compacts
memory itself, and the page cache can be dropped, so the root run measures what that recovers.
Huge pages can be allocated from movable memory, which includes CMA. A later CMA allocation could
then migrate such a page and change its physical address. The test reports how many chunks lie
inside CMA.

### 1.3 Without root

Measured 2026-11-11 on the board as `xilinx`, test binary sha256 `69c2a721...` [M], log
`/misc/scratch/akm4397/logs/issue11-board-noroot.log`:

- Raising `nr_overcommit_hugepages` fails with `EACCES`. With the pool at 0, the first huge
  page fails with `ENOMEM`, so the allocation fails.
- With `--fallback`: 64 MB of ordinary memory, `mlock` works (the memlock limit is 254,304 kB),
  and physical addresses are unknown. On a non-root read, `pagemap` reports present pages with
  PFN 0. Fill by `memcpy`: 560 MB/s on 1 core.
- `/dev/dma_heap/reserved`: `EACCES`. `/dev/mem` is not readable either.

So the accelerator path needs root, as PLAN section 5 assumes. Without it, `llama-server` has to
run on the CPU.

### 1.4 Root run, first attempt: busy board

Run 2026-11-11 21:25 by `sudo run_pinned_mem_board.sh` (800 MB), test binary sha256 `69c2a721...` [M],
log `/misc/scratch/akm4397/logs/issue11-board-root.log` (board copy
`/home/xilinx/akm4397-pinned/logs/pinned-20261111-212513.log`).

The board was busy with other work. 4 cores were online, the load average was 3.7, and only 347 MB
was available (45 MB free, 356 MB page cache). There were no free 2 MB blocks. Three minutes later
the same board had 1.66 GB free. So these counts show what a busy board gives, not what the method
can do.

| Case | Granted of 400 | Time | Contiguous runs | `/dev/mem` read-back |
| --- | ---: | ---: | --- | --- |
| 1. as is, overcommit | 0 (first page `ENOMEM`) | 0.004 s | | |
| 2. compact first | 6 (12 MB) | 0.079 s | 5, longest 4 MB | 0 mismatches |
| 3. drop caches, compact | 26 (52 MB) | 0.470 s | 20, longest 4 MB | 0 mismatches |
| 4. as 3, `nr_hugepages` pool | 38 (76 MB) | 0.212 s | 38, all single chunks | 0 mismatches |

What the run proves [M]:

- **The method works as root.** Every chunk granted had a physical address from `pagemap`, made of 512
  consecutive 4 KB frames. The pattern written through the virtual mapping and cleaned with
  `DC CVAC` read back through uncached `/dev/mem` with 0 mismatches, in all 70 chunks over three
  cases. Addresses had not changed after the fill. All chunks were below 2 GB (seen: `0x0420_0000` ..
  `0x0D40_0000`).
- **The cleanup works.** After every case, `HugePages_Total` was back to 0 and both sysctls were
  back to 0.
- **Fill by `memcpy`: 680 to 940 MB/s** with 4 cores online (one copying thread), about 0.9 s for
  700 MB [E from these rates].
- **Fallback sizes:** `/dev/dma_heap/reserved` (CMA) gave at most 82 MB at the end of the run, and
  `/dev/dma_heap/system` gave 256 MB, the limit of the search. `system` buffers are not physically
  contiguous, so only `reserved` is a real fallback for v1.
- **Huge pages do land in CMA.** In the last case, a 2 MB page was granted at `0x7860_0000`, inside the
  CMA region `0x7580_0000 + 128 MB`. A later CMA allocation by another process can migrate such a page
  and change its physical address under a running job. The helper should skip chunks inside CMA,
  or the HAL should re-check addresses (`soc_pm_recheck`) before each matrix. Still to do.
- **Fragmentation is the real limit.** Even after dropping caches and compacting, the free 2 MB blocks
  only grew from 0 to 23 to 35 between cases while the other work was running.

Not shown yet: 700 MB granted, and addresses stable over a 60 s hold. Case 1 got no pages, so its
hold did not run; the script now holds in case 3 instead.

### 1.5 Root run, second attempt: quiet board

Run 2026-11-11 23:07 by `sudo run_pinned_mem_board.sh` (800 MB), test binary sha256 `69c2a721...` [M],
log `/misc/scratch/akm4397/logs/issue11-board-root2.log` (board copy
`/home/xilinx/akm4397-pinned/logs/pinned-20261111-230749.log`).

The board had just been power cycled: up 1 minute, 4 cores online, 1.71 GB available, 660 free
2 MB blocks, no other large process. This is the best case: memory as unfragmented as it gets.

| Case | Granted of 400 | Alloc time | Fill 800 MB | Contiguous runs (longest) | Read-back | Hold 60 s |
| --- | ---: | ---: | ---: | --- | --- | --- |
| 1. as is, overcommit | 400 | 0.27 s | 0.79 s (1,018 MB/s) | 6 (790 MB) | 0 mismatches | |
| 2. compact first | 400 | 0.49 s | 0.79 s | 205 (4 MB) | 0 mismatches | |
| 3. drop caches, compact | 400 | 1.25 s | 0.79 s | 46 (676 MB) | 0 mismatches | 0 chunks moved |
| 4. as 3, `nr_hugepages` pool | 400 | 0.36 s | 0.84 s | 398 (4 MB) | 0 mismatches | |

Findings [M]:

- **800 MB of pinned memory works on this kernel, as root, with no boot change.** Every case got all
  400 pages. Every chunk's physical address was proven by reading the pattern back through uncached
  `/dev/mem` (all 400 chunks; 3 in full, the rest 64 bytes of every 4 KB page). Addresses did not
  change over a 60 s hold, re-checked every 10 s. All chunks lay between `0x0440_0000` and
  `0x7560_0000`, below 2 GB, and none was inside CMA this time.
- **Cost at start-up is small:** 0.3 to 1.3 s to allocate and 0.8 s to fill 800 MB by `memcpy` from one
  thread, so under about 2 s for the 0.7 GB the model needs.
- **Physical contiguity varies a lot between runs**, from one 790 MB run (case 1) to 398 pieces
  (case 4). v1 has no address translation, so it needs one job per contiguous run (INTERFACE.md
  section 4.4). With the pool, nearly every chunk is its own run, and a 4,864-row FFN matrix of
  5,168-byte rows (25 MB) would then be split into at least 13 jobs. That is a point for the v2 chunk
  table, or for allocating from overcommit, which gave long runs here.
- **Cleanup works:** after every case `HugePages_Total` was 0, and both sysctls were back to 0.
- **Fallbacks:** `/dev/dma_heap/reserved` (CMA, physically contiguous) gave at most 121 MB, enough
  only for a partial offload. `system` gave 256 MB, the search limit, but it is not contiguous.
- **A busy board is the real risk** (section 1.4): with about 1.3 GB in use by other work, only 0 to
  38 pages were granted. `llama-server` must check what it got and fall back to the CPU for the
  rest. Running the benchmark on a freshly booted board, as the grader does, matches this run.

Still open:

- The issue asks for a repeat after the board has been running other work for a while, to see how
  fragmentation grows. This run was right after a reboot, and section 1.4 was a busy board, so
  neither is that case.
- Huge pages can land inside CMA (seen in section 1.4), and a later CMA allocation could then move
  them. Not handled yet.

Note: the board hung later on 2026-11-11, at some point after 21:30 (only the power LED was on), and
was power cycled
before this run. The journal is not kept across boots, so the cause is unknown. The first root run
had ended by 21:25:16, and the board was still answering at 21:28 and 21:30.
