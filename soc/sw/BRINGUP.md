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
  `nr_hugepages` instead. `soc_pm_free` unmaps the region and puts both sysctls back.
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

Build: `make check` (host, fallback, no root) or `make ARM=1` (Xilinx 2022.2 cross-compiler).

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

### 1.4 Root run

Pending: it needs `sudo` on the board and an announcement in the team channel. The script runs
these cases:

```sh
sudo ~/akm4397-pinned/run_pinned_mem_board.sh        # 800 MB; log in ~/akm4397-pinned/logs/
```

1. 800 MB, overcommit pages, memory left as it is, held 60 s with re-checks every 10 s
2. the same after compaction
3. the same after dropping the page cache and compacting
4. case 3 through the `nr_hugepages` pool
5. the largest buffers from the `reserved` (CMA) and `system` dma-heaps

Results (success rate, time, failure modes) go here. The issue asks for a repeat after the board
has been running other work, so run the script again later and compare.
