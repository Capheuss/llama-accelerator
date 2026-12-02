# soc/asic/

The ASIC estimate of a v3 or v4 design (#27, #128): area, timing and power at 45 nm, and at 28 nm by scaling, for the
MRD's limits (accelerator area at most 0.5 mm², added power under 100 mW). One command per design:

```sh
git submodule update --init soc/asic/cacti         # once
soc/asic/run_asic.sh A16Q4                         # or A16Q8; prints the tail -f line for its log
soc/asic/run_asic.sh v4_A16Q4_kv8_wq1024           # the submitted v4 design (#128); v4_A16Q4_kv8_wq<N>: an N-beat weight FIFO
```

A v4 design reads `soc/work/hls-gemv-v4-<design>`, builds `soc/hls/gemv_v4/A16Q4` with `-DSOC_GEMV_KV8=1` (and
`-DSOC_GEMV_WQ_DEPTH=N`), and runs 2 tokens of gen-L2nm-ow8 from `soc/work/runs-long/long` for the power.

It reads the design's exported HLS project (`soc/work/hls-gemv-v3-<design>`, or
`HLS_PROJ`; it runs `soc/hls/gemv_v3/<design>/run_hls.tcl` if there is none), writes everything under
`soc/work/asic-<design>` (`ASIC_OUT`), and ends with `summary.md`, `summary.json` and
the area-by-block diagrams `area_breakdown_<design>_45nm.png` and `_28nm.png` here.

## Method

| Part | Tool | What |
| --- | --- | --- |
| Logic | Cadence Genus 21.18 (`syn.tcl`) | the HLS Verilog with every `*_RAM_*` / `*_ROM_*` module left out (black boxes), mapped to **NanGate45** at 4 ns (250 MHz): cell area, the worst path, and power at Genus's default switching activity |
| RAMs | CACTI (`mem_cacti.py`, the `cacti` submodule) | every memory instance from the HLS reports as a scratchpad SRAM at 45 and 32 nm, ITRS low-power cells and periphery, area-optimized; under 1 Kbit as flip-flops |
| AXI burst buffers | `axi_mem.py`, then CACTI | the AXI master's read-data, write-data and write-request FIFOs (block RAM and LUT RAM on the FPGA; 2.4 mm² of flip-flops if synthesized) as two-port SRAMs, sized from the adapter's parameters in `soc_gemv.v`; their RAM array is a black box in a copy of `soc_gemv_gmem_m_axi.v`, so every FIFO's pointers and flags stay logic |
| ROMs | Genus (`rom2case.py`, `rom.tcl`) | **synthesized as logic** in NanGate45 (each table a case statement), the figure every total and diagram uses, scaled to 28 nm like the rest of the logic. For reference only, `mem_cacti.py` also gives each ROM as SRAM (an upper bound) and as a mask ROM (the SRAM's periphery kept, cells at 0.20 to 0.35 of an SRAM cell); neither is in a total |
| Power (#33) | Vivado's simulator, Genus, CACTI (`saif.tcl`, `syn.tcl`, `mem_power.py`) | whole tokens through the RTL (the engine's co-simulation, `ASIC_TOKENS` of `ASIC_RUN` with `ASIC_MODEL`), every signal's switching activity as a SAIF; Genus reads it onto the elaborated design (99.98% of A16Q4's flip-flops annotated; 44% when read onto the synthesized netlist instead) and reports the logic's power over the tokens, with clock gating (NanGate45's `CLKGATE` cells); the memories' power is CACTI's read and write energies x the SAIF's access counts, plus leakage (a ROM built as logic: Genus's leakage) |
| 28 nm | scaling | logic: 45 nm x 0.39 (ideal, (28/45)²) to 0.50 (a real node's density gain); memories: CACTI's 32 nm x 0.77 (ideal, (28/32)²) to 0.85; power: dynamic x 0.41 (capacitance 28/45 x (0.9 V / 1.1 V)²), leakage as 45 nm's [E] |

**Libraries.** NanGate45 is the NanGate Open Cell Library on FreePDK45 (typical corner, 1.1 V, 25 °C), as
the OpenROAD project distributes it (OpenROAD-flow-scripts `6c6fc7e`, `flow/platforms/nangate45/lib/`,
SHA-256 `8d540a4d…`). Its license does not let us commit it, so `run_asic.sh` fetches it and checks the hash.
Not used, and why:
- **OSU `gscl45nm`** (FreePDK45's own): cells about twice NanGate's area (NAND2 1.88 against 0.80 µm², a
  flip-flop 7.98 against 4.52). Its one result kept: the exp2 ROM as logic, 0.039 mm².
- **SAED32 ("32/28 nm")**: Synopsys' educational cells are as large as 45 nm ones (NAND2 2.54 µm²), and its
  SRAM macros are about 3.3 µm² a bit (ten times a real 32 nm SRAM); the low-power set lists one area for every
  size.
- **No 28 nm library is installed**, so 28 nm is scaled.

**CACTI** (HP Labs, `github.com/HewlettPackard/cacti` at `1ffd8df`) is a submodule. It builds inside its source
tree, so `run_asic.sh` builds a copy in scratch. `mem_cacti.py` starts from CACTI's own `cache.cfg`: CACTI
reads its DRAM keys even for an SRAM, and crashes with a floating-point exception when they are missing.

`run_asic.sh` runs a copy of itself from the run directory (bash reads a script as it runs it), so editing it during a
run is safe.

## v4 results (#128, 2026-12-01, `summary_v4_A16Q4_kv8_wq1024.md`)

The submitted design (iteration 9): v4 A16Q4, A8 KV cache, a 1,024-beat weight FIFO, 2 AXI reads in flight on each
master, clock gating (78% of flip-flops), power over 2 tokens of gen-L2nm-ow8 (positions 0 and 1 of the 512-token run).

| Weight FIFO | Area, 45 nm | **Area, 28 nm (ideal)** | 28 nm, a real node's gain | Power, 45 nm | **Power, 28 nm** | Energy per token, 45 / 28 nm | Timing, 4 ns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1,024 beats (submitted)** | 1.230 mm² | **0.480 mm²** | 0.578 mm² | 88.5 mW | **50.9 mW** | 48.7 / 28.0 uJ | +519 ps |
| 2,048 beats | 1.322 mm² | 0.516 mm² | 0.618 mm² | 91.3 mW | 53.0 mW | | +519 ps |
| 4,096 beats (#125's first build) | 1.501 mm² | 0.589 mm² | 0.698 mm² | 97.3 mW | 57.0 mW | | +519 ps |

Only 1,024 beats fits the MRD's 0.5 mm² (ideal scaling, as for v3). Energy per token at the board's time at the
benchmark's mean position (603.8 us at position 82): about 30.7 uJ at 28 nm [E] (the table's is the co-simulation's 2 tokens). By IP block at 28 nm: the engine 52%, the AXI
interface 19% (both masters' burst buffers), the GEMV core 17% (the weight FIFO 8%), the ROM tables 12%. On the board
1,024 beats costs 8.5 us a token, about 1% of `benchmark.py` (`soc/hls/gemv_v4/engine/README.md`). The power's
attention activity is that of positions 0 and 1, so later positions draw somewhat more; it stays far under 100 mW.

What #128 added to the flow for v4: RAM-based stream FIFOs (the weight FIFO, `value_s`, `res_s`) as two-port SRAMs in
CACTI, their arrays black boxes in Genus (`axi_mem.py`), their power from the SAIF's read and write enables; every AXI
master's burst buffers (a read-only master, `gmemw`, only its read-data buffer). v3's numbers below are from the
earlier flow, which built those FIFOs as flip-flops; comparisons between the two are high level only (#128).

Run times on LRC (koopa, 2026-12-01): HLS 4 min; activity 51 min (co-simulation 8, the SAIF 43); CACTI and the ROMs
alongside; Genus 51 to 58 min; about 1 h 45 min a design (v3 A16Q4: 1 h 16 min).

## v3 results (2026-11-20, `summary_A16Q4.md`, `summary_A16Q8.md`)

2 AXI reads in flight, clock gating, power over 2 real tokens of accel-lm-5M (SAIF: 99.99% of flip-flops annotated):

| Design | Area, 45 nm | **Area, 28 nm (ideal)** | Power, 45 nm | Power, 28 nm (scaled) | Energy per token, 45 / 28 nm | Timing, 4 ns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A16Q4 (`fcbb82f52`'s HLS project, the committed bitstream's) | 0.943 mm² | **0.368 mm²** | **72.6 mW** | 42.2 mW | 58.1 / 33.8 uJ | +270 ps |
| A16Q8 (this tree's HLS, 2 reads in flight; its committed bitstream has 8) | 0.946 mm² | **0.369 mm²** | **75.7 mW** | 43.5 mW | 100.1 / 57.6 uJ | +270 ps |

Both fit the MRD's 0.5 mm² (at 28 nm) and 100 mW (at 45 nm already). Clock gating gates 76% of the flip-flops (594
gates in A16Q4) and took its logic power from 123 to 52.5 mW and its area at 45 nm from 0.996 to 0.943 mm². By IP block (A16Q4, 28 nm): the engine 51%, the AXI interface 18% (its burst buffers, 66 Kbit of read buffer at 2 reads
in flight), the GEMV core 16%, the ROM tables 16%.

**What the area and power cover.** The accelerator only: its logic (Genus) and its on-chip memories (CACTI and the ROMs as logic). Not DDR: the model's weights, the KV cache and the logits live in the board's external LPDDR4, which the A53 shares; the driver's CMA buffers are an allocation of that memory, not hardware. So the area holds no DDR, and the power holds no DDR traffic (the weight stream's and the KV cache's reads and writes are DDR and bus energy, outside the accelerator's).

**What the numbers are.** Logic area is Genus's cell area (no placement; add a utilization factor for a placed
area). Power is a rough number: Genus's default toggle rates for the logic, CACTI's leakage, and an upper
bound on memory read power (every memory read every cycle). #33 replaces it with switching activity from a
real job's simulation. HLS's FIFOs and register-partitioned arrays are logic (flip-flops), not memories.

## Files

| File | |
| --- | --- |
| `run_asic.sh` | the whole flow, one design |
| `axi_mem.py` | the AXI master's burst buffers as memories: the patched Verilog, `axi_memories.json` |
| `syn.tcl` | Genus, logic: clock gating, area (flat and per block), timing, and with a SAIF the power over real tokens (by category and per block), netlist |
| `saif.tcl` | the simulator script that records the SAIF over the co-simulation's tokens |
| `mem_power.py` | the memories' power: the SAIF's access counts x CACTI's energies, and leakage; `memories/power.json` |
| `rom2case.py`, `rom.tcl` | one HLS ROM as a case table, and its Genus run |
| `mem_cacti.py` | every memory through CACTI; `memories.json` |
| `summarize.py` | the totals, per node, against the MRD; `summary.md`, `summary.json` |
| `area_breakdown.py` | `summary.json` to the area-by-block diagrams at 45 and 28 nm: the design as a square to scale, every block a rectangle of its area inside it, the MRD limit as a bar and as a dashed square (matplotlib: `requirements.txt`) |
| `cacti/` | CACTI, a submodule |
| `summary_<design>.md` | each design's results, copied from its run (v4: the submitted design's only) |
| `area_breakdown_<design>_45nm.png`, `_28nm.png` | each design's area-by-block diagrams |

The PNG needs matplotlib. LRC's Pythons have none, so make a venv once:

```sh
python3.11 -m venv soc/work/venv-asic
soc/work/venv-asic/bin/pip install -r soc/asic/requirements.txt
```
