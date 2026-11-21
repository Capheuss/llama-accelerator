#!/bin/bash
# The ASIC estimate of one v3 design (#27): area, timing and power at 45 nm, and 28 nm by scaling.
#
#   soc/asic/run_asic.sh A16Q4|A16Q8 [--fg]
#
# Runs in the background with a log (logs/asic-<design>-<time>.log; follow it with tail -f), or in the
# foreground with --fg. Steps, all output under ASIC_OUT (default /misc/scratch/$USER/soc-design/asic-<design>):
#   1. the design's HLS project (HLS_PROJ, default /misc/scratch/$USER/soc-design/hls-gemv-v3-<design>): its
#      exported Verilog and synthesis reports; built with soc/hls/gemv_v3/<design>/run_hls.tcl (csynth, export)
#      if it is not there
#   2. NanGate45 (the NanGate Open Cell Library on FreePDK45, typical corner), fetched from OpenROAD-flow-scripts
#      at a pinned commit and checked by SHA-256 (its license does not let us commit it)
#   3. CACTI, built from the soc/asic/cacti submodule in a scratch copy (it builds inside its source tree)
#   4. Genus, logic only (syn.tcl), memories as black boxes (the HLS memory tables', and the AXI master's burst
#      buffers: axi_mem.py); and each ROM synthesized as logic (rom2case.py, rom.tcl), in parallel
#   5. CACTI on every memory (mem_cacti.py), at 45 and 32 nm
#   6. summarize.py: the table (summary.md) and summary.json; area_breakdown.py: the block breakdown PNGs at
#      45 nm and 28 nm (scaled), area_breakdown_<design>_45nm.png and _28nm.png here, if matplotlib is there
#      (ASIC_PYTHON, default the venv in /misc/scratch/$USER/soc-design/venv-asic)
# Environment: GENUS, VITIS_HLS, ASIC_CLOCK_NS (4), ASIC_OUT, HLS_PROJ, ASIC_PYTHON, ASIC_PNG (the PNGs' prefix).
set -euo pipefail
design=${1:-}
case "$design" in A16Q4|A16Q8) ;; *) echo "usage: $0 A16Q4|A16Q8 [--fg]" >&2; exit 2 ;; esac
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
scratch=/misc/scratch/${USER:-$(id -un)}/soc-design
GENUS=${GENUS:-/usr/local/packages/cadence_2022/GENUS211/bin/genus}
VITIS_HLS=${VITIS_HLS:-/usr/local/packages/Xilinx_2022.2/Vitis_HLS/2022.2/bin/vitis_hls}
CLOCK=${ASIC_CLOCK_NS:-4}
OUT=${ASIC_OUT:-$scratch/asic-$design}
HLS_PROJ=${HLS_PROJ:-$scratch/hls-gemv-v3-$design}
PY=${ASIC_PYTHON:-$scratch/venv-asic/bin/python}
PNG=${ASIC_PNG:-$here/area_breakdown_$design}
NG_COMMIT=6c6fc7e21b2d0b5b88b1a52d0a5860ea4d88e9e5
NG_SHA=8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1
NG_DIR=$scratch/tools/nangate45
NG_LIB=NangateOpenCellLibrary_typical.lib

if [ "${2:-}" != --fg ]; then
    mkdir -p "$repo/logs"
    log=$repo/logs/$(basename "$OUT")-$(date +%Y%m%d-%H%M%S).log  # named by its run directory: runs never share a log
    nohup "$0" "$design" --fg > "$log" 2>&1 &
    echo "run_asic: $design in the background; follow with:  tail -f $log"
    exit 0
fi

step() { echo; echo "== $(date -u +%FT%TZ) $*"; }
mkdir -p "$OUT"
step "design $design, clock $CLOCK ns, repo $(git -C "$repo" rev-parse --short HEAD)$(git -C "$repo" diff --quiet || echo ' (dirty)'), out $OUT"

step "1. HLS project $HLS_PROJ"
V=$HLS_PROJ/soc_gemv/solution1/impl/verilog
if [ ! -f "$V/soc_gemv.v" ]; then
    HLS_STEPS="csynth export" HLS_OUT=$HLS_PROJ "$VITIS_HLS" -f "$repo/soc/hls/gemv_v3/$design/run_hls.tcl"
fi
[ -f "$V/soc_gemv.v" ] || { echo "run_asic: no exported Verilog in $V"; exit 1; }
echo "$(ls "$V"/*.v | wc -l) Verilog files"

step "2. NanGate45 $NG_DIR/$NG_LIB"
mkdir -p "$NG_DIR"
if ! echo "$NG_SHA  $NG_DIR/$NG_LIB" | sha256sum -c --quiet 2>/dev/null; then
    curl -sfL -o "$NG_DIR/$NG_LIB" \
        "https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/$NG_COMMIT/flow/platforms/nangate45/lib/$NG_LIB"
    echo "$NG_SHA  $NG_DIR/$NG_LIB" | sha256sum -c --quiet || { echo "run_asic: NanGate45 hash differs"; exit 1; }
fi
echo "OpenROAD-flow-scripts $NG_COMMIT, sha256 $NG_SHA"

step "3. CACTI from soc/asic/cacti ($(git -C "$here/cacti" rev-parse --short HEAD 2>/dev/null || echo 'not checked out: git submodule update --init soc/asic/cacti'))"
CB=$scratch/asic-build/cacti
if [ ! -x "$CB/cacti" ]; then
    [ -f "$here/cacti/cache.cfg" ] || { echo "run_asic: run git submodule update --init soc/asic/cacti"; exit 1; }
    rm -rf "$CB"; mkdir -p "$(dirname "$CB")"; cp -r "$here/cacti" "$CB"; rm -rf "$CB/.git"
    (cd "$CB" && if command -v scl > /dev/null; then scl enable gcc-toolset-13 -- make -s -j8; else make -s -j8; fi)
fi

step "4. Genus: logic, and each ROM as logic"
mkdir -p "$OUT/logic" "$OUT/roms"
python3 "$here/mem_cacti.py" --modules "$HLS_PROJ" > "$OUT/logic/memory_modules.txt"
echo "$(wc -l < "$OUT/logic/memory_modules.txt") memory modules left as black boxes (the HLS memory tables')"
python3 "$here/axi_mem.py" "$V" "$OUT/logic"   # the AXI burst buffers as black boxes too: $OUT/logic/verilog
(cd "$OUT/logic" && G_VERILOG=$OUT/logic/verilog G_MEMS=$OUT/logic/memory_modules.txt G_OUT=$OUT/logic G_LIBDIR=$NG_DIR G_LIB=$NG_LIB G_CLOCK_NS=$CLOCK \
    "$GENUS" -no_gui -batch -files "$here/syn.tcl" > "$OUT/logic/run.log" 2>&1) &
pids=$!
for rom in "$V"/*_ROM_*.v; do
    m=$(basename "$rom" .v)
    [ "$(grep -c . "${rom%.v}.dat" 2>/dev/null || echo 0)" -ge 1024 ] || continue  # small ROMs stay in the memory model
    mkdir -p "$OUT/roms/$m"
    python3 "$here/rom2case.py" "$rom" "$OUT/roms/$m/$m.v"
    (cd "$OUT/roms/$m" && G_ROM=$OUT/roms/$m/$m.v G_TOP=$m G_OUT=$OUT/roms/$m G_LIBDIR=$NG_DIR G_LIB=$NG_LIB \
        G_CLOCK_NS=$CLOCK "$GENUS" -no_gui -batch -files "$here/rom.tcl" > "$OUT/roms/$m/run.log" 2>&1) &
    pids="$pids $!"
done

step "5. CACTI on every memory"
AXI_MEMS=$OUT/logic/axi_memories.json python3 "$here/mem_cacti.py" "$HLS_PROJ" "$CB" "$OUT/memories" 0.045 0.032

rc=0
for p in $pids; do wait "$p" || rc=1; done
[ $rc -eq 0 ] || { echo "run_asic: a Genus run failed (see $OUT/*/run.log)"; exit 1; }
grep -q 'asic: done' "$OUT/logic/run.log" || { echo "run_asic: logic synthesis did not finish"; exit 1; }

step "6. summary and block breakdowns (45 nm, 28 nm scaled)"
python3 "$here/summarize.py" "$design" "$OUT" "$HLS_PROJ" "$CLOCK"
if "$PY" -c 'import matplotlib' 2> /dev/null; then
    "$PY" "$here/area_breakdown.py" "$OUT/summary.json" "$PNG"
else
    echo "run_asic: no matplotlib at $PY; make the venv (soc/asic/README.md), then: $PY $here/area_breakdown.py $OUT/summary.json $PNG"
    echo "          (writes ${PNG}_45nm.png and ${PNG}_28nm.png)"
fi
step "done: $OUT/summary.md"
cat "$OUT/summary.md"
