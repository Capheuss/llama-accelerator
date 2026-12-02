#!/bin/bash
# The ASIC estimate of one design (#27): area, timing and power at 45 nm, and 28 nm by scaling.
#
#   soc/asic/run_asic.sh A16Q4|A16Q8|v4_A16Q4_kv8|v4_A16Q4_kv8_wq<N> [--fg]
#
# A16Q4 and A16Q8 are v3's (soc/hls/gemv_v3/<design>/); v4_A16Q4_kv8 is #125's v4 A16Q4 with the A8 KV cache
# (soc/hls/gemv_v4/A16Q4/ built with HLS_CFLAGS=-DSOC_GEMV_KV8=1; #128), its weight FIFO at the default depth
# (SOC_GEMV_WQ_DEPTH, 1,024 beats); v4_A16Q4_kv8_wq<N> sets the depth. Iteration 9's submitted design is
# v4_A16Q4_kv8_wq1024 (the default depth, named for it; soc/asic/summary_v4_A16Q4_kv8_wq1024.md).
#
# Runs in the background with a log (logs/asic-<design>-<time>.log; follow it with tail -f), or in the
# foreground with --fg. Steps, all output under ASIC_OUT (default soc/work/asic-<design>):
#   1. the design's HLS project (HLS_PROJ, default soc/work/hls-gemv-v3-<design>, or hls-gemv-v4-<design>): its
#      exported Verilog and synthesis reports; built with soc/hls/<version>/<core>/run_hls.tcl (csynth, export)
#      if it is not there
#   2. NanGate45 (the NanGate Open Cell Library on FreePDK45, typical corner), fetched from OpenROAD-flow-scripts
#      at a pinned commit and checked by SHA-256 (its license does not let us commit it)
#   3. CACTI, built from the soc/asic/cacti submodule in a scratch copy (it builds inside its source tree)
#   4. activity (#33, in the background, ASIC_POWER=1): ASIC_TOKENS (2) whole tokens of ASIC_RUN through the RTL
#      with ASIC_MODEL (soc/hls/<version>/engine/run_cosim.tcl, from this tree's source: keep it the HLS project's),
#      then every signal's switching activity as a SAIF (saif.tcl, on a snapshot elaborated with -debug typical)
#   5. Genus: each ROM synthesized as logic (rom2case.py, rom.tcl), in the background
#   6. CACTI on every memory (mem_cacti.py), at 45 and 32 nm, the RAM-based stream FIFOs and every AXI master's
#      burst buffers included (axi_mem.py)
#   7. Genus: the logic (syn.tcl), memories as black boxes, with clock gating; with the SAIF read onto the
#      elaborated design, its power over the tokens; then the memories' power (mem_power.py: CACTI's energies x the
#      SAIF's access counts, and leakage)
#   8. summarize.py: the table (summary.md) and summary.json; area_breakdown.py: the area-by-block diagrams at
#      45 nm and 28 nm (scaled), area_breakdown_<design>_45nm.png and _28nm.png here, if matplotlib is there
#      (ASIC_PYTHON, default the venv in soc/work/venv-asic)
# Environment: GENUS, VITIS_HLS, XSIM, ASIC_CLOCK_NS (4), ASIC_OUT, HLS_PROJ, ASIC_PYTHON, ASIC_PNG (the PNGs'
# prefix), ASIC_POWER (1; 0 skips the activity and the power), ASIC_MODEL, ASIC_RUN (one of #104's <model>/<prompt> directories),
# ASIC_TOKENS. The model and run default to accel-lm-5M (QAT Q4_0 for A16Q4, Q8_0 for A16Q8) and HellaSwag; for
# v4_A16Q4_kv8 to gen-L2nm-ow8 (the model it is submitted with) and soc/work/runs-long/long (#104's three prompts'
# tokens back to back, as #125's board runs; a run.txt of tokens).
set -euo pipefail
design=${1:-}
case "$design" in
    A16Q4|A16Q8)  ver=gemv_v3; core=$design; cflags= ;;
    v4_A16Q4_kv8) ver=gemv_v4; core=A16Q4; cflags=-DSOC_GEMV_KV8=1 ;;
    v4_A16Q4_kv8_wq[0-9]*)  # the same with a weight FIFO of N beats (SOC_GEMV_WQ_DEPTH; #128's area sweep)
        ver=gemv_v4; core=A16Q4; cflags="-DSOC_GEMV_KV8=1 -DSOC_GEMV_WQ_DEPTH=${design##*_wq}" ;;
    *) echo "usage: $0 A16Q4|A16Q8|v4_A16Q4_kv8|v4_A16Q4_kv8_wq<N> [--fg]" >&2; exit 2 ;;
esac
here=${ASIC_HERE:-$(cd "$(dirname "$0")" && pwd)}  # soc/asic (set when running from the snapshot below)
repo=$(cd "$here/../.." && pwd)
scratch=$repo/soc/work  # every build tree, git-ignored
GENUS=${GENUS:-/usr/local/packages/cadence_2022/GENUS211/bin/genus}
VITIS_HLS=${VITIS_HLS:-/usr/local/packages/Xilinx_2022.2/Vitis_HLS/2022.2/bin/vitis_hls}
CLOCK=${ASIC_CLOCK_NS:-4}
OUT=${ASIC_OUT:-$scratch/asic-$design}
HLS_PROJ=${HLS_PROJ:-$scratch/hls-${ver//_/-}-$design}
PY=${ASIC_PYTHON:-$scratch/venv-asic/bin/python}
PNG=${ASIC_PNG:-$here/area_breakdown_$design}
NG_COMMIT=6c6fc7e21b2d0b5b88b1a52d0a5860ea4d88e9e5
NG_SHA=8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1
NG_DIR=$scratch/tools/nangate45
NG_LIB=NangateOpenCellLibrary_typical.lib
XSIM=${XSIM:-/usr/local/packages/Xilinx_2022.2/Vivado/2022.2/bin/xsim}
POWER=${ASIC_POWER:-1}
case "$design" in A16Q4) m=accel-lm-5M-QAT-Q4_0 ;; A16Q8) m=accel-lm-5M-Q8_0 ;; v4_A16Q4_kv8*) m=gen-L2nm-ow8-QAT-Q4_0 ;; esac
MODEL=${ASIC_MODEL:-$scratch/models/$m.gguf}
if [ "$ver" = gemv_v4 ]; then
    RUNDIR=${ASIC_RUN:-$scratch/runs-long/long}  # #125's 512-token run (git-ignored)
else
    RUNDIR=${ASIC_RUN:-$repo/soc/golden/vectors/$m/hellaswag}  # #104's vectors (git-ignored)
fi
TOKENS=${ASIC_TOKENS:-2}

if [ "${2:-}" != --fg ]; then
    mkdir -p "$repo/logs"
    log=$repo/logs/$(basename "$OUT")-$(date +%Y%m%d-%H%M%S).log  # named by its run directory: runs never share a log
    # bash reads a script as it runs it, so an edit to this file during a run would change the run: run a copy
    mkdir -p "$OUT"
    cp "$0" "$OUT/run_asic.sh"
    ASIC_HERE=$here nohup bash "$OUT/run_asic.sh" "$design" --fg > "$log" 2>&1 &
    echo "run_asic: $design in the background; follow with:  tail -f $log"
    exit 0
fi

step() { echo; echo "== $(date -u +%FT%TZ) $*"; }
mkdir -p "$OUT"
step "design $design ($ver/$core${cflags:+ $cflags}), clock $CLOCK ns, repo $(git -C "$repo" rev-parse --short HEAD)$(git -C "$repo" diff --quiet || echo ' (dirty)'), out $OUT"

step "1. HLS project $HLS_PROJ"
V=$HLS_PROJ/soc_gemv/solution1/impl/verilog
if [ ! -f "$V/soc_gemv.v" ]; then
    HLS_STEPS="csynth export" HLS_OUT=$HLS_PROJ HLS_CFLAGS="$cflags" "$VITIS_HLS" -f "$repo/soc/hls/$ver/$core/run_hls.tcl"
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

# 4. activity (#33), first: logic synthesis reads its SAIF onto the elaborated design
activity() {
    local C=$OUT/cosim S x
    # forwarded to this log too, each line marked with its step (also in its own file)
    echo "Starting co-simulation: $TOKENS tokens through the RTL ($OUT/cosim.log)..."
    ENG_DESIGN=$core ENG_MODEL=$MODEL ENG_RUN=$RUNDIR ENG_N=$TOKENS HLS_OUT=$C HLS_CFLAGS="$cflags" \
        "$VITIS_HLS" -f "$repo/soc/hls/$ver/engine/run_cosim.tcl" 2>&1 | tee "$OUT/cosim.log" | sed -u 's/^/[cosim] /' || return 1
    grep -q 'co-simulation finished: PASS' "$OUT/cosim.log" || { echo "run_asic: the co-simulation did not pass"; return 1; }
    S=$C/engine_cosim/solution1/sim/verilog
    # the co-simulation's own snapshot has no trace information, which a SAIF needs: elaborate another one
    x=$(grep -E 'bin/xelab ' "$S/run_xsim.sh" | head -1 | sed 's/ -s soc_gemv\s*$/ -s soc_gemv_dbg -debug typical/')
    case "$x" in *"-s soc_gemv_dbg -debug typical") ;; *) echo "run_asic: cannot rewrite $S/run_xsim.sh's xelab line"; return 1 ;; esac
    echo "Starting SAIF capture in the co-simulation: a traced snapshot, then the same tokens ($OUT/saif.log)..."
    (cd "$S" && eval "$x" && "$XSIM" --noieeewarnings soc_gemv_dbg -tclbatch "$here/saif.tcl") 2>&1 | tee "$OUT/saif.log" | sed -u 's/^/[saif] /' || return 1
    [ -s "$S/power.saif" ] && ln -sf "$S/power.saif" "$OUT/power.saif"
}
apid=
SAIF=
if [ "$POWER" = 1 ]; then
    if [ -f "$MODEL" ] && [ -f "$RUNDIR/run.txt" ]; then
        step "4. activity: $TOKENS tokens of $RUNDIR through the RTL with $(basename "$MODEL"), then a SAIF (in the background)"
        activity &
        apid=$!
        SAIF=$OUT/power.saif
    else
        step "4. activity: skipped, no $MODEL or $RUNDIR/run.txt (ASIC_MODEL, ASIC_RUN): no power"
    fi
fi

step "5. Genus: each ROM as logic (in the background)"
mkdir -p "$OUT/logic" "$OUT/roms"
pids=
for rom in "$V"/*_ROM_*.v; do
    m=$(basename "$rom" .v)
    [ "$(grep -c . "${rom%.v}.dat" 2>/dev/null || echo 0)" -ge 1024 ] || continue  # small ROMs stay in the memory model
    mkdir -p "$OUT/roms/$m"
    python3 "$here/rom2case.py" "$rom" "$OUT/roms/$m/$m.v"
    echo "Starting Genus on $m as logic ($OUT/roms/$m/run.log)..."
    (cd "$OUT/roms/$m" && G_ROM=$OUT/roms/$m/$m.v G_TOP=$m G_OUT=$OUT/roms/$m G_LIBDIR=$NG_DIR G_LIB=$NG_LIB \
        G_CLOCK_NS=$CLOCK "$GENUS" -no_gui -batch -files "$here/rom.tcl" > "$OUT/roms/$m/run.log" 2>&1) &
    pids="$pids $!"
done

step "6. CACTI on every memory"
python3 "$here/mem_cacti.py" --modules "$HLS_PROJ" > "$OUT/logic/memory_modules.txt"
echo "$(wc -l < "$OUT/logic/memory_modules.txt") memory modules left as black boxes (the HLS memory tables')"
python3 "$here/axi_mem.py" "$V" "$OUT/logic"   # the AXI burst buffers as black boxes too: $OUT/logic/verilog
AXI_MEMS=$OUT/logic/axi_memories.json python3 "$here/mem_cacti.py" "$HLS_PROJ" "$CB" "$OUT/memories" 0.045 0.032

if [ -n "$apid" ]; then
    wait "$apid" || { echo "run_asic: the activity step failed (see $OUT/cosim.log, $OUT/saif.log)"; exit 1; }
    echo "SAIF: $(readlink "$SAIF"), $(du -h "$SAIF" | cut -f1)"
fi

step "7. Genus: logic, with clock gating$( [ -n "$SAIF" ] && echo ' and the SAIF (power)')"
echo "Starting Genus logic synthesis ($OUT/logic/run.log)..."
(cd "$OUT/logic" && G_VERILOG=$OUT/logic/verilog G_MEMS=$OUT/logic/memory_modules.txt G_OUT=$OUT/logic G_LIBDIR=$NG_DIR G_LIB=$NG_LIB \
    G_CLOCK_NS=$CLOCK G_SAIF=$SAIF "$GENUS" -no_gui -batch -files "$here/syn.tcl" 2>&1) | tee "$OUT/logic/run.log" | sed -u 's/^/[genus] /' || true
grep -q 'asic: done' "$OUT/logic/run.log" || { echo "run_asic: logic synthesis did not finish (see $OUT/logic/run.log)"; exit 1; }
rc=0
for p in $pids; do wait "$p" || rc=1; done
[ $rc -eq 0 ] || { echo "run_asic: a ROM's Genus run failed (see $OUT/roms/*/run.log)"; exit 1; }
if [ -n "$SAIF" ]; then
    echo "flip-flops annotated by the SAIF: $(awk '/^ *Flop/ {print $NF; exit}' "$OUT/logic/annotation.rpt")"
    python3 "$here/mem_power.py" "$OUT/memories" "$SAIF" "$OUT/memories/power.json" "$CLOCK"
fi

step "8. summary and area-by-block diagrams (45 nm, 28 nm scaled)"
ASIC_TOKENS=$TOKENS python3 "$here/summarize.py" "$design" "$OUT" "$HLS_PROJ" "$CLOCK"
if "$PY" -c 'import matplotlib' 2> /dev/null; then
    "$PY" "$here/area_breakdown.py" "$OUT/summary.json" "$PNG"
else
    echo "run_asic: no matplotlib at $PY; make the venv (soc/asic/README.md), then: $PY $here/area_breakdown.py $OUT/summary.json $PNG"
    echo "          (writes ${PNG}_45nm.png and ${PNG}_28nm.png)"
fi
step "done: $OUT/summary.md"
cat "$OUT/summary.md"
