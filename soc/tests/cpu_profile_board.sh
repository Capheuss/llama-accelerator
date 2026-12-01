#!/bin/bash
# #119: the per-token CPU cost around the engine, on the final design (A16Q4, 2 reads in flight, bb17ce77) with a
# given model (default: the 2-layer accel-gen gen-L2nm-QAT-Q4_0), in MRD mode. One run gives the documented baseline
# and the profile the issue iterates on:
#   1. accel_test --engine (step "engine", not in the default steps): the engine's own time per token, bit exact, on
#      #104's three prompts' tokens. It tests the bitstream, the golden model's image building and accel_test's own
#      device code, not the HAL: run it when one of those or the model changes, not for HAL or server changes.
#   2. the HAL in grader order (bitstream, insmod, overlay); one llama-cli generation in validate and on mode
#      (validate: 0 bad tokens; the two replies must match)
#   3. baseline: benchmark.py (Lab 1 harness, llama-server -t 1, harness defaults) with the default build
#      (llama/llama-server, what the grader builds)
#   4. profile: the same benchmark with the -DLLAMA_PROF=ON build (llama-prof/llama-server), SOC_ACCEL_TIMERS=1 and
#      --verbose; the server prints the sprof: tables at exit. The client's own CPU time (getrusage) and the CPU's
#      idle time over the benchmark (/proc/stat) are recorded for both 3 and 4.
#   5. sweep (step "sweep", not in the default steps): the default build's benchmark for every streamed-chunk group
#      size in SWEEP_GROUPS (default "1 2 4 8 16", LLAMA_ARG_STREAM_GROUP) and token-job poll mode in SWEEP_POLLS (default
#      "spin yield"; spin, yield, irq or pace@NS, SOC_ACCEL_POLL and SOC_ACCEL_POLL_NS), #119's A and B; each group's timer in SWEEP_GROUP_MS (default "500",
#      LLAMA_ARG_STREAM_GROUP_MS, 0 = no timer); SWEEP_REPEAT passes (default 1).
#  11. ddrtraffic (step "ddrtraffic"): DDR port traffic (ddr_traffic) idle, around accel_test, and around later benchmarks.
#  10. qosload (step "qosload"): accel_test --engine for each HP1 read QoS in QOS_VALUES and CPU load in QOS_LOADS.
#   9. ddrload (step "ddrload"): accel_test --engine under each CPU load in LOAD_MODES (accel_test --cpu-load).
#   8. ab (step "ab"): AB_N pairs (default 5), this build and AB_SERVER (another staged llama-server), alternating.
#   7. repeat (step "repeat"): the default build REPEAT_N times (default 10) with --verbose, to catch the intermittent
#      slow runs; with SAMPLE_S, proc_sampler.py every SAMPLE_S s (proc-repeat-<i>-<stamp>.csv; costs CPU, see below).
#   6. profsweep (step "profsweep"): the LLAMA_PROF build, SOC_ACCEL_TIMERS=1 and --verbose, for each "group:poll[:ms]"
#      in PROF_CONFIGS (default "8:spin 8:yield 32:spin 32:yield 64:spin"; ms default 500).
# Staged in this script's directory (SHA256SUMS lists them): llama_accel_v3_A16Q4.bit/.hwh/.build.txt, soc_accel.ko,
# soc_accel.dtbo, accel_test, accel_board_test.sh, load_overlay.sh, restore_overlay.sh, ps_check.py,
# hls_macc.bit/.hwh, board_mode.sh, the model, runs/<prompt>/run.txt, llama/{llama-server,llama-cli},
# llama-prof/llama-server, proc_sampler.py, COMMIT.
#   sudo ./cpu_profile_board.sh   (MODEL=<file.gguf>; STEPS="engine hal base prof sweep" picks the steps; default
#   "hal base prof"; BIT=<file.bit> another staged bitstream with its .hwh and .build.txt, #125)
#   then watch:  tail -f <this directory>/cpu_profile-*.log
# Leave the board alone while it runs (#119): an SSH login costs ~1.2 s of the one MRD core (sshd's key exchange and
# the shell), and a live terminal stream ~0.9 s a benchmark in tailscaled; either lands in whatever request is running.
# A watcher that logged in every 15 s made 8 of 20 runs slow (439 to 806 tok/s); left alone, 20 runs gave 802 to 862.
# Refuses if soc_accel or the overlay is in, or a llama/qemu/accel_test process runs; checks every hash; always
# unloads and puts the board back in the mode it was in. Loads a bitstream and a module on the shared board:
# announce it first.
set -u
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 2; }
stamp=$(date +%Y%m%d-%H%M%S)
log=$here/cpu_profile-$stamp.log
exec > >(tee "$log") 2>&1
tee_pid=$!
BENCH=${BENCH:-/home/xilinx/llama-bench}
OV=/sys/kernel/config/device-tree/overlays/soc_accel
bit=$here/${BIT:-llama_accel_v3_A16Q4.bit}  # #125: BIT picks the bitstream
model=$here/${MODEL:-gen-L2nm-QAT-Q4_0.gguf}
mname=$(basename "$model" .gguf)
steps=${STEPS:-"hal base prof"}
has() { case " $steps " in *" $1 "*) return 0 ;; esac; return 1; }
loaded() { lsmod | grep -q '^soc_accel '; }
unload() {
    pkill -f "$here/llama[^/]*/llama-server" 2>/dev/null && echo "stopped a leftover llama-server"
    loaded && { rmmod soc_accel && echo "rmmod soc_accel" || echo "FAIL: rmmod soc_accel"; }
    [ -d "$OV" ] && { rmdir "$OV" && echo "overlay removed" || echo "FAIL: overlay removal"; }
    ./restore_overlay.sh > /dev/null 2>&1 && echo "restored the idle hls_macc design" || echo "FAIL: restore_overlay.sh"
}
finish() {
    echo; echo "== cleanup $(date -u +%FT%TZ)"
    unload
    if [ "${mode0:-}" = full ]; then
        sh ./board_mode.sh full > /dev/null && echo "board back in full mode" || echo "FAIL: board_mode.sh full"
    fi
    [ -n "${SUDO_USER:-}" ] && chown -R "$SUDO_USER": "$here" 2>/dev/null
    exec >&- 2>&-
    wait "$tee_pid"
}
# The AMS temperatures (PS, remote/PL, ...) in degrees C, from (raw + offset) x scale / 1000; and the CPU clock.
temps() {
    local out="" d=/sys/bus/iio/devices/iio:device0 f
    for f in "$d"/in_temp*_raw; do
        [ -e "$f" ] || continue
        local b=${f%_raw} raw off scale label
        raw=$(cat "$f"); off=$(cat "${b}_offset" 2>/dev/null || echo 0); scale=$(cat "${b}_scale" 2>/dev/null || echo 1)
        label=$(cat "${b}_label" 2>/dev/null || basename "$b")
        out="$out $label $(awk -v r="$raw" -v o="$off" -v s="$scale" 'BEGIN { printf "%.1f", (r + o) * s / 1000 }') C,"
    done
    echo "${out# } cpu0 $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq) kHz"
}
idle_jiffies() { awk '$1 == "cpu" { print $5 + $6; t = 0; for (i = 2; i <= NF; i++) t += $i; print t }' /proc/stat | paste -sd' '; }

# benchmark.py under a wrapper that prints the client's own CPU time at exit (getrusage of the Python process; the
# server is its child, reported separately), and the CPU's idle share over the run.
bench() { # bench <server binary> <tag> [extra benchmark.py args]
    local server=$1 tag=$2; shift 2
    local out=$here/bench-$tag-$mname-$stamp.json
    echo; echo "== benchmark $tag: $server, $(basename "$model") (Lab 1 harness, -t 1, MRD) $(date -u +%FT%TZ)"
    sha256sum "$server"
    echo "temperatures before: $(temps)"
    python3 "$here/proc_sampler.py" --snapshot "$here/snap-$tag-$mname-$stamp-before.txt"
    read -r i0 t0 <<< "$(idle_jiffies)"
    local w0; w0=$(date +%s)
    # #119: the benchmark's own output (with --verbose, the server's whole log) goes to a file of its own, not through
    # this script's tee to the terminal: streamed over SSH it costs the one MRD core (tailscaled). Its summary lines
    # (sprof, lprof, soc_accel, client_cpu, errors) are copied below.
    local blog=$here/benchlog-$tag-$mname-$stamp.txt
    # DDR_TRAFFIC=1 (set by the ddrtraffic step): the DDR controller ports' traffic over the benchmark (ddr_traffic)
    local wrap=()
    [ -z "${DDR_TRAFFIC:-}" ] || wrap=("$here/ddr_traffic" -i 200 -o "$here/ddr-$tag-$mname-$stamp.csv" --)
    "${wrap[@]}" python3 - "$BENCH/benchmark.py" --llama-server "$server" --model "$model" --threads 1 \
        --team "group-2-$tag-$mname" --out "$out" --report "$@" > "$blog" 2>&1 <<'EOF'
import atexit, os, resource, runpy, sys
def report():
    s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    print(f"client_cpu: benchmark.py user {s.ru_utime:.2f} s sys {s.ru_stime:.2f} s; its children (llama-server) user "
          f"{c.ru_utime:.2f} s sys {c.ru_stime:.2f} s", file=sys.stderr, flush=True)
atexit.register(report)
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(sys.argv[0]))
runpy.run_path(sys.argv[0], run_name="__main__")
EOF
    local b=$?
    read -r i1 t1 <<< "$(idle_jiffies)"
    grep -aE "^(sprof|lprof|soc_accel|client_cpu|ddr_traffic):|Traceback|Error|error" "$blog" | grep -av "print_timing" | head -200
    python3 "$here/proc_sampler.py" --snapshot "$here/snap-$tag-$mname-$stamp-after.txt"
    echo "temperatures after: $(temps)"
    echo "benchmark exit $b, wall $(( $(date +%s) - w0 )) s; CPU idle $(( i1 - i0 )) of $(( t1 - t0 )) jiffies over the run"
    python3 -c "import json,sys; r=json.load(open(sys.argv[1])); q, p = r['quality'], r['performance']; print('score', q.get('score_100'), 'decode_tok_s', p.get('decode_tok_s'), 'generated_tokens', p.get('generated_tokens'), 'prompt_tokens', p.get('prompt_tokens'), 'prefill_tok_s', p.get('prefill_tok_s'), 'ttft_ms_median', p.get('ttft_ms_median'))" \
        "$out" 2>/dev/null || echo "(could not read the report)"
    [ $b -eq 0 ] || rc=$b
}

echo "== $(date -u +%FT%TZ) on $(hostname), kernel $(uname -r), commit $(cat COMMIT), model $(basename "$model"), steps: $steps"
loaded && { echo "FAIL: soc_accel is already loaded"; exit 2; }
[ -d "$OV" ] && { echo "FAIL: overlay is already applied"; exit 2; }
busy=$(pgrep -l '^(llama-|qemu|accel_test)' || true)
[ -z "$busy" ] || { echo "FAIL: the board is busy:"; echo "$busy"; exit 3; }
sha256sum -c --quiet SHA256SUMS || { echo "FAIL: staged files differ from SHA256SUMS"; exit 2; }
echo "hashes match SHA256SUMS ($(wc -l < SHA256SUMS) files)"
sha256sum "$model" "$bit"
trap finish EXIT
mode0=$(sh ./board_mode.sh show | awk '/^mode:/ { print $2 }')
echo "board found in mode $mode0"
[ "$mode0" = mrd ] || sh ./board_mode.sh mrd > /dev/null || { echo "FAIL: could not enter MRD mode"; exit 1; }
online=$(cat /sys/devices/system/cpu/online); khz=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq)
[ "$online" = 0 ] && [ "$khz" -le 300000 ] || { echo "FAIL: not in MRD mode (CPUs $online, $khz kHz)"; exit 1; }
echo "MRD mode: CPUs online $online, cpu0 at $khz kHz"
grep -E 'commit|timing|bit sha256' "${bit%.bit}.build.txt"

rc=0
if has engine; then
    for p in hellaswag arc_easy ifeval; do
        echo; echo "######## 1. accel_test --engine: $p"
        ./accel_board_test.sh "$bit" --core A16Q4 --cached --settle-us 20000 --repeat-token 3 --engine "$model" "$here/runs/$p" || rc=1
    done
fi

# ddrload (#119): accel_test --engine on 40 tokens of #104's hellaswag prompt once per CPU load in LOAD_MODES (default
# "spin idle alu l1 ddr-rd ddr-rw"): what the CPU does while each job runs (accel_test --cpu-load), to see whether its
# memory traffic slows the engine
if has ddrload; then
    for m in ${LOAD_MODES:-spin idle alu l1 ddr-rd ddr-rw}; do
        echo; echo "######## ddrload: accel_test --engine, CPU load $m during each job"
        ./accel_board_test.sh "$bit" --core A16Q4 --cached --settle-us 2000 --engine "$model" "$here/runs/hellaswag" \
            --tokens 40 --cpu-load "$m" | grep -E "^engine:|RESULT|FAIL" || rc=1
    done
fi

# ddrtraffic (#119): the DDR controller ports' read and write bytes (ddr_traffic, the PS APMDDR monitor) with the board
# idle, around accel_test --engine with the CPU spinning and with 16 MB of CPU DDR read-modify-write load, and (it sets
# DDR_TRAFFIC=1) around every benchmark run after it (base, prof)
if has ddrtraffic; then
    echo; echo "######## ddrtraffic: board idle, 5 s"
    ./ddr_traffic -i 200 -o "$here/ddr-idle-$stamp.csv" -- sleep 5 || rc=1
    for m in spin ddr-rw; do
        echo; echo "######## ddrtraffic: accel_test --engine, CPU load $m (the window includes loading the bitstream and driver)"
        ./ddr_traffic -i 200 -o "$here/ddr-accel-$m-$stamp.csv" -- ./accel_board_test.sh "$bit" --core A16Q4 --cached \
            --settle-us 2000 --engine "$model" "$here/runs/hellaswag" --tokens 40 --cpu-load "$m" | grep -E "^engine: [0-9]|RESULT|FAIL|ddr_traffic" || rc=1
    done
    export DDR_TRAFFIC=1
fi

# qosload (#119): accel_test --engine for each HP1 read QoS in QOS_VALUES (default "3 7 15") and CPU load in
# QOS_LOADS (default "spin ddr-rw"), then a read-only qos_dump of HP1 to show it is back at its boot value
if has qosload; then
    for q in ${QOS_VALUES:-3 7 15}; do
        for m in ${QOS_LOADS:-spin ddr-rw}; do
            echo; echo "######## qosload: accel_test --engine, HP1 RDQOS $q, CPU load $m during each job"
            ./accel_board_test.sh "$bit" --core A16Q4 --cached --settle-us 2000 --engine "$model" "$here/runs/hellaswag" \
                --tokens 40 --hp1-rdqos "$q" --cpu-load "$m" | grep -E "^engine:|^hp1-rdqos|RESULT|FAIL" || rc=1
        done
    done
    echo; echo "== HP1 after qosload (read only):"; ./qos_dump | grep "AFIFM3 HP1"
fi

if has hal || has base || has prof || has profsweep || has sweep || has repeat || has ab; then
    echo; echo "######## 2. the HAL: load $(basename "$bit"), insmod, overlay (grader order)"
    ./load_overlay.sh "$bit" | grep -E 'PL clocks|load_overlay:|FAIL' || true
    grep -q 'load_overlay: PASS' load_overlay.log || { echo "FAIL: bitstream load (load_overlay.log)"; exit 1; }
    insmod ./soc_accel.ko || { echo "FAIL: insmod"; exit 1; }
    mkdir "$OV" && cat soc_accel.dtbo > "$OV/dtbo"
    for _ in 1 2 3 4 5 6 7 8 9 10; do [ -c /dev/soc_accel ] && break; sleep 0.2; done
    [ -c /dev/soc_accel ] || { echo "FAIL: no /dev/soc_accel"; exit 1; }
    echo "soc_accel loaded, CmaFree $(awk '$1 == "CmaFree:" { print $2 " kB" }' /proc/meminfo)"
fi

if has hal; then
    echo; echo "== generation (llama-cli, MRD, -t 1, greedy, seed 1, 64 tokens)"
    for mode in validate on; do
        base=gen-$mname-$mode
        SOC_ACCEL=$mode SOC_ACCEL_BACKEND=device GGML_CPU_TILED_MM=0 \
            setsid -w ./llama/llama-cli -m "$model" -p "Explain why the sky is blue." -n 64 \
            -t 1 -tb 1 --temp 0 --seed 1 -st --no-warmup < /dev/null > "$base.out" 2> "$base.err"
        r=$?; [ $r -eq 0 ] || rc=$r
        awk '/^> /{f=1;next} /^\[ Prompt:/{f=0} f' "$base.out" > "$base.reply"
        echo; echo "-- SOC_ACCEL=$mode (exit $r): $(grep -a -o '\[ Prompt:.*\]' "$base.out" | tail -1)"
        grep -a -E 'soc_accel: (v3|engine)' "$base.err" | tail -3
        [ "$mode" = on ] && { echo "   reply:"; sed 's/^/   | /' "$base.reply"; }
    done
    grep -aq 'soc_accel: engine validated_tokens=[1-9][0-9]* bad_tokens=0 ' "gen-$mname-validate.err" && echo "   validate: bad_tokens=0" \
        || { echo "   FAIL: validate reported bad tokens or no counters"; rc=1; }
    cmp -s "gen-$mname-on.reply" "gen-$mname-validate.reply" && echo "   on and validate replies match" \
        || { echo "   FAIL: on and validate replies DIFFER"; rc=1; }
fi

has base && LD_LIBRARY_PATH=$here/llama bench "$here/llama/llama-server" base
has prof && SOC_ACCEL_TIMERS=1 LD_LIBRARY_PATH=$here/llama-prof bench "$here/llama-prof/llama-server" prof --verbose
# A poll setting is spin, yield, irq or pace@NS (one register read every NS ns); poll_ns gives NS (default 5000).
poll_ns() { case "$1" in *@*) echo "${1#*@}" ;; *) echo 5000 ;; esac; }
# profsweep: the LLAMA_PROF build for each "group:poll[:ms]" in PROF_CONFIGS, with SOC_ACCEL_TIMERS and --verbose
if has profsweep; then
    for c in ${PROF_CONFIGS:-8:spin 8:yield 32:spin 32:yield 64:spin}; do
        IFS=: read -r g poll ms <<< "$c"
        LLAMA_ARG_STREAM_GROUP=$g LLAMA_ARG_STREAM_GROUP_MS=${ms:-500} SOC_ACCEL_POLL=${poll%@*} SOC_ACCEL_POLL_NS=$(poll_ns "$poll") \
            SOC_ACCEL_TIMERS=1 \
            LD_LIBRARY_PATH=$here/llama-prof bench "$here/llama-prof/llama-server" "profsweep-g$g-ms${ms:-500}-$poll" --verbose
    done
fi
# ab: AB_N pairs, this directory's default build and the one at AB_SERVER (another staged llama-server), alternating
# run by run, so both see the same conditions
if has ab; then
    [ -x "${AB_SERVER:-}" ] || { echo "FAIL: step ab needs AB_SERVER=<another llama-server>"; exit 2; }
    sha256sum "$AB_SERVER"
    for i in $(seq 1 "${AB_N:-5}"); do
        LD_LIBRARY_PATH=$here/llama bench "$here/llama/llama-server" "ab-new-$i"
        LD_LIBRARY_PATH=$(dirname "$AB_SERVER") bench "$AB_SERVER" "ab-old-$i"
    done
fi
# repeat: the default build REPEAT_N times (default 10), --verbose (the server's per-request timings in this log). With
# SAMPLE_S set, proc_sampler.py samples every thread of llama-server and python3 every SAMPLE_S s into
# proc-<tag>-<stamp>.csv. It costs CPU on the one MRD core (at 0.1 s with a /proc scan every sample, 40%): keep it off
# for timing, use 1 s or more when needed.
if has repeat; then
    for i in $(seq 1 "${REPEAT_N:-10}"); do
        tag=repeat-$i
        sampler=
        if [ -n "${SAMPLE_S:-}" ]; then
            python3 "$here/proc_sampler.py" "$here/proc-$tag-$stamp.csv" "$SAMPLE_S" &
            sampler=$!
        fi
        LD_LIBRARY_PATH=$here/llama bench "$here/llama/llama-server" "$tag" --verbose
        [ -z "$sampler" ] || { kill -TERM "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null; }
    done
fi
if has sweep; then
    for rep in $(seq 1 "${SWEEP_REPEAT:-1}"); do
        for poll in ${SWEEP_POLLS:-spin yield}; do
            for g in ${SWEEP_GROUPS:-1 2 4 8 16}; do
                for ms in ${SWEEP_GROUP_MS:-500}; do
                    LLAMA_ARG_STREAM_GROUP=$g LLAMA_ARG_STREAM_GROUP_MS=$ms SOC_ACCEL_POLL=${poll%@*} SOC_ACCEL_POLL_NS=$(poll_ns "$poll") \
                        bench "$here/llama/llama-server" "sweep-g$g-ms$ms-$poll-r$rep"
                done
            done
        done
    done
fi

echo; echo "== exit $rc ($(date -u +%FT%TZ))"
exit $rc
