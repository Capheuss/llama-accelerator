#!/bin/bash
# #119: the engine's next-token prefetch backs off when its guesses miss (a sampler that is not greedy), and never
# changes the tokens. On the host, model backend:
#   soc/tests/prefetch_backoff.sh <prefetch_backoff binary> <model.gguf> [N]
# 1. second-best tokens with prefetch: at most 4 misses in a row, then one guess every 64 tokens (backed_off > 0)
# 2. the same with prefetch off: the same tokens
# 3. greedy with prefetch: never backs off
# 4. a second-best request, then a greedy one: the greedy one starts with prefetch (the backoff starts over per prompt)
set -u
bin=$1 model=$2 n=${3:-150}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export SOC_ACCEL_BACKEND=model GGML_CPU_TILED_MM=0
rc=0
stat() { grep -o "$1=[0-9]*" "$2" | tail -1 | cut -d= -f2; }
SOC_ACCEL_PREFETCH=1 "$bin" "$model" second "$n" > "$tmp/s1" 2> "$tmp/e1" || { echo "FAIL run 1"; tail -3 "$tmp/e1"; exit 1; }
SOC_ACCEL_PREFETCH=0 "$bin" "$model" second "$n" > "$tmp/s0" 2> "$tmp/e0" || { echo "FAIL run 2"; tail -3 "$tmp/e0"; exit 1; }
SOC_ACCEL_PREFETCH=1 "$bin" "$model" greedy "$n" > "$tmp/g1" 2> "$tmp/eg" || { echo "FAIL run 3"; tail -3 "$tmp/eg"; exit 1; }
SOC_ACCEL_PREFETCH=1 "$bin" "$model" second-greedy "$n" > "$tmp/sg" 2> "$tmp/esg" || { echo "FAIL run 4"; tail -3 "$tmp/esg"; exit 1; }
grep "soc_accel: engine backend" "$tmp/e1" "$tmp/eg" "$tmp/esg" | sed 's/^[^:]*://'
miss=$(stat misses "$tmp/e1") hit=$(stat hits "$tmp/e1") back=$(stat backed_off "$tmp/e1")
max_miss=$((4 + n / 64 + 1))
if [ -z "$miss" ] || [ "$miss" -gt "$max_miss" ] || [ "$hit" -ne 0 ] || [ "$back" -lt $((n - max_miss - 1)) ]; then
    echo "FAIL second-best: misses $miss (at most $max_miss), hits $hit (0), backed_off $back (at least $((n - max_miss - 1)))"; rc=1
else
    echo "ok   second-best: $miss misses, then backed off $back times"
fi
if cmp -s "$tmp/s1" "$tmp/s0" && [ "$(wc -l < "$tmp/s1")" -eq "$n" ]; then echo "ok   prefetch on and off give the same $n tokens"
else echo "FAIL prefetch changed the tokens"; rc=1; fi
gback=$(stat backed_off "$tmp/eg") ghit=$(stat hits "$tmp/eg")
if [ "$gback" = 0 ] && [ "$ghit" -ge $((n - 2)) ]; then echo "ok   greedy: $ghit hits, never backed off"
else echo "FAIL greedy: hits $ghit (at least $((n - 2))), backed_off $gback (0)"; rc=1; fi
# the greedy request's hits come only from it (the second-best one has none)
shit=$(stat hits "$tmp/esg")
if [ -n "$shit" ] && [ "$shit" -ge $((n - 2)) ] && cmp -s <(tail -n "$n" "$tmp/sg") "$tmp/g1"; then
    echo "ok   a greedy request after a second-best one: $shit hits, the same tokens as alone"
else echo "FAIL a greedy request after a second-best one: hits $shit (at least $((n - 2)))"; rc=1; fi
echo "RESULT: $([ $rc -eq 0 ] && echo PASS || echo FAIL)"
exit $rc
