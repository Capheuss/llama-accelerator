#!/bin/sh
# Host test for soc_diag.c: builds it with a stub main, runs it, checks the report.
#   soc/sw/test_soc_diag.sh [CC]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cc=${1:-${CC:-cc}}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
fail() { echo "FAIL: $*"; exit 1; }

printf 'int main(void) { return 0; }\n' > "$tmp/main.c"
"$cc" -std=c11 -O2 -Wall -Wextra -Werror -pedantic -DSOC_DIAG_ORIGIN='"test"' -DSOC_DIAG_COMMIT='"abc"' \
    "$here/soc_diag.c" "$tmp/main.c" -o "$tmp/bin"

# 1. Report on stderr and in soc_diag.txt next to the binary.
(cd "$tmp" && ./bin 2> stderr.txt) || fail "binary exited nonzero"
[ -f "$tmp/soc_diag.txt" ] || fail "no soc_diag.txt next to the binary"
for key in "==== soc_diag v1" "build: test, commit at configure abc" "ids: uid" "exe: $tmp/bin" "cmdline: pid" \
           "parent 1: pid" "cpus:" "meminfo MemTotal:" "/dev/mem opens:" "nr_hugepages writable:" \
           "==== soc_diag end ===="; do
    grep -qF "$key" "$tmp/soc_diag.txt" || fail "report lacks '$key'"
    grep -qF "$key" "$tmp/stderr.txt" || fail "stderr lacks '$key'"
done
grep -qF "soc_diag: report written to $tmp/soc_diag.txt" "$tmp/stderr.txt" || fail "no 'written to' line"

# 2. A second start appends.
(cd "$tmp" && ./bin 2> /dev/null)
c=$(grep -c "^==== soc_diag v1" "$tmp/soc_diag.txt"); [ "$c" -eq 2 ] || fail "second start did not append ($c reports)"

# 3. SOC_DIAG=0 turns it off.
rm "$tmp/soc_diag.txt"
(cd "$tmp" && SOC_DIAG=0 ./bin 2> stderr0.txt)
[ ! -e "$tmp/soc_diag.txt" ] && [ ! -s "$tmp/stderr0.txt" ] || fail "SOC_DIAG=0 still reported"

# 4. Binary directory not writable: falls back to the working directory.
mkdir "$tmp/ro" "$tmp/wd"
cp "$tmp/bin" "$tmp/ro/bin"
chmod a-w "$tmp/ro"
if [ ! -w "$tmp/ro" ]; then
    (cd "$tmp/wd" && ../ro/bin 2> /dev/null)
    [ -f "$tmp/wd/soc_diag.txt" ] || fail "no fallback to the working directory"
fi
chmod u+w "$tmp/ro"

echo "soc_diag test: PASS"
