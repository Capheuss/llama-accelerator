#!/usr/bin/env bash
# Run every lint check that gates master. CI runs this same script.
#
#   scripts/lint.sh
#
# Tools are installed on first use into $LINT_HOME (default: <repo>/.lint).

set -uo pipefail

root=$(git rev-parse --show-toplevel)
cd "$root"

home=${LINT_HOME:-$root/.lint}
ec_version=3.0.3
ec=$home/bin/ec-$ec_version
venv=$home/venv
reqs=scripts/lint-requirements.txt

mkdir -p "$home/bin"

stamp=$venv/.stamp-$(sha256sum "$reqs" | cut -c1-16)
if [ ! -f "$stamp" ]; then
    echo "lint: installing python tools into $venv"
    rm -rf "$venv"
    python3 -m venv "$venv" || exit 2
    "$venv/bin/pip" install --quiet --disable-pip-version-check -r "$reqs" || exit 2
    touch "$stamp"
fi

if [ ! -x "$ec" ]; then
    echo "lint: installing editorconfig-checker $ec_version"
    case $(uname -m) in
        x86_64)  arch=amd64 ;;
        aarch64) arch=arm64 ;;
        *) echo "lint: unsupported machine $(uname -m)"; exit 2 ;;
    esac
    url=https://github.com/editorconfig-checker/editorconfig-checker/releases/download/v$ec_version/ec-linux-$arch.tar.gz
    tmp=$(mktemp -d)
    curl -fsSL "$url" | tar -xz -C "$tmp" || { echo "lint: download failed: $url"; exit 2; }
    mv "$tmp/bin/ec-linux-$arch" "$ec" && chmod +x "$ec"
    rm -rf "$tmp"
fi

failed=()

run() {
    local name=$1
    shift
    echo "== $name"
    if "$@"; then
        echo "   ok"
    else
        failed+=("$name")
    fi
}

model_naming() {
    "$venv/bin/python" - <<'PY'
import os
import re
import sys

pairs = re.findall(
    r'case\s+(LLM_ARCH_\w+)\s*:\s*\n\s+return new (llama_model_\w+)\s*\(',
    open("src/llama-model.cpp").read())

errors = []
for arch, cls in pairs:
    suffix = arch[len("LLM_ARCH_"):]
    csuffix = cls[len("llama_model_"):]
    fname = csuffix.replace("_", "-") + ".cpp"
    if not re.fullmatch(r'[A-Z][A-Z0-9_]*', suffix):
        errors.append(f"{arch}: suffix not upper snake case")
    if not re.fullmatch(r'[a-z][a-z0-9_]*', csuffix):
        errors.append(f"{arch}: class suffix not lower snake case")
    elif suffix.lower() != csuffix:
        errors.append(f"{arch}: expected class 'llama_model_{suffix.lower()}' but got '{cls}'")
    elif not os.path.isfile(f"src/models/{fname}"):
        errors.append(f"{arch}: expected src/models/{fname}")

if errors:
    print("\n".join(f"  - {e}" for e in errors))
    sys.exit(1)
PY
}

# Type-check the project's own Python. Upstream scripts need several GB of
# dependencies to resolve their imports and are not ours to fix.
typecheck() {
    local paths=()
    local p
    for p in soc scripts/make_submission.py scripts/check_submission.py scripts/test_check_submission.py; do
        [ -e "$p" ] && paths+=("$p")
    done
    [ ${#paths[@]} -eq 0 ] && return 0
    "$venv/bin/ty" check --exit-zero-on-warning "${paths[@]}"
}

run "editorconfig" "$ec"
run "flake8" "$venv/bin/flake8"
run "type check (ty)" typecheck
run "model naming" model_naming

if [ ${#failed[@]} -ne 0 ]; then
    echo
    echo "lint: FAILED: ${failed[*]}"
    exit 1
fi
echo
echo "lint: all checks passed"
