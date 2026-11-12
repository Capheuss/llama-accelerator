#!/usr/bin/env bash
# Submit the current commit to the Classroom 50 repository.
#
#   scripts/submit.sh --check    validate only
#   scripts/submit.sh --auth     check CLASSROOM50_TOKEN can push, without pushing
#   scripts/submit.sh --push     validate, then push HEAD to Classroom 50 main
#
# The Submit workflow runs this on every push to master. To run it by hand,
# check out master and set CLASSROOM50_TOKEN to a token that can write
# contents and workflows on the Classroom 50 repository.
#
# A push to Classroom 50 main is a graded submission. `gh student submit`
# does the same thing (commit and push to the default branch), so it is not
# needed here. The submit/ tag marks the commit for assignments that grade
# on tags and gives each submission a name.

set -euo pipefail

target=${CLASSROOM50_REPO:-ECE382M-20/ece382m-20-fa26-project-group-2}
target_branch=main
mode=${1:-}

case $mode in
    --check|--auth|--push) ;;
    *) echo "usage: scripts/submit.sh --check | --auth | --push" >&2; exit 2 ;;
esac

cd "$(git rev-parse --show-toplevel)"

if [ "$mode" != --auth ]; then
    python3 scripts/check_submission.py
    if [ -n "$(git status --porcelain)" ]; then
        echo "submit: working tree is not clean; commit first" >&2
        exit 1
    fi
fi

sha=$(git rev-parse HEAD)
short=$(git rev-parse --short=7 HEAD)
tag=submit/$(date -u +%Y%m%dT%H%M%SZ)-$short

if [ "$mode" = --check ]; then
    echo "submit: check passed for $sha (nothing pushed)"
    exit 0
fi

if [ -z "${CLASSROOM50_TOKEN:-}" ]; then
    echo "submit: CLASSROOM50_TOKEN is not set" >&2
    exit 1
fi

# Pass the token in a header so it never appears in a URL or in the log.
auth=$(printf 'x-access-token:%s' "$CLASSROOM50_TOKEN" | base64 | tr -d '\n')
url=${CLASSROOM50_URL:-https://github.com/$target.git}

if [ "$mode" = --auth ]; then
    # GitHub only answers a push negotiation for credentials with write access,
    # so a dry run proves the token can submit. It also reports a non-fast-forward
    # if Classroom 50 main has diverged from this commit. Nothing is sent.
    if ! GIT_TERMINAL_PROMPT=0 git -c credential.helper= \
            -c "http.$url.extraheader=AUTHORIZATION: basic $auth" \
            push --dry-run "$url" "$sha:refs/heads/$target_branch"; then
        echo "submit: CLASSROOM50_TOKEN cannot push $sha to $url $target_branch" >&2
        exit 1
    fi
    echo "submit: token can push to $target $target_branch (dry run, nothing pushed)"
    exit 0
fi

if [ "$(git rev-parse --is-shallow-repository)" = true ]; then
    echo "submit: shallow clone; full history is needed to push" >&2
    exit 1
fi
if ! git merge-base --is-ancestor HEAD origin/master 2>/dev/null; then
    echo "submit: HEAD is not on origin/master; submissions come from master only" >&2
    exit 1
fi

echo "submit: pushing $sha to $target $target_branch as $tag"
# No force: Classroom 50 main must only move forward along master.
git -c "http.$url.extraheader=AUTHORIZATION: basic $auth" \
    push "$url" "$sha:refs/heads/$target_branch" "$sha:refs/tags/$tag"
echo "submit: done"
