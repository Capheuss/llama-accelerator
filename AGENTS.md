# Instructions for agents and contributors

This repository is Team 2's ECE382M final project: a modified llama.cpp with a hardware
accelerator for the Ultra96. It is a private copy with no upstream link. Upstream
contribution rules, including [CONTRIBUTING.md](CONTRIBUTING.md), do not apply here.

Read first, in this order:
1. [FINAL_PROJECT_CONTEXT.md](FINAL_PROJECT_CONTEXT.md): project context, repo map, board access, conventions.
2. [project-documents/PLAN.md](project-documents/PLAN.md): the design plan and milestones.
3. The GitHub issue you are working on (`gh issue view <N> -R Capheuss/llama-accelerator`).

Pass `-R Capheuss/llama-accelerator` to every `gh` command.

## 1. Branches and pull requests

There are two long-lived branches:

- `dev` is the default branch. All development lands here.
- `master` is the release branch. A push to `master` is a graded submission: the `Submit`
  workflow validates `submission.json` and pushes the commit to `main` of the Classroom 50
  repository (`ECE382M-20/ece382m-20-fa26-project-group-2`).

GitHub enforces most of these rules with repository rulesets (Settings -> Rules -> Rulesets),
with no bypass on `master` for anyone, admins included. On `dev`, repository admins may bypass
them when merging a pull request:

- `dev` and `master`: no direct pushes, force pushes or deletion. Changes arrive by PR only.
- `dev`: the `lint` check must pass and the branch must be up to date with `dev`. A PR that
  touches a shared path needs approval from another teammate, through [CODEOWNERS](CODEOWNERS).
- `master`: one approval from another teammate, re-approved after any new push. The `release checks`
  check must pass (`lint` already passed on `dev`). Merge commits only, so `master` keeps the `dev` history.

The rest (scoped PRs, issue references, verification, team agreement before a submission) is
up to the team. Follow all of it exactly.

Working on an issue:

- One issue, one branch. Branch from an up-to-date `dev` and name it `issue-<N>-<short-slug>`.
- Never commit or push to `dev` or `master` directly. All work reaches `dev` through a pull
  request that passes the lint check (section 2).
- A PR into `dev` needs a review from another teammate before merge when it touches anything
  that another issue also uses or changes. Request the review; do not merge without it. This
  always includes:
  - `ggml/` and any other upstream llama.cpp source
  - `soc/docs/INTERFACE.md`, `soc/golden/`, register headers
  - `soc/vivado/build.tcl`, `soc/overlay/`, `submission.json`
  - `project-documents/`, `FINAL_PROJECT_CONTEXT.md`, `AGENTS.md`, `CLAUDE.md`
  - `.github/`, lint configuration, CMake files, shared scripts in `scripts/` and `soc/tests/`

  If unsure, check which open issues link to the file. When in doubt, ask for review.
- Keep [CODEOWNERS](CODEOWNERS) current. It is how GitHub knows which paths are shared, so every
  PR updates it in the same PR when it:
  - adds a new file or directory owned by its issue: add it to section 2 with no owners and a
    comment naming the issue and you (`/soc/hls/gemv/   # #12 @you GEMV kernel`)
  - makes a file another issue depends on, or starts depending on another issue's file: move
    it to section 3, owned by the whole team
  - finishes with a path no longer in use: remove its line

  Never list one person as the only owner of a path, or their own PRs to it cannot merge.
  CODEOWNERS is itself shared, so a PR that changes it needs a teammate's review. GitHub reads
  it from the base branch, so a change takes effect once its PR is merged into `dev`.
- A PR that only adds or changes files owned by its own issue may be merged by its author once
  the check passes.
- Keep PRs small and scoped to their issue. Do not mix in unrelated cleanup.
- Reference the issue in the PR body: `Closes #N` only if every acceptance criterion is met
  (section 3), otherwise `Refs #N`. Never write close, fix or resolve (in any form) next to an
  issue number anywhere else in a PR body or commit message, even negated: GitHub ignores the
  negation and closes the issue on merge ("does not close #4" closed #4). Write "#4 stays open"
  instead. Before merging, check the PR's sidebar lists no issue to close unless you meant it.
- Bring `dev` into your branch before asking for review. Resolve conflicts on the branch.
- Stacked PRs: a PR may target another open PR's branch when its work depends on it. Say so in
  its body (`Stacked on #N`). GitHub then treats them as a stack. Merge it base first:
  - Use the Merge button. `gh pr merge` is refused for a PR in a stack; from the command line use
    the asynchronous merge API, pinned to the reviewed head:
    `gh api -X PUT repos/Capheuss/llama-accelerator/pulls/<N>/merge-async -f merge_method=merge -f merge_action=direct_merge -f sha=<head sha>`,
    then `gh api repos/Capheuss/llama-accelerator/pulls/<N>/merge-async/<uuid>` until it says
    `merged`. Merging a PR also merges every open PR below it in the stack, so merge the bottom
    one (the one targeting `dev`) unless the whole stack is approved.
  - Never pass `--delete-branch` or delete a PR's branch by hand (`git push --delete`, the API).
    The repository deletes it on merge, and GitHub then **retargets** the next PR to `dev` and
    **rebases** its branch onto `dev`. Deleting it any other way can close the stacked PR
    instead: #52 was closed after `gh pr merge 51 --delete-branch`. When #52 merged normally,
    #55 was retargeted, rebased and its lint check ran.
  - The rebase rewrites the stacked branch's commits. Anyone with a local copy must take the
    remote version (`git fetch`, then `git reset --hard origin/<branch>` on a clean checkout)
    and not push the old history, which the push would reject anyway.
  - After the merge, check each stacked PR is still open, targets `dev` and passed lint.
  - If one was closed: restore its base branch from the merged PR's page, reopen it, then
    retarget it with `gh pr edit <N> --base dev`.

Making a submission:

- `master` changes only by a pull request from `dev`. No other branch may target `master`, and
  nobody pushes to it. The `release checks` job fails a PR into `master` from any other branch.
- A PR into `master` always needs a review from another teammate and the team's agreement that
  this is the build to submit, whatever files it touches.
- Before opening it: `scripts/submit.sh --check` passes on `dev`, and the build has been
  verified on the board as its issue requires.
- After merging, watch the `Submit` run and confirm the commit arrived on Classroom 50 `main`.
- Do not push to the Classroom 50 repository by hand, and do not run `gh student submit` in it.
  Either would make its history diverge from `master`.

For everyone:

- Commits and PRs carry only the human author's name. Do not add AI attribution of any kind:
  no `Co-authored-by`, no `Assisted-by`, no "Generated with" line. This applies to everyone
  on the team and to every tool.
- Agents: commit, push and open PRs only when the person you are working for asks. Never merge
  a PR into `master`, and never open one, unless that person asks for a submission in so many
  words. Write the PR description for the reviewer: what changed, why, and how it was verified.

## 2. Lint before every commit

- Run `scripts/lint.sh` before each commit and fix every failure. CI runs the same script, so a
  clean local run means a clean check. It needs Python 3.10 or newer and installs its pinned
  tools into `.lint/` on first use. The checks are the ones the upstream workflows ran:
  - EditorConfig (`editorconfig-checker`, config in `.editorconfig` and `.ecrc`)
  - flake8 with `flake8-no-print` (config in `.flake8`)
  - Python type check with `ty` (config in `ty.toml`), on the project's own Python
    (`soc/` and `scripts/make_submission.py`)
  - the llama.cpp model naming check
- Do not silence a check to get a commit through. If a rule is wrong for a file, change the
  configuration in its own reviewed PR and say why.
- The `Lint` workflow (`.github/workflows/lint.yml`) runs on every PR to `dev` and `master`.
  Its `lint` job runs on PRs to `dev` and is a required check there, so GitHub blocks the merge
  until it is green. PRs into `master` come from `dev`, which lint already checked, so they run
  only the required `release checks` job. Renaming either job breaks the
  rulesets: update them in the same PR.
- After a formatter or lint fix, re-run tests if code changed. Comment or whitespace-only fixes
  do not need a re-run.
- Do not add workflows that build or test on GitHub without team agreement. This is a private
  repository and Actions minutes are limited. Builds and tests run on the LRC machines.

## 3. Verify before you check a box or close an issue

- Do not tick an acceptance criterion, close an issue or write "done" until the thing has been
  built, run and observed to work. Code that compiles is not verified.
- Each issue lists its acceptance criteria and its verification. Run that verification. If it
  cannot be run (no board access, tool missing), leave the box unticked and say what is missing.
- Put the evidence in the PR or the issue: the command, the relevant output or log path, the
  commit hash, and for board runs the board mode and bitstream hash.
- Say which checks actually ran. C simulation, HLS synthesis, co-simulation, Vivado
  implementation, host tests, on-board runs and autograder scores are separate checks. One does
  not stand in for another.
- Report failures as failures, with the output. A partial result is recorded as partial.
- New code comes with a test at the lowest level that can catch its faults (see PLAN.md
  section 8). A bug fix comes with a test that fails without the fix.
- Close an issue only when every acceptance criterion is ticked with evidence. If scope changed,
  edit the criteria in the issue and say why, instead of quietly skipping one.

## 4. Working conventions

- Shared board: read-only inspection is fine. Ask in the team channel before loading a
  bitstream, inserting a module, changing CPU mode, rebooting, installing or deleting.
- Builds, tool projects (HLS, Vivado, co-simulation, the ASIC flow, kernel builds) and downloaded
  models and vectors go in `soc/work/` in your clone, git-ignored; logs go in `logs/` (git-ignored).
  Never commit either. Keep the clone itself under `/misc/scratch/<user>`, out of home directories.
- Run long jobs (HLS, Vivado, co-simulation, DC, cross-builds) in the background with a log file.
- Mark every number as measured or estimated, and give the source of a measurement.
- A PR that changes the model in `submission.json` also adds it to `soc/model/models.md` in the same
  PR: a row in the model-files table (pinned link, SHA-256, size) and the iteration's row in the
  submissions table. Pin the URL as `/resolve/<commit>/`, never `/resolve/main/`, so a re-upload
  cannot change the file or fail the grader's hash check. Run `scripts/check_submission.py --model`.
- Do not track upstream. Bring in an upstream fix only as a deliberate, reviewed cherry-pick.
- Keep changes to upstream llama.cpp files minimal and guarded (`GGML_SOC_ACCEL`). New code
  goes under `ggml/src/ggml-cpu/soc-accel/` or `soc/`.

## 5. Code and comment standards

- Read the surrounding code first and match its patterns.
- ASCII only in code and comments: `-`, `->`, `x`, `...` instead of unicode equivalents.
- Comments: short, only where the code is not self-explanatory, no hard wrapping to a fixed
  width, no restating the code, no references to the conversation or task that produced them.
- Write code first, then add the few comments it needs.
- Prefer existing infrastructure over new components.

## Resources

- [Build documentation](docs/build.md), [ultra96_toolchain.cmake](ultra96_toolchain.cmake)
- [Server usage](tools/server/README.md)
- [Course spec](project-documents/SoC_FinalProject_Reqs.pdf), [submission schema](submission.schema.json)
