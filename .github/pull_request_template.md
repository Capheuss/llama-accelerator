## What and why

<!-- What this PR changes and why. Closes #N only if every acceptance criterion is met, otherwise Refs #N. -->

## Verification

<!-- Commands run, results, log paths, commit hash. For board runs: board mode and bitstream hash.
     Say which checks ran: C sim, synthesis, co-sim, implementation, host tests, on-board, autograder. -->

## Checklist

- [ ] Targets `dev` (only a submission PR from `dev` targets `master`)
- [ ] `scripts/lint.sh` passes
- [ ] Tested as the issue's verification section describes
- [ ] `CODEOWNERS` updated for any new, newly shared or removed paths, or none changed
- [ ] If `submission.json`'s model changed: URL pinned to `/resolve/<commit>/` and the model added to `soc/model/models.md` (AGENTS.md section 4), or the model is unchanged
- [ ] Touches shared files (see AGENTS.md section 1) and a teammate review is requested, or touches none
