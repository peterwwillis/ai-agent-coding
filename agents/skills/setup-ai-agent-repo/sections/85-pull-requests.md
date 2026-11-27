## Pull requests

<Delete this section if the repo does not take PRs; if it is an upstream
project you contribute to, keep it and add the project's own contribution
policy link — see `CONTRIBUTING.md`.>

- Open the PR as a **draft**, then flip it to ready for review once the gate is
  green and you would defend the diff.
- **Never merge.** Merging is the human's decision; so is closing someone
  else's PR.
- **Never write PR descriptions, review replies or issue comments on the
  user's behalf.** Draft them and hand them over, or stop and ask.
- After pushing, watch the CI run for the branch: list runs, wait for them to
  finish, read the failing job's log, and fix the cause. Do not re-run a
  flaky job more than twice without a note in the PR.
- Check for merge conflicts and update the branch before asking for review.
- If the project forbids automated contributions (many upstreams do), stop:
  do not push, do not comment, and tell the user why.
- Scratch material for reviewers that must not be merged (design notes, logs,
  screenshots) goes in a gitignored `.pr/` directory, never in `docs/`.
