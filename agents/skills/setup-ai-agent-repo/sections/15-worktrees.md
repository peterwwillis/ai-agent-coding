## Worktrees

<Delete this section if the repo is solo and one branch at a time is enough.>

- Never change files in the `main` worktree. Start a worktree + branch first,
  and do all work there:
  `git worktree add ../<repo>-<branch> -b <branch>`, then treat that path as
  the session's working directory.
- One branch per change; no opportunistic edits to unrelated files because
  "while I'm here".
- Remove the worktree when the branch is merged (`git worktree remove <path>`).
- Commit and push from the worktree; the `main` checkout stays clean so the
  next session starts from a known state.
