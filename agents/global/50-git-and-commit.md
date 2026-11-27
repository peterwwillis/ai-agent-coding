## Git and commits

- **Commit finished work in the same session that finished it.** A completed
  change left uncommitted is unfinished work: the next session inherits an
  ambiguous working tree instead of a green commit.
- One commit per coherent change. Stage explicit filenames; `git add -A` sweeps
  stray downloads and scratch files into the commit.
- Subject: imperative, at most 72 characters. Body: what changed and why.
- Read `git status` and `git diff --staged` before committing, and only commit
  when the repo's declared checks pass. Never commit a red tree to "save
  progress"; name what is deliberately left uncommitted instead.
- History is append-only: no force-push, and no rewriting commits that are
  already pushed or shared. Rewording your own unpushed commits is fine.
- End a session with a clean working tree, or say in the final message which
  files you deliberately left uncommitted and why.
