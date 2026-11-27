## Commits

- **Commit finished work in the session that finished it.** A completed change
  left uncommitted is unfinished work: the next session inherits an ambiguous
  tree instead of a green commit.
- One commit per coherent change. Stage explicit filenames — `git add -A` will
  eventually sweep in a stray download or a local config.
- Read `git status` and `git diff --staged` before committing.
- Subject: imperative, at most 72 characters, optionally scoped
  (`api: reject empty ids`). Body: what changed and why, wrapped at 72.
- Match the repo's existing style — read `git log --oneline -20` first.
- History is append-only: no force-push, no rewriting shared commits.
- End the session with a clean tree, or name the files you deliberately left
  uncommitted and why.
