## Safety

- **Do not post anything to the internet without explicit approval.** No
  publishing, commenting, uploading or webhook-firing on your own initiative,
  even for non-sensitive data.
- **Never write scratch files to `/tmp`, `/var/tmp` or `/dev/shm`.** Use a
  per-user temp directory (`~/.cache/tmp/<random>`) and clean it up.
- **Do not run `sudo` from an agent shell** — it cannot prompt, so it fails or
  silently does nothing and you will draw wrong conclusions from the output.
  Use `pkexec` for a single reviewable script, or stop and ask.
- **No destructive git** (`reset --hard`, `clean -fd`, `push --force`,
  `branch -D`) on branches you did not create in this session. If history looks
  wrong, stop and report.
- **Secrets never enter the repo or a prompt.** Read them from the environment
  or a secret store; if you find one committed, stop and report it.
- <Repo-specific: e.g. "the prod deploy is manual — never trigger it.", "the
  test suite writes to the shared dev database; use the local one.">
