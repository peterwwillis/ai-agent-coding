## Filesystem and privilege

- **Never write files to `/tmp`.** Use a new dir name in `~/.cache/tmp/` with a
  random postfix. Clean up temp files and dirs once you no longer need them.

- **NEVER run `sudo` on the desktop laptop. `sudo` from an agent does not
  work** — it cannot prompt, so it fails (or with `sudo -n`, fails silently
  with a nonzero exit), and you will draw WRONG conclusions from the failed
  command's output. This is not a suggestion; it is a hard rule.
  - Use `pkexec <command>` for privileged commands on the desktop laptop.
  - If a `pkexec` call is denied or unanswered, STOP and report — do not
    fall back to `sudo`, and do not treat the failed privileged command as
    evidence about the system (e.g. "X is not configured").
  - Unprivileged reads (`ip link`, `ls /etc`, `nmcli`) are fine, but do not
    prefix them with `sudo "just in case"`.
  - Prefer one idempotent, reviewable script run as a unit over a string of
    ad-hoc privileged one-liners.
