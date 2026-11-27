## Hosts

Machine-specific facts live in the `ai-agent-coding` repo under
`env/local/<os>/<host>/`, not here. Two things worth knowing without looking:

- **thinkpad** — desktop laptop, Ubuntu LTS. The polkit agent
  (`lxqt-policykit-agent`) runs in the user session on `DISPLAY=:2`, so
  `pkexec` raises a GUI password prompt. Docker is Colima profile
  `ai-agent-1`; when it reports `Broken`, the fix is under
  `~/.config/colima/_lima/` (see the repo docs), not `colima start --force`.
- **macdaddy** — the macOS machine. Homebrew/mise install paths differ; check
  `env/local/macos/macdaddy/` before assuming a Linux path.

Before changing swap, boot configuration, or anything else that survives a
reboot on thinkpad, read the intervention logs in
`~/git/PERSONAL/misc-tasks/` — the traps are already written down there.
