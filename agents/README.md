# agents/

Files to give a machine and a new repository working AI-agent instructions.
Plain markdown, plus two small symlink scripts. Nothing here installs software
or changes anything except symlinks in your home directory.

| File | What to do with it |
| --- | --- |
| `AGENTS.md` | Global instructions. Copy to `~/.agents/AGENTS.md` and edit there. |
| `shims.sh` | Symlink each agent's global instruction file at `~/.agents/AGENTS.md`. Moves existing files aside as `.bak-<timestamp>`. |
| `link-skills.sh` | Symlink each `skills/<name>/` into `~/.agents/skills/<name>`. |
| `settings.md` | Which settings file each agent has, and the keys worth changing. Documentation only. |
| `skills/` | Authored skills (including `setup-ai-agent-repo/`: `SKILL.md`, reusable `sections/`, copyable `templates/`). See [skills/README.md](skills/README.md). |
| `skills/third-party.md` | The 65 installed upstream skills, grouped by job, with what to use for what. |

New machine:

```sh
cp AGENTS.md ~/.agents/AGENTS.md   # or edit the repo copy and symlink it
./shims.sh
./link-skills.sh
```

New repository: copy `skills/setup-ai-agent-repo/templates/` into it and follow
`skills/setup-ai-agent-repo/SKILL.md`, or tell your agent to read that file.
