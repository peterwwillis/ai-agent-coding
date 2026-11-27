## Quality gate

One command means "green":

```sh
<make check>     # <what it runs: tests, lint, typecheck, build>
```

- **Run it before every commit.** A red tree is never committed "to save
  progress"; leave the work uncommitted and say so instead.
- If it fails and auto-fixes files, re-run it until it passes cleanly.
- Fix the cause, not the check: do not add ignores, skip tests, delete
  assertions or loosen thresholds to reach green. If the bar itself is wrong,
  change it deliberately in [CONSTRAINTS.md](CONSTRAINTS.md) and say why.
- Changes to shared surfaces (public API, schema, CLI flags, config) carry
  their tests, docs and migration notes in the same commit.
