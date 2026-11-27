# .agents/skills/

Procedures for this repository only. Anything that is true in every repo
belongs in the installed global skills, not here.

Layout:

```
.agents/skills/<name>/SKILL.md
```

`SKILL.md` frontmatter:

```markdown
---
name: <name>                  # must match the directory name
description: <when to use it, third person, one sentence>
---
```

Rules:

- The description says **when**, not what. `Use when cutting a release or
  bumping the schema version.` beats `Release process documentation.`
- Procedure over prose: numbered steps, exact commands, expected outcome.
- Reference installed skills by name instead of restating their content.
- Keep one skill per repeatable procedure. If it needs three unrelated
  procedures, it is three skills.
- Anything the skill must *emit* (template, boilerplate) goes in
  `<name>/templates/` next to `SKILL.md`.
