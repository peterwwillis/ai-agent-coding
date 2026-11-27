## Agent skills

Repeatable procedures live as skills in [.agents/skills/](.agents/skills/), not
as prose in this file.

- Before inventing a procedure, check the installed skills — most workflows
  (specs, tickets, tests, review, docs, releases) already exist.
- A repo skill is for what is true **only here**: release steps, data refresh,
  provider onboarding, migration order.
- `SKILL.md` frontmatter: `name` matching the directory, and a `description`
  that says when to use it.
- When a skill and this file disagree, the skill wins for its procedure; fix
  whichever is wrong in the same commit.

| Task | Skill |
| --- | --- |
| <topic> | <[.agents/skills/<name>/SKILL.md](.agents/skills/<name>/SKILL.md)> |
