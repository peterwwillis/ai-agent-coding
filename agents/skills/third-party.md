# Third-party skills

65 skills from three upstreams, installed in `~/.agents/skills`. Local skills
live in this directory; these do not. Grouped below by the job they do, with
one recommendation per job at the end.

| Source | Count | How it got here |
| --- | --- | --- |
| `mattpocock/skills` | 38 | `npx skills add mattpocock/skills`, recorded in `~/.agents/.skill-lock.json` |
| `addyosmani/agent-skills` | 26 | **symlinks** into a local clone at `~/git/GITHUB.COM/ADDYOSMANI/agent-skills`. Not in the lock file, so `npx skills` does not manage or update them |
| `vercel-labs/skills` | 1 | `find-skills`, recorded in the lock file |

Reinstall a mattpocock skill: `npx skills add mattpocock/skills -s <name> -g`.
Refresh the addyosmani set: `git -C ~/git/GITHUB.COM/ADDYOSMANI/agent-skills pull`
— the symlinks follow the clone.

## Routers and meta

| Skill | Use when |
| --- | --- |
| `ask-matt` | You know the job but not which skill does it |
| `using-agent-skills` | Start of a session; deciding which workflow applies |
| `find-skills` | The capability does not exist yet and you want to install one |
| `context-engineering` | AGENTS.md/rules files are wrong, or output quality dropped after a task switch |

## Idea to spec

| Skill | Use when |
| --- | --- |
| `idea-refine` | The idea is still vague; expand options, then converge |
| `interview-me` | Requirements are underspecified and you need the real intent, one question at a time |
| `grilling` | A plan exists and needs to be stress-tested |
| `grill-me` / `grill-with-docs` | Same, and you want an ADR and glossary written as you go |
| `loop-me` | Grilling for a workflow/spec workshop inside this workspace |
| `wait-what` | The last message did not land and needs re-pitching |
| `to-questionnaire` | You cannot answer a decision and someone else must |
| `spec-driven-development` | New project or significant feature with no spec yet |
| `to-spec` | Capture what you already discussed as a spec, no interview |
| `doubt-driven-development` | Cross-examine every non-trivial decision before it stands |

## Plan and tickets

| Skill | Use when |
| --- | --- |
| `planning-and-task-breakdown` | A spec exists and needs ordered, implementable tasks |
| `to-tickets` | Publish the plan as tracer-bullet tickets with blocking edges |
| `wayfinder` | Work is bigger than one agent session; map it as decision tickets |
| `triage` | Issues and external PRs need categorising and an agent-ready brief |

## Build

| Skill | Use when |
| --- | --- |
| `implement` | Execute a spec or ticket set |
| `implement-spec` | Execute a written specification specifically |
| `incremental-implementation` | The change touches more than one file; land it in thin slices |
| `tdd` / `test-driven-development` | Red-green-refactor on features and bug fixes |
| `prototype` | Throwaway code to answer a design question |
| `source-driven-development` | Verify the approach against official docs before writing code |
| `migrate-to-shoehorn` | TypeScript tests full of `as` assertions |
| `scaffold-exercises` | Building course/exercise material |

## Design and refactor

| Skill | Use when |
| --- | --- |
| `codebase-design` | Deciding module seams, interfaces, what stays hidden |
| `improve-codebase-architecture` | Scan for deepening opportunities and pick one to fix |
| `code-simplification` | Code works but is harder to read than it should be |
| `api-and-interface-design` | Designing endpoints, type contracts, module boundaries |
| `domain-modeling` | Pinning vocabulary in CONTEXT.md, writing ADRs |
| `deprecation-and-migration` | Removing an API, migrating users or a schema without downtime |
| `setup-ts-deep-modules` | TypeScript monorepo that should hide implementation per package |

## Review and quality

| Skill | Use when |
| --- | --- |
| `code-review` | Review a branch/diff against a fixed point, on two axes |
| `code-review-and-quality` | Broad pre-merge quality sweep across many dimensions |
| `constraint-driven-development` | The quality bar is unwritten, or agents keep lowering it |
| `security-and-hardening` | Untrusted input, auth, sessions, dependencies, OWASP work |
| `performance-optimization` | Core Web Vitals, N+1 queries, a known regression |
| `accessibility-engineering` | WCAG 2.2 AA audit and remediation |
| `frontend-ui-engineering` | Building UI that must look production-quality |
| `browser-testing-with-devtools` | Inspect DOM/console/network in a real browser |
| `observability-and-instrumentation` | Logging, metrics, tracing, alerting |

## Debugging

| Skill | Use when |
| --- | --- |
| `diagnosing-bugs` | Hard bug, flaky test, or performance regression |
| `debugging-and-error-recovery` | Build or test suite broke and the cause is unclear |

## Git and shipping

| Skill | Use when |
| --- | --- |
| `git-workflow-and-versioning` | Committing, branching, splitting a messy tree, releases |
| `resolving-merge-conflicts` | Mid-merge or mid-rebase conflict |
| `pr` | Writing a PR body |
| `git-guardrails-claude-code` | Block `push`, `reset --hard`, `clean -fd` before they run |
| `setup-pre-commit` | Husky + lint-staged + typecheck + tests on commit |
| `ci-cd-and-automation` | Pipeline setup, quality gates in CI, deployment strategy |
| `build-test-release` *(local)* | One-command build/test/release that converges when interrupted |
| `shipping-and-launch` | Pre-launch checklist, monitoring, rollout, rollback |
| `wizard` | Human-only steps: credentials, dashboards, one-off cutover |

## Docs, research, writing

| Skill | Use when |
| --- | --- |
| `research` | Investigate against primary sources, write findings into the repo |
| `research-docs-workflow` *(local)* | Findings live under docs/research/ with dated sources |
| `offline-web-snapshots` *(local)* | Cache pages under docs/offline/ so docs read offline |
| `documentation-and-adrs` | Record a decision, or find docs that drifted from code |
| `generate-code-docs` *(local)* | API docs from docstrings/types, no AI-written prose |
| `writing-for-agents` | Writing AGENTS.md, skills, or any doc an agent consumes |
| `writing-fragments` / `writing-beats` / `writing-shape` | Long-form prose for humans: explore, assemble, shape |
| `teach` | Explain a concept to you inside the workspace |

## Web and browser (local)

| Skill | Use when |
| --- | --- |
| `agent-browser` | Real Chrome; a fetch is blocked or needs interaction/screenshots |
| `bot-protected-fetching` | DataDome/CAPTCHA/rate limits; slow, jittered, stop-on-block |
| `browser-use-xvfb` | Same, without stealing desktop focus |
| `alltrails-trail-data` | AllTrails specifically (coords, parking, alerts) |

## Repo and session housekeeping

| Skill | Use when |
| --- | --- |
| `setup-matt-pocock-skills` | This repo uses the engineering skills and needs their tracker labels and domain docs wired |
| `handoff` | Compact the conversation so another agent can continue |
| `claude-handoff` | Same, but hand off to a live background agent |
| `retro` | Look back on a session and extract lessons |

# Recommendations

## The default chain for a repo

1. `ask-matt` or `using-agent-skills` — once, to see what exists.
2. `spec-driven-development` — or `to-spec` if the discussion already happened.
3. `planning-and-task-breakdown` → `to-tickets`.
4. `tdd` while implementing, `incremental-implementation` to keep slices small.
5. `code-review` before merge; `constraint-driven-development` once the bar
   starts eroding.
6. `git-workflow-and-versioning` + `pr` for the mechanics.

## Overlaps: pick one per job

| Job | Use | Not | Why |
| --- | --- | --- | --- |
| Test-first loop | `tdd` | `test-driven-development` | Same loop; `tdd` is tighter and expects integration tests |
| Branch review | `code-review` | `code-review-and-quality` | Two-axis review against a fixed point is sharper for a diff; use the broader one for a whole-codebase sweep |
| Hard bug | `diagnosing-bugs` | `debugging-and-error-recovery` | Diagnosis loop vs recovery after a broken build |
| New spec | `spec-driven-development` | `to-spec` | One builds it, the other records what was already said |
| Stress-test a plan | `grilling` | `grill-me` | Same skill, `grilling` is the general one; `grill-with-docs` adds ADRs |
| Requirements | `interview-me` | `grilling` | Interview extracts intent; grilling attacks a plan. Do both, in that order |
| Plan then publish | `planning-and-task-breakdown` + `to-tickets` | either alone | Ordering and tracker publication are different jobs |
| Repo setup | `setup-ai-agent-repo` (local) | `setup-matt-pocock-skills` | Ours writes AGENTS.md, gate, tracker line; theirs configures *its* skill vocabulary and domain docs. Run theirs too only if you use those skills |
| Vocabulary vs decisions | `domain-modeling` | `documentation-and-adrs` | CONTEXT.md vs ADR; they complement, they do not compete |
| Docs for agents | `writing-for-agents` | `writing-beats` | One is machine instructions, the others are prose for humans |

## Skip unless the situation is exactly this

- `scaffold-exercises` — course material.
- `migrate-to-shoehorn` — TypeScript-only, one assertion style.
- `setup-ts-deep-modules` — TS monorepos with dependency-cruiser.
- `wayfinder` — multi-session epics.
- `loop-me`, `teach`, `retro` — workshops and reflection, not delivery.
- `wizard` — only when a human must do something the agent cannot.

## Caveats

- The 26 `addyosmani/agent-skills` entries are symlinks into a clone, not
  managed installs. If the clone moves or is deleted, those skills vanish.
- `npx skills` updates only the 39 skills in the lock file; nothing here keeps
  the other 26 current except pulling the clone.
- Descriptions drift: `~/.agents/skills/<name>/SKILL.md` is the authority.
