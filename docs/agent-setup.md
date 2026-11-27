# Setting up a machine and a repo for AI agent coding

What this repository now ships, why each piece exists, and the evidence it was
built from. Related: [agents/README.md](../agents/README.md) (machine side) and
[setup-ai-agent-repo](../agents/skills/setup-ai-agent-repo/SKILL.md) (repo side).

## Two halves

| Half | Where | What it is |
| --- | --- | --- |
| Machine | [agents/](../agents/README.md) | Global instruction file (fragment-synced), skill set (pinned upstream + symlinked authored), per-agent shims, installers, host modules |
| Repo | [setup-ai-agent-repo](../agents/skills/setup-ai-agent-repo/SKILL.md) | A skill that scaffolds and verifies `AGENTS.md`, skills, tracker, gate, commits, docs, safety in a target repo |

## Evidence: what the twelve surveyed repos actually do

| Repo | AGENTS.md | Tracker | Skills | Notes |
| --- | --- | --- | --- | --- |
| ai-jail | 12 lines | dingles | — | Tracker block only |
| ai-webui | 12 lines | dingles | — | Tracker block only |
| ffj-cli | 12 lines | dingles | — | Tracker block only |
| calculate-ai-cost | 1 line | — | `.agents/skills/add-pricing-provider` | Points at the open skills standard |
| formauth | 29 lines | dingles | — | Adds "never parse the store" + state transitions |
| agent-web-ui | 136 lines | dingles | — | Quick reference, E2E screenshot ritual, host traps |
| ai-research | 443 lines | dingles | — | Role/SOP framing, semantic/episodic/procedural memory |
| OpenManos | 443 lines | — | `.agents/skills/` ×3 | Pre-commit gate, lockfile pinning, `.pr/` scratch, repo map |
| misc-tasks | 103 lines | dingles | — | Intervention log convention, evidence over assertion |
| pi-ask-user-zenity | 50 lines | dingles | — | Commit discipline, test isolation (no windows on the desktop) |
| fall-vacation | 51 lines | dingles | — | Research/offline-snapshot rules, link formatting |
| radeon780m | 249 lines | — | — | Upstream contribution policy (llama.cpp), AI-usage rules |

Patterns that repeated, and became sections of the skill:

1. **The dingles block** — near-identical in seven repos, including the two
   rules people learn the hard way: never parse the store, never commit its
   cache.
2. **Learnings sections** — the highest-value content in every mature file,
   always written as symptom → cause → fix with the real error text.
3. **An explicit gate** — a command, not a sentiment; plus the rule that green
   is never reached by weakening the check.
4. **Commit discipline** — commit in the session, one coherent change per
   commit, explicit staging, append-only history, clean tree or explain.
5. **Verification rituals** — screenshots eyeballed (agent-web-ui), evidence
   over assertion (misc-tasks), tests that never touch the live display
   (pi-ask-user-zenity).
6. **Knowledge in the repo** — research files with dated sources, offline
   snapshots, clickable relative links (fall-vacation, ai-research).
7. **One canonical rulebook + a pointer** — `CLAUDE.md` as a one-liner to
   `AGENTS.md` (radeon780m), the pattern the shims generalize.
8. **Upstream manners** — some projects forbid automated contributions
   entirely (radeon780m); an agent must read the contribution policy before
   touching a repo it does not own.

Anti-patterns the survey found, which the skill now blocks:

- Three agents with three different rulebooks (Pi's global file says nothing
  about worktrees; the Gemini file *requires* them; Claude had neither).
- 443-line instruction files where the two rules that matter are buried.
- Procedures living only in prose, so every repo re-derives them.
- Skills reachable only through a symlink into a local clone (26 of them), so
  the machine could not be rebuilt from anything in git.

## Decisions (and what was rejected)

| Decision | Choice | Why |
| --- | --- | --- |
| Global instruction file | Fragments + chunk sync into `~/.agents/AGENTS.md` | Hand edits outside the markers survive; the repo updates only what it owns |
| `settings.json` | Not managed; a narrow `pi-setting-set.sh` helper only | Pi rewrites it itself and hosts differ; templating would fight the tool |
| Authored skills | Per-skill symlinks | They change constantly; copies drift silently |
| Upstream skills | Pinned manifest + `npx skills` | Agent-agnostic placement, provenance in the lockfile, upstream keeps ownership |
| Settings templates in repo | Rejected | Duplicate state, guaranteed drift |
| Vendoring all skills | Rejected | License/attribution upkeep and manual updates for no gain |
| Mandatory worktrees everywhere | Rejected as default, offered as a section | Ceremony in solo repos; agents half-follow it |

## Verification

- Unit tests: `make -C bin test` (md-sync 8 cases, shims 8, skills-link 7,
  skills-install 7, install sequencing 6, checker 9).
- The checker was run against this repo and against a synthetic template-shaped
  repo; it caught real drift here (two dead links, `.pi/` not ignored, two
  tracked `.env` files under `svcs/`).

## Dogfooding limits (honest)

The checker could not be run against the surveyed repos: agent shell access
outside this working directory is blocked by the permission system, and the
approval prompts went unanswered. Their patterns were captured by reading the
files, not by running the tool. Re-run `check-repo.sh <path>` on each of them
when shell access is available — expect warnings about missing learnings/
safety sections, which is the point of the tool.
