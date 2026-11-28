---
name: build-test-release
description: Design or repair a project's local build, test and release pipeline — one command that gates, versions, builds and publishes; conventional-commit enforcement at commit time; convergent, resumable releases that verify what they shipped and never confuse unknown remote state with absence. Use when setting up a release process for a new or existing repo, deciding what "green" (the gate) means, making releases reliable or unattended, diagnosing a release that half-shipped, silently skipped, or published the wrong version, or wrapping a local publisher with CI.
---

Design notes for making shipping software boring: a build, test and release
process a human can run with one command, that converges when interrupted, and
that never claims more than it verified. Tool-agnostic by design — every phase is
described by the **role** a tool plays, not by product name. For a concrete
implementation of every idea here, see [`EXAMPLE-dingles.md`](EXAMPLE-dingles.md).

## The model

Six phases, one entry point:

```
audit → candidate → gate+artifacts → refs → release object → assets+verify
```

One command runs all of them, takes no arguments, and asks no questions (except
the secret unlock, which it asks for first). It **converges** rather than
executing a sequence: the VCS refs, the release host's API and the recorded
artifact manifest are the only state, so running it again after a crash, a locked
keychain, a failed gate or a partial upload continues where the last run stopped
and never publishes anything twice.

**A release cannot be made globally atomic.** Git refs and a release host are
different systems, and no local tool can wrap both in one transaction. So the
goal is not "it can never half-ship"; it is:

- a partial result is **detectable** (re-read, verify, report drift);
- **no published ref or asset is silently overwritten** (immutability);
- a retry **cannot mix artifact generations** (one expected-artifact manifest);
- **unknown remote state never looks like absence** (three-state queries);
- a rerun either **converges to one verified release** or **stops with an
  actionable error**.

Everything below is a phase that must be reconciled, or an invariant that makes
reconciliation safe.

Two leading words carry the rest:

- **gate** — the one command that defines "green". Nothing ships that did not
  come out of a green gate.
- **drift** — any disagreement between the records of a version: the release
  commit, the tag, the changelog section, the release object and its assets.
  Drift is auditable, and therefore reportable and repairable.

## Phase reference

### Audit — cheap, local, deterministic

Before anything is cut or built:

- clean working tree, intended branch, not behind the upstream;
- every release commit on the published line has its tag locally **and** on the
  remote, compared by peeled commit (an annotated tag object and the remote's
  representation differ even when they name the same commit);
- every tag has its changelog section;
- every pending commit classifies, or the run stops (never a guessed bump);
- release-looking tags that are malformed, local-only or off the main line are
  reported, not used;
- the remote state of every governed version is known (see tri-state below).

Audit is seconds; it belongs before the minutes-long gate and before any network
mutation.

### Candidate — local, unpublished, resumable

Cut the changelog section, the release commit and an **annotated** tag **locally**
first. Nothing is pushed yet. This candidate is *not* drift and *not* published
state: a rerun recognises it (tag exists locally, not on the remote, points at a
`chore: release vX.Y.Z` commit with a changelog section) and resumes it instead of
cutting a second version. If it cannot pass the gate, the public refs are
untouched and the candidate stays local for diagnosis; the message says so.

### Gate and artifacts — on the exact candidate, isolated

- Materialise the candidate commit in a **throwaway worktree** (or an exported
  archive). Never check out an older version in the developer's working copy: it
  can leave them detached, and it changes the release tooling underneath itself.
  A worktree also keeps untracked files out of the build.
- Assert the isolated tree's `HEAD` equals the expected commit **before** the gate
  and again **before** artifacts are prepared.
- Run the complete gate and the artifact builds there. The gate must be the same
  command developers run (see **Gate** below).
- Build every target from that commit with the version injected, into a
  **version-specific staging directory**.

Then record an **expected-artifact manifest** before the first upload: version,
source commit, toolchain/image identity, and every asset's name, size and sha256.
Leave the manifest's own hash out of itself; publish it last as the completion
record.

### Refs — publish the candidate, then prove it

Push the branch and the tag **together**, with `--atomic` where the server
supports it. Atomic push is a server capability, not a universal promise: request
it, and if it is refused, do **not** silently fall back to two pushes — re-read
the remote and report exactly which ref changed. After any push, re-read both refs
and compare exact commits before any release-host mutation.

Public refs are immutable. A tag that names the wrong commit is drift to report;
moving it makes every artifact ever published a lie.

### Release object — create only on confirmed absence

Query the release for the tag:

- **present** → reuse it and reconcile its notes; a failed notes update is a
  failed run, not a warning;
- **absent** → create it;
- **unknown** → stop. Do not create, do not upload.

### Assets and verification — content, not names

- For every expected asset already present: compare size and digest (download and
  hash if the host exposes no trustworthy digest). A name alone proves nothing.
- Upload what is missing; never overwrite what exists.
- Verify checksum files too: the `.sha256` must name its artifact and its digest
  must match the artifact's bytes. Name-only verification is how a zip from one
  build ends up next to a checksum from another.
- Upload the manifest last, and treat an existing manifest as immutable content to
  compare.
- Re-read the **complete** expected set after uploading and content-verify it,
  including assets skipped as already present. Unexpected remote assets are drift
  to report, not noise to ignore.

### Resume and artifact identity

Choose one strategy and document it:

- **staged reuse** — keep the version-specific staging directory; a rerun reuses
  those exact bytes after verifying them against the manifest;
- **reproducible rebuild** — deterministic archives (fixed timestamps and order)
  with a pinned toolchain, so a rebuild hashes identically.

If neither is available and the remote already has assets, **fail**: a rebuild
that "looks equivalent" can mix generations. The crash this prevents is concrete:
zip A uploads, the process dies before its checksum, the retry builds zip B, skips
the present zip by name and uploads checksum B next to zip A. Name-only
verification passes; the published checksum is a lie.

### Remote state is present, absent or unknown

Every remote question has three answers:

- **present** — a successful response was validated for the expected shape (an
  integer id, a well-formed asset array with names and sizes);
- **absent** — the host specifically said not found (a handled 404);
- **unknown** — auth failure, DNS/network error, timeout, TLS problem, unexpected
  HTTP status, truncated body, invalid JSON, missing fields.

Only **confirmed absence** authorizes a create or an upload. Never turn an error
into an empty id, an empty asset list, or a successful audit. A read-only report
that could not inspect the remote must say which checks it skipped and why.

Document a stable exit contract for the read-only modes, because hooks and CI
wrap them:

| Exit | Meaning |
|------|---------|
| `0` | every requested check completed and everything is synchronized |
| `1` | every check completed and found pending work or drift |
| `2` | at least one check could not be completed, so the result is unknown |

A warn-only hook must stay warn-only for every status, including 2.

## Gate — define green once

One command — `make build`, `npm test`, `cargo test`, `just check` — that runs
every required check with a hermetic runtime. Developers and automation run the
same command; the release pipeline runs *only* that command.

- **Layers with distinct jobs**: unit (fast, isolated), integration (real
  boundaries in-process), end-to-end (the built artifact driven the way a user
  drives it). One aggregate command runs all three.
- **Pinned toolchain**: pin container images by **digest**, pin or lock the
  packages the gate installs, and never install packages per run. A gate whose
  compiler or package set can change underneath it is not a gate. Record the
  resolved image/toolchain identity in artifact provenance.
- **Skips are failures**: use machine-readable test output and fail on any skip
  that is not in a narrow, reviewed per-test allowlist with a reason. A layer
  that produced no test events fails too. "Tool not installed" is not a reason
  in a hermetic image; it is a missing prerequisite, and missing prerequisites are
  hard failures with setup instructions.
- **No silent fallback**: do not fall back to the host toolchain, and do not let a
  target named as required quality tooling succeed without running.
- **Gate the tree you ship**, and only that tree (see the isolated candidate).

## Classify — one policy, enforced at commit time

The bump is derived from commit subjects. Choose one taxonomy, write it down, and
implement it **once**, shared by the commit hook and the release planner:

- `feat` → minor; `fix` → patch; every other recognised type → patch; **any**
  recognised type with `!` → major, and require a `BREAKING CHANGE:` paragraph so
  the changelog entry exists;
- a scope must be non-empty when parentheses are used;
- unknown types and malformed subjects are errors, never a silent patch;
- git-generated `Merge …`/`Revert …` and `fixup!`/`squash!`/`amend!` are skipped,
  as is the exact `chore: release vX.Y.Z` form (recognise it exactly, not by a
  broad prefix);
- install the hook with a versioned installer (`core.hooksPath` into the repo, or
  a tool-managed hooks directory) so a fresh clone gets it in one documented step;
- if shell constraints really force two front ends, keep the policy table in one
  file and add an exhaustive parity test. Do not maintain two hand-copied regexes.

Never prompt during release. A question at release time belongs at commit time.

## Version baseline

Derive the next version from the highest stable SemVer tag **on the published
release line** (reachable from the main branch on the remote), not from whatever
tags exist locally:

- compare SemVer components explicitly; do not rely on `sort -V`, locale, or
  architecture-specific suffix ordering;
- report malformed release-looking tags and local-only tags; do not let them pick
  the next public version;
- a tag on an unrelated branch is outside a single-main-line policy: report it and
  require an explicit operator decision;
- compare tag identities correctly for annotated tags (tag object vs peeled
  commit);
- a version with no releasable pending commit is not a release; say so.

## Secrets

Read the token once, early, before any expensive step, and name the fix when it is
unavailable ("unlock the keychain and re-run"). Then:

- never put the secret in an argv, a URL, a log line, an error, an artifact name
  or a committed file;
- pass it through a protected input channel (a `0600` config file named on the
  command line, a protected file descriptor, or the client's own credential
  store), not the environment of every child process;
- disable shell tracing while a secret is in scope, and redact by construction in
  any verbose HTTP diagnostics;
- parse `.env`-style files as data (`KEY=VALUE`), not as shell to execute — and do
  not store secret values in them;
- write retrieved tokens nowhere: not into a config, a manifest, git config, or a
  temp file that outlives the run.

## Ordering: cheap checks first

1. **Audit** (local, seconds)
2. **Auth** (one prompt at most)
3. **Candidate** (instant, local)
4. **Gate** + artifacts (minutes)
5. **Expected manifest** (instant)
6. **Refs** (network, atomic, then re-read)
7. **Release object** (network)
8. **Assets + verification + manifest last** (network)

A secret unlock that fails after a five-minute test run is the same bug as a
dirty tree discovered after the upload.

## Invariants

- Every side effect is **additive**: a changelog hunk, a commit, a tag, a release,
  an upload. No force-push, no tag moves, no deletions.
- Existing tags, releases and assets are **immutable**. A mismatch is drift.
- Refuse to run on: a dirty tree, a diverged upstream, a failed gate, a missing
  changelog section, an unknown remote state.
- A release **floor** (oldest version the automation governs) keeps a routine run
  from rebuilding ancient trees by surprise; report older drift, do not act on it.
- A rerun reaches a fixed point: it never creates a second version, never
  duplicates assets, and never alternates between two states.
- Checksums detect corruption; they do **not** authenticate the publisher.
  Signing/provenance is optional future work, not a claim.

## Modes

| Mode | Contract |
|------|----------|
| default | reconcile: cut and ship everything pending |
| `--plan` | print the ordered plan, change nothing; label remote-dependent parts unknown and exit 2 when they could not be inspected |
| `--check` | the 0/1/2 contract above, for hooks and CI |
| `--repair` | fix drift it can: create/push missing tags, complete missing releases |
| `--only <version>` | ship one already-cut version; never cut a new one; verify its tag/commit/changelog |
| `--no-publish` | cut, gate, push refs; stop before the release host |

Keep the underlying helpers callable on their own (cut-only, ship-only) for the
deliberate stop-halfway cases.

## CI as a thin wrapper

CI should authenticate, check out the intended source, choose an explicit
version/mode, invoke the **same local core publisher**, retain its persistent local
state under an explicitly configured persistent volume where appropriate, and
attest/export the result. It should not duplicate version selection, asset
enumeration or verification logic.

Hosted CI's persisted materialized state is not automatically the same as a
developer's local working cache. Local and CI pipelines drift when they
reimplement each other; compare behaviour against the same core implementation
rather than maintaining two.

## Failure catalogue

Distinct bugs, one mechanism each.

| Symptom | Mechanism |
|---------|-----------|
| Versions look released but were never published | audit "release commit has its tag on the remote"; push branch+tag atomically, then re-read both |
| Wrong next version, e.g. a patch on top of an old tag | derive from the highest stable SemVer tag on the published line, compared component-wise |
| A local-only or off-line tag silently changes the next version | report tag noise; only governed tags may set the baseline |
| Gate is green but tested nothing | pinned image, machine-readable results, fail on unexpected skips and empty layers |
| Green gate, unreleasable tag | gate the isolated candidate **before** pushing refs |
| Untracked source contaminates the gated build | gate in a worktree/archive of the candidate commit, never the developer's checkout |
| Release script changes under itself mid-run | run the orchestrator from the candidate tree snapshot, or keep loaded helpers stable |
| Bad secret discovered after a five-minute build | resolve auth first, with an actionable error |
| Re-run fails on "release already exists" | create-or-reuse; upload only missing assets |
| Release page misses assets while the pipeline says success | re-read the complete set and content-verify, including skipped assets |
| A published checksum describes a different zip | expected-artifact manifest before upload; verify checksums against their artifacts; publish the manifest last |
| A retry mixes two artifact generations | staged reuse or reproducible builds; fail when neither is available and assets already exist |
| An auth or parse failure looks like "no release" | three-state remote queries; only confirmed absence authorizes a create |
| Notes update failed silently | a failed reconciliation is a failed run |
| Process is a sequence of manual steps | one convergent entry point |
| Nobody can prove what shipped | durable published manifest with commit + per-asset hashes; local-only manifests cannot substitute |

## Tool categories

| Role | Must do | Typical choices |
|------|---------|-----------------|
| Task runner | one named entry point, callable by humans and CI | `make`, `just`, `task`, `npm run`, `cargo xtask` |
| VCS | annotated tags, hooks, cheap ref queries, atomic push | git, jj, hg |
| Hermetic runtime | reproduce the gate anywhere, pinned by digest | containers, devcontainers, Nix |
| Secret store | programmable read, local unlock | 1Password CLI, `secret-tool`, SOPS/age, Vault |
| Release host API | create/read release, upload and download assets | Forgejo/Gitea, GitHub, GitLab REST |
| Artifact builder | multi-target builds, injected version | goreleaser, `cargo dist`, hand-written matrix |
| Checksums / signing | verifiable downloads | `sha256sum`, `cosign`, `minisign` |
| Test-result reader | inventory skips and empty layers | `go test -json`, JUnit XML parsers |
| Changelog | deterministic from commits | a few lines of script, `git-cliff` |
| CI (optional) | thin wrapper around the local core publisher | any pipeline runner |

## Wiring a project up

1. **Choose the gate.** One command, all layers, pinned toolchain, failing on
   skips and missing prerequisites.
2. **Enforce the commit taxonomy** with a hook plus an installer script; keep the
   policy in one file both the hook and the planner use.
3. **Write the one entry point** and put shared logic in a library so cut-only and
   ship-only wrappers cannot drift from it.
4. **Model the state**: refs + host API + artifact manifest. No state file to
   corrupt.
5. **Add the modes** and the documented exit statuses.
6. **Verify and record** — content checks plus the manifest last.
7. **Surface pending work** with a warn-only pre-push hook running `--check`, and
   a task-runner target. Warnings, never blocks.
8. **Document once** in a `RELEASING.md`-style file and point at it from
   `AGENTS.md`/`README`.
9. **Test the failure paths locally**: temporary repositories, a local bare
   remote, and a fake release host. Fault-injection crash tests are an optional
   enhancement, not a requirement for a green pipeline — but they are worth it
   once the core invariants are in place.

## Anti-patterns

- Three manual steps across two scripts, with the gate as a fourth.
- A release path with a prompt in it.
- Building artifacts from the working tree while tagging something else.
- Checking out a version in the developer's working copy during a release.
- Version numbers bumped by hand.
- Publishing that "skips if the release exists", so a partial release stays
  partial forever.
- Verification by hope: no re-read of the remote, no content checks, no manifest.
- Treating a network error as "nothing there".
- Hooks that block on bookkeeping, teaching everyone to bypass all hooks.
- Claiming a release "cannot half-ship" instead of making partial state
  observable, immutable and resumable.

## Worked example

[`EXAMPLE-dingles.md`](EXAMPLE-dingles.md) maps every phase above onto one Go
project's concrete scripts, separating what that project's tooling **currently
implements** from the lessons that came out of its incidents. Paths are real;
treat counts, commands and ordering in the historical sections as corrections, not
as current behaviour.
