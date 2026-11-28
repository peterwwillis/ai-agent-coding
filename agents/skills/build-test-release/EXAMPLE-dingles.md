# Worked example: dingles

A reference implementation of every phase in [`SKILL.md`](SKILL.md), in one Go
project (`dingles`, a CLI issue tracker) hosted on Codeberg/Forgejo, built with
`make`, gated in a pinned container image, released with a 1Password-held API
token. Copy the *shapes*; the products are interchangeable.

> **Status of this document.** The code excerpts below record the pipeline as it
> was when each lesson was learned; several of them are exactly what was later
> fixed, and they are kept as evidence, not as instructions. The current
> implementation is `RELEASING.md` plus the scripts named in *Files*. Where an
> excerpt contradicts the current code, the prose says so explicitly.

## Files

Current layout (pipeline plus its proof):

```
Makefile                          # entry points; `build` runs the gate
scripts/gate.sh                   # the gate: fmt, vet, 3 test layers, build (pinned image)
scripts/docker/test.Dockerfile    # pinned image (digest + pinned packages)
scripts/docker-run                # one container entry point (copy tree, mount read-only)
scripts/docker-test[-git]         # one test layer each, on top of docker-run
scripts/test-skip-allowlist.txt   # reviewed skips; empty today
tools/testjson/                   # go test -json reader: fails on unexpected skips/empty layers
scripts/publish.sh                # the one command: audit -> candidate -> gate -> refs -> assets
scripts/lib/publish-common.sh     # shared logic (semver, tri-state API, manifest helpers, cut)
scripts/lib/commit-policy.sh      # the one commit policy (hook + planner)
scripts/build-dist.sh             # six-target cross build (in the pinned image)
scripts/hooks/commit-msg          # rejects subjects the tooling cannot classify
scripts/hooks/pre-push            # warn-only: unpublished commits
scripts/install-hooks.sh          # git config core.hooksPath scripts/hooks
scripts/bump.sh                   # thin front-end: cut a version, do not publish
scripts/release.sh                # thin front-end: exec publish.sh --only "$1"
integration/release_scripts_test.go  # fake forge: end-to-end, tri-state, convergence
integration/release_faults_test.go   # crash/resume, truncation, bad baselines
integration/commit_policy_test.go    # hook/planner parity table
```

## Phase map

| Phase | dingles implementation |
|---|---|
| **audit** | `audit_git`, `audit_tags`, `audit_candidates`, `audit_baseline_tags`, `audit_forge` in `scripts/publish.sh` |
| **candidate** | `pr_cut_release` (changelog section, `chore: release vX.Y.Z`, annotated tag) — local only |
| **gate + artifacts** | `scripts/gate.sh` and `scripts/build-dist.sh` in a `git worktree` of the candidate; then `write_manifest` |
| **refs** | `push_refs`: `git push --atomic`, then both refs re-read and compared |
| **release object** | `reconcile_release`: create only on `PR_STATE=absent`, patch and **fail** otherwise |
| **assets + verify** | `upload_assets`, `verify_remote_assets`, manifest uploaded last |

## Gate — `make build` → `scripts/gate.sh`

```make
build:
	@VERSION="$(VERSION)" scripts/gate.sh
```

The gate runs, all inside `scripts/docker/test.Dockerfile`
(`golang:1.24-alpine@sha256:8bee1901…` with `bash`, `git`, `python3`, `zip`
pinned):

1. `gofmt` over every `.go` file;
2. `go vet ./...` (required, always);
3. unit, integration and e2e tests, each as `go test -json | go run ./tools/testjson`;
4. `go build -trimpath -ldflags "-X main.version=$VERSION"`.

**Lesson, now encoded:** the old gate was `build: test` with
`VERSION := $(shell git describe …)` and test wrappers that pulled a mutable
`golang:1.24-alpine` and ran `apk add git` per run. A missing binary made a test
skip itself, and the run still exited 0. `tools/testjson` now fails on any skip
not in `scripts/test-skip-allowlist.txt`, and on a layer with no test events; a
missing image is a hard failure with setup instructions, never a host-toolchain
fallback. Current run: 417 unit, 63 integration, 204 e2e, zero skips.

**Second lesson:** `scripts/docker-test-git` used to `docker run -v "$PWD":/src`
and then `rm -rf .git` inside the container to make a fresh repo — live VCS
metadata, one bad path from destroying work. The host now copies the tree with
`tar --exclude=./.git` into a temp dir and mounts *that* read-only.

## Classify — `scripts/lib/commit-policy.sh`

```sh
cp_classify() {            # prints major|minor|patch|skip|unknown
	subject=$1
	cp_is_skipped_subject "$subject" && { printf 'skip'; return 0; }
	[[ "$subject" =~ ^([A-Za-z]+)(\([^\)]+\))?(!)?:\ .+$ ]] || { printf 'unknown'; return 0; }
	type="${BASH_REMATCH[1]}"; bang="${BASH_REMATCH[3]}"
	case "$type" in
		feat)  [ -n "$bang" ] && printf 'major' || printf 'minor' ; return 0 ;;
		fix)   [ -n "$bang" ] && printf 'major' || printf 'patch' ; return 0 ;;
		docs|chore|refactor|test|ci|build|perf|style|revert)
		       [ -n "$bang" ] && printf 'major' || printf 'patch' ; return 0 ;;
	esac
	printf 'unknown'
}
```

The hook and the planner `source` the same file: an accepted commit and a
classifiable commit are the same thing by construction.

**Correction to the earlier snapshot:** the old `pr_classify` honoured `!` for
`feat`/`fix` only and always returned patch for the other types, while the hook
accepted `docs!: …` as a major. The conformance table
(`integration/commit_policy_test.go`) runs every case through the hook *as a
command* and through `cp_classify`, so the two can no longer disagree. Scopes must
be non-empty; the release-commit form is matched exactly (`chore: release
notes for v2.5.0` is a patch, not a skip).

**Why it exists:** the old `bump.sh` counted commits since `git describe` and, on
an unclassifiable subject, **asked the human to choose a bump type**. That prompt
is why the release could not run unattended.

## Cut — `pr_cut_release`, candidate first

```sh
pr_cut_release() {                     # prints the version on stdout
	last="$(pr_highest_tag)"       # highest stable tag merged into origin/main
	range="${last:+$last..}HEAD"
	bump="$(pr_bump_of "$range")"  # major > minor > patch, unknown is fatal
	version="$(pr_next_version "${last:-v0.0.0}" "$bump")"
	pr_plan_section "$version" "$range"   # inserted under "# Changelog"
	git add CHANGELOG.md
	git commit -q -m "chore: release $version"
	git tag -a "$version" -m "Release $version"
	printf '%s\n' "$version"
}
```

Nothing is pushed here. `do_publish` then materialises that commit in a worktree,
gates and builds it, and only then calls `push_refs`.

**Corrections to the earlier snapshot:** the baseline is no longer "semver sort
over all local tags" but "highest stable tag **reachable from `origin/main`**,
compared component-wise" — a local-only `v99.0.0`, a tag on a side branch or a
malformed `v2.6` cannot pick the next version, and each is reported. And push is
no longer `git push main refs/tags/$version` in the same breath as the cut:

```sh
git push --atomic origin main "refs/tags/$version"    # then re-read both refs
```

`--atomic` is a capability, not a promise: if the server refuses it, the script
re-reads the remote and reports exactly which ref changed instead of falling back
to two pushes.

**Why the baseline matters:** this repo once had `chore: release v2.1.0` …
`v2.4.0` commits with **no tags at all**, so an ancestry walk (`git describe`)
reported `v2.0.1` and proposed `v2.0.2`.

## Build — `build-dist.sh`, then the manifest

```sh
scripts/build-dist.sh v2.5.0 dist/v2.5.0
# 6 archives + 6 archive checksums, each archive holding the binary and its own
# sha256 -> 12 assets. The expected manifest is the 13th.
```

`CGO_ENABLED=0`, `-trimpath`, `-ldflags "-s -w -X main.version=$ver"`, built
inside the pinned image. `write_manifest` then records version, commit, gate,
toolchain image id and every asset's name/size/sha256 **before the first upload**.
The manifest is deterministic (no timestamp) and does not contain its own hash.

Staging is `dist/vX.Y.Z/` and survives a rerun: staged bytes that verify against
the manifest are reused; if staging is gone and the remote already has assets the
run fails rather than rebuilding something that "looks equivalent".

**Correction:** the earlier text said "12 assets" and kept the manifest only under
`dist/manifests/`. There are 13, and the **published** `dingles-manifest.json` is
the durable completion record; the local copy is a diagnostic.

## Ship — three-state, create only on absence

```sh
pr_release_state "$version"       # sets PR_STATE=present|absent|unknown
case "$PR_STATE" in
	present) PATCH notes; a failure is fatal ;;
	absent)  POST /releases ;;
	*)       pr_die "cannot determine release state: $PR_STATE_REASON" ;;
esac
```

`present` requires a validated shape (integer `id`, `assets` array, each asset with
a name and integer size). Only a handled 404 is `absent`. A transport error, auth
failure, other status or unparseable body is `unknown`, and `unknown` stops the run.

The token is resolved once, before any build, and written to a `0600` curl config
passed with `--config`; the value never appears in argv, env, logs or errors, and
tracing is disabled while it is in scope. `.env` is parsed as `KEY=VALUE` data,
never executed.

**Correction:** the earlier snippet showed `id=$(pr_release_id …)` returning empty
on 404 and a `grep -qx` asset check. Both were replaced: the state travels with the
parsed release (a command substitution is a subshell, so the old helpers silently
lost the JSON), and `grep -q` inside a `set -o pipefail` pipeline reports failure
when it *does* match — an uploaded asset looked missing until `pr_list_contains`
replaced it.

## Verify — the remote must agree, by content

```sh
for name in $(manifest_names "$version"); do
	download "$name"; [ "$(sha256 "$name")" = "$(manifest_sha "$name")" ] || drift
done
[ -z "$(unexpected_remote_assets)" ] || drift
upload manifest last                            # then re-read and hash it too
```

Every expected asset — including one skipped because it already existed — is
downloaded and hashed; each `.sha256` must name its archive and match its bytes;
unexpected assets are reported. Nothing is ever overwritten or deleted.

**Correction:** the earlier "verify" only compared names (`comm -23`). That is the
bug the manifest exists for: zip A uploaded, crash before its checksum, retry builds
zip B, skips A by name, uploads checksum B — name-only verification passes and the
published checksum is a lie. `TestPublishShRecoversFromLostUploadResponse` and
`TestPublishShAssetMismatchStops` pin the fix.

## Cheap checks first

```
audit_git          clean tree, not behind origin                    (refuses)
audit_tags         release commits have tags on origin, changelog    (refuses / --repair)
audit_candidates   local-only release tags are resumable candidates  (resumes)
audit_baseline_tags tags off the main line                          (refuses)
audit_forge        per-tag release state; absent -> back-fill,
                   incomplete -> complete, unknown -> stop          (refuses)
token              one 1Password prompt, early                       (refuses)
cut                changelog + release commit + tag (local)
worktree           gate (`make build`) + build-dist, HEAD asserted   (refuses)
manifest           expected artifacts before any upload
push_refs          --atomic, then both refs re-read and compared     (refuses)
reconcile_release  create on absent, patch on present                (fails loudly)
upload/verify      content-verify everything, manifest last
```

Typical full run: ~90 s warm gate, ~5 min cold (the six cross-builds now run in the
pinned image). Re-run on a released tree: `Nothing to publish`, exit 0.

## Modes

| Command | Use |
|---|---|
| `scripts/publish.sh` | the only thing a human needs to remember |
| `--plan` | ordered plan; exit 2 when part of it is unknown |
| `--check` | 0 synced, 1 pending/drift, 2 unknown (pre-push hook, CI) |
| `--repair` | create/push missing tags, complete missing releases |
| `--only vX.Y.Z` | ship one already-cut version; refuses a non-release tag |
| `--no-publish` | cut, gate, push refs; stop before the host |
| `scripts/bump.sh` | cut only, for the deliberate stop-halfway case |

`PUBLISH_FLOOR` (default `v2.1.0`) tells the audit how far back to look; older
drift is reported, not acted on. The pre-push hook runs `--check --no-fetch` and
never blocks, including on exit 2.

## Incident → mechanism

| What actually happened here | What now makes it detectable/prevented |
|---|---|
| `chore: release v2.1.0`…`v2.4.0` commits with no tags; unnoticed for a month | `audit_tags` checks tags on origin; refs pushed atomically and re-read |
| `bump.sh` derived the next version from `git describe` → proposed `v2.0.2` | baseline = highest stable tag on the published line, component-wise |
| A tag on a side branch / a local-only tag could have chosen the next version | `audit_baseline_tags`; candidates are distinguished from noise |
| `docs!:` passed the hook but shipped as a patch | one shared policy + conformance suite |
| `tok=$(op item get …)` under `set -e` → silent exit 0, nothing published | `pr_token_init` preflight with an actionable error before any build |
| Re-running a half-finished release failed on "release already exists" | create-or-reuse plus completion of releases with missing assets |
| A release page was silently short an asset | content verification of the complete set, including skipped assets |
| An uploaded asset looked missing while the pipeline failed | `pr_list_contains` instead of `grep -q` in a `pipefail` pipeline |
| A rename/parse failure could read as "no release" | tri-state queries; only confirmed absence creates |
| Notes update failed with a warning and a success message | a failed PATCH is a failing run |
| `scripts/release.sh v2.1.0` behaved erratically | bash re-read a script file that the script itself checked out; the publisher no longer checks out versions in the working copy at all (worktrees), so the file cannot change under it |
| `-v "$PWD"` then `rm -rf .git` in the e2e container | host-side `tar --exclude=./.git` copy, mounted read-only |
| "main is ahead of origin" refused a flow about to push anyway | `pr_require_not_behind` (behind = refuse; ahead = allowed in publish) |
| A gate that self-skipped when a binary was missing | pinned image, `go test -json`, skip allowlist, empty-layer failure |

## Wiring checklist, as done here

1. Gate = `make build` → `scripts/gate.sh`; pinned image; skips fail.
2. `scripts/hooks/commit-msg` + `pre-push`, installed by
   `scripts/install-hooks.sh` (`core.hooksPath`); `make hooks`, and `AGENTS.md`
   tells a fresh agent.
3. One entry point with shared logic; `bump.sh`/`release.sh` are front-ends.
4. State = git refs + Forgejo API + published manifest. No state file.
5. Modes wired to `--plan/--check/--repair/--only/--no-publish` with the 0/1/2
   contract, plus `make release-plan` / `release-check`.
6. Verify by content + publish the manifest last.
7. `RELEASING.md` is the single source of truth; `AGENTS.md` and `README.md`
   point at it in one sentence each.
8. Pre-push hook warns but never blocks.

## Deliberate non-goals

- **CI is not the release mechanism.** The repo has a Woodpecker pipeline for
  builds/tests on tag pushes and manual triggers; the documented release is local.
  If CI ever publishes, it should call the same scripts (thin wrapper), not
  reimplement them — and it is not verified against them today.
- **No version bump by hand.** A disagreement between `publish.sh` and the
  changelog is drift to repair, not a number to edit.
- **No auto-repair by default.** `--repair` is explicit.
- **No signing/provenance yet.** Checksums detect corruption; they do not
  authenticate the publisher.
