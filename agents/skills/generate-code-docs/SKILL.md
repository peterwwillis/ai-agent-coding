---
name: generate-code-docs
description: Automatically install and run free, open-source, deterministic documentation generators (pdoc, Sphinx, TypeDoc, JSDoc, gomarkdoc) on a codebase — Python first, bonus JavaScript, TypeScript, and Go — producing API docs purely from source code, types, and docstrings, with zero AI-written prose, then wiring the generator into the repo's Makefile/hooks/AGENTS.md so docs are regenerated when code changes. Use when asked to generate or update code/API documentation, build docs from docstrings or types, keep API docs in sync with code, or document a Python, JS, TS, or Go project.
allowed-tools: Bash, Read, Glob, Grep, Edit, Write
---

# Deterministic Code Documentation Generator

Produce code documentation by running deterministic, open-source generator tools. The tools write every word of documentation content, derived from source code, type annotations, and docstrings. Your job is detection, installation, invocation, verification, and (section 4) wiring the run into the repo so it repeats on every code change. A run is only complete when the tools' output exists on disk — a finished run is one where the generator output files exist; filling gaps with human/LLM-written prose is a bug in the run, so report a tool failure instead of writing prose yourself.

Priority order when several languages are present: **Python → TypeScript → JavaScript → Go**. Run a generator for every detected language, in that order — mixed repos get docs for each.

## 1. Detect Languages

Scan the repository root (not deep subdirectories) for markers:

| Language | Markers |
| --- | --- |
| Python | `pyproject.toml`, `setup.py`, `setup.cfg`, `requirements.txt`, or top-level `*.py` |
| TypeScript | `tsconfig.json` |
| JavaScript | `package.json` (without a `tsconfig.json` — TS wins; only doc JS-only projects with JSDoc) |
| Go | `go.mod` |

A language toolchain being installed is **not** a marker — a machine with `go`/`node` on PATH does not mean the repo has Go/JS to document. Markers only.

Completion criterion: the set of present languages is explicitly determined (including "none of the above") before any tool runs. If none match, say so and stop — there is nothing deterministic to run.

## 1b. Preflight: learn how this repo runs its code

Generators import your code, so before invoking one, answer from the repo's own files (never guess):

1. **Source layout** — classic package (`pkg/__init__.py`, `src/<name>/`), or a non-package tree of modules (`scripts/`, `tools/`, `bin/`)? List every module: `find <srcdir> -name '*.py' -not -path '*__pycache__*'`.
2. **How imports resolve** — read `tests/conftest.py`, a Makefile, or the script headers. Scripts-tree repos typically add their own directory to `sys.path` and use flat sibling imports (`from advisor.context import ...`, `from retirement_projection import ...`), which only work when those directories are on `PYTHONPATH`.
3. **Required environment** — repos that declare paths in an env file (`env.sh`, `.envrc`, `env.example`) or `raise SystemExit("... is not set ...")` at import time need it sourced before the generator runs.
4. **Existing doc/automation surface** — `grep -n "docs" Makefile`, `.pre-commit-config.yaml`, `hooks/`, `.github/workflows/`, `justfile`, `package.json` scripts, and the agent-facing files (`AGENTS.md`, `CLAUDE.md`, `CONTRIBUTING.md`) that section 4 must update.

Completion criterion: you know the exact import target strings, the `PYTHONPATH`/env setup, and the repo's automation idiom, all quoted from files you read.

## 2. Install and Run the Tools

Run one sub-section per detected language. Prefer ephemeral runners (`uvx`, `npx --yes`) that leave the project untouched; fall back to local installs only when ephemeral execution fails. If an install fails for a missing toolchain or network, record the error and fall back; if every fallback fails, report the failure — no prose substitution.

Always capture the generator's console output to a log file and read it afterwards — a bare pipeline truncates the traceback that tells you which module failed:

```bash
mkdir -p ~/.cache/tmp   # not /tmp: some sandboxes forbid writes there
LOG=$(mktemp ~/.cache/tmp/<tool>-run-XXXXXX.log)
<runner> <tool> ... > "$LOG" 2>&1; echo "exit=$?"
```

### Python (default: `pdoc`; Sphinx only if already configured)

Output: `docs/api/python/` (static HTML).

1. Choose the import target for the layout found in 1b:
   - **Package repo**: the package name (`pdoc -o docs/api/python mypkg`).
   - **Scripts tree with no top-level package**: enumerate modules. Pass package names for directories with `__init__.py`, `pkg.submod` for submodules the package does not import itself, and file paths for loose top-level modules (`scripts/thing.py` — pdoc derives the module name from the filename).
2. Run pdoc via the first working runner (`pip` into managed Pythons fails as externally-managed — PEP 668 — so bare `pip install` is a fallback only for unmanaged interpreters; never use `--break-system-packages`):
   - `uvx pdoc -o docs/api/python <targets>...` (isolated, zero project footprint)
   - Project venv: `.venv/bin/pip install pdoc && .venv/bin/pdoc -o docs/api/python <targets>...`. If `.venv/` does not exist, create it (`python3 -m venv .venv`) and say so in the report.
   - `pip install pdoc && pdoc -o docs/api/python <targets>...` (only when the interpreter accepts it)
   - `pipx run pdoc -o docs/api/python <targets>...`
3. If pdoc fails on unmet imports, install the project's dependencies into the same venv first: `pip install -e .` when the project is installable; otherwise `pip install -r requirements.txt` **plus** whatever the source imports (grep the tree — `pyyaml`, `markdown`, … are easy to miss because `requirements.txt` is often stale). If that fails, report the error.
4. For a scripts tree, put every module directory on the path and source the env file:

   ```bash
   PP="scripts"
   for d in scripts/*/; do case "$d" in *__pycache__*) continue;; esac
       [ -f "$d/__init__.py" ] || PP="$PP:${d%/}"; done
   set -a; . ./env.sh; set +a; export <ROOT_VAR>="$PWD"

   PYTHONPATH="$PP" .venv/bin/pdoc -o docs/api/python \
     pkgA pkgA.sub_one pkgA.sub_two pkgB pkgC scripts/top_level.py scripts/pkg_c/tool.py
   ```

5. **Sphinx alternative — only when `docs/conf.py` already exists** (never scaffold a new Sphinx project; that is a prose-adjacent setup decision): install `sphinx` the same way, then, with `<conf_dir>` = directory containing `conf.py` and `<package_dir>` = the package source directory:
   - `sphinx-apidoc -f -o <conf_dir>/api <package_dir>`
   - `sphinx-build -b html <conf_dir> docs/api/python`

Completion criterion: `docs/api/python/` contains at least one non-empty `.html` file **and** every module named in 1b has a page (see 3.2).

### TypeScript (`TypeDoc`)

Output: `docs/api/typescript/` (static HTML).

1. Find the entry point, in order: existing `typedoc.json` / `typedoc.config.js` / a `typedoc` key in `package.json` → `package.json` `types` or `main` field → `src/index.ts`.
2. If no config exists, write a minimal `typedoc.json` in the repo root (config-file entry points hold stable across TypeDoc versions):
   ```json
   {
     "$schema": "https://typedoc.org/schema.json",
     "entryPoints": ["<entry_point>"],
     "out": "docs/api/typescript",
     "excludePrivate": true,
     "excludeInternal": true
   }
   ```
3. Run: `npx --yes typedoc` (reads `typedoc.json`). If npx cannot fetch it, fall back to `npm install --save-dev typedoc && npx typedoc`.

Completion criterion: `docs/api/typescript/` contains at least one non-empty `.html` file.

### JavaScript (`JSDoc` — plain JS without `tsconfig.json`)

Output: `docs/api/javascript/` (static HTML).

1. Source directory: `package.json` `main`, else `src/`, else the repo root.
2. If an existing JSDoc config is present (`jsdoc.json`, `.jsdoc.json`, `conf.js` with `.exports`), run `npx --yes jsdoc -c <config> -d docs/api/javascript`; otherwise `npx --yes jsdoc -r <source_dir> -d docs/api/javascript`. If npx cannot fetch it, fall back to `npm install --save-dev jsdoc && npx jsdoc ...`.

Completion criterion: `docs/api/javascript/` contains at least one non-empty `.html` file.

### Go (`gomarkdoc`, with `go doc` fallback)

Output: `docs/api/go.md` (Markdown).

1. Install: `go install github.com/princjef/gomarkdoc/cmd/gomarkdoc@latest` (binary lands in `$(go env GOPATH)/bin`; add it to PATH for the invocation, e.g. `PATH="$PATH:$(go env GOPATH)/bin" gomarkdoc ...`).
2. Run:
   - Single module, one package: `gomarkdoc --output docs/api/go.md .`
   - Multiple packages: `gomarkdoc ./... > docs/api/go.md` (stdout redirection concatenates all packages deterministically; `--output` needs a per-package template such as `'{{.Dir}}/README.md'` — only use per-package output if the user asks for it).
   - Optionally exclude test-data dirs: add `--exclude-dirs ./testdata/...`.
3. Fallback (no network / install fails — `go doc` ships with the toolchain):
   ```bash
   go list ./... | while read -r pkg; do echo "## $pkg"; go doc -all "$pkg"; done > docs/api/go.txt
   ```

Completion criterion: `docs/api/go.md` (or `go.txt`) exists, is non-empty, and lists each documented package.

## 3. Verify and Report

1. **Exit code, not vibes.** pdoc exits non-zero and writes *nothing* on an import error, so `exit=0` is the first gate.
2. **Coverage.** Page existence is not coverage — pdoc only documents what you name, plus whatever the package's `__init__.py` already imports. Count both sides and name the gaps:

   ```bash
   find docs/api/python -name '*.html' | sed 's|docs/api/python/||;s|\.html$||' | sort   # pages
   find <srcdir> -name '*.py' -not -path '*__pycache__*' | wc -l                           # modules
   ```

   Extra pages are package/namespace indexes (`pkg.html`) and `index.html`; missing pages are modules you forgot to name. Add them and re-run until every module has a page.
3. **Emptiness.** `find docs/api/<lang> -name '*.html' -empty | wc -l` must be 0. A missing or empty output means the run failed for that language — report it as such, never patch it with prose.
4. Scan each captured log for `ERROR` and `WARNING` lines; include the counts and one example line each in the report. Warnings alone do not fail the run.
5. Report to the user: the languages detected, the exact commands executed (**including `PYTHONPATH` and env sourcing** — that is what makes the run reproducible), the tool versions (`<tool> --version`), the output paths and total size, and the coverage figure (N modules → N pages). If you created a venv for the tools, include the pinned spec line for reproduction (`.venv/bin/pip freeze | grep -i <tool>` → `pdoc==16.0.0`).
6. Output path is always `docs/api/<lang>/`. If the repo's own rules declare generated artifacts belong elsewhere (e.g. a gitignored `_build/`), raise it in the report as a conflict for the user to settle — do not silently relocate, and do not commit a relocation.
7. Do not edit `.gitignore` or commit anything unprompted. If the output paths are not tracked, include a ready-to-paste `.gitignore` line in your report and let the user decide.

## 4. Make It Repeatable

Generated docs rot the moment they are a one-off. Once the run is green, wire it in — **in the repo's existing idiom, and showing the diff before anything is committed.** If the user's project rules (AGENTS.md/CLAUDE.md/CONTRIBUTING.md) constrain how work is done, those rules win over this section; follow them and say which rule shaped the change.

1. **Re-detect the idiom** (from 1b) — Makefile target, npm script, `justfile` recipe, `Taskfile`, `go generate`. Extend it; do not add a parallel build system.
2. **Add one canonical command** that reproduces exactly the green run: pinned runner, env sourcing, `PYTHONPATH`, target list, output path, log capture. It must be idempotent — clear the output dir first (`rm -rf docs/api/<lang>`) so a renamed module cannot leave a stale page behind, and re-running on unchanged source produces no diff (`git status --porcelain docs/api` clean the second time; report if the generator churns and say so).
3. **Tell the agents.** Add a short rule to `AGENTS.md` / `CLAUDE.md` / `CONTRIBUTING.md` naming the canonical command and when to run it: after changing code under `<src dirs>`, run it and keep the docstrings (the content) current — never hand-edit generated HTML. One or two lines, in the file's own voice, next to the existing build/commit rules.
4. **Add the trigger** the repo actually has:
   - pre-commit hook (`hooks/pre-commit`, `.pre-commit-config.yaml`): regenerate on staged source changes and re-stage the output;
   - else a CI job/step gated on source paths that fails when `docs/api` is stale (`<canonical command> && git diff --exit-code docs/api`);
   - else the Makefile/aggregate target the repo already runs before committing.
5. **Handle the docs index.** If the repo has a docs index or link checker for `docs/` (e.g. `make docs-index`), run it and mention the result; generated `docs/api/` output is usually excluded from those indexes — say which you did.
6. **Report the wiring**: files touched, the exact target name/command, how to disable it, and the track-vs-gitignore decision still open to the user (generated HTML is bulky — ~9 MB for 30-odd modules — so committing it is a real choice about churn versus offline availability).

## Gotchas

Flat reference of known failure modes — consulted while debugging, not in the happy path:

- **PEP 668** — bare `pip install` fails on managed Pythons (`externally-managed-environment`); use the venv or `uvx` runner above. Never `--break-system-packages`.
- **`pdoc` vs `pdoc3`** — different, incompatible forks. Install `pdoc` specifically; `pdoc3` accepts different flags and produces different output. pdoc 16 CLI: `pdoc -o DIR <module|path>...`; `--docformat` defaults to `restructuredtext`.
- **pdoc needs importable code** — a module whose imports are unmet is dropped or error'd, so install project deps into the same venv first.
- **`pip install -e .` does nothing in non-package repos** — poetry `package-mode = false` (or no build sources) means there is nothing to install. Install `requirements.txt` *and* the missing imports by hand; requirements files are routinely incomplete.
- **Scripts-tree flat imports break pdoc** — `from retirement_projection import ...` inside `scripts/retirement/` resolves only when that directory is on `PYTHONPATH`. Symptom chain: `ModuleNotFoundError: No module named 'retirement_projection'` → `RuntimeError: Error importing retirement.retirement_guardrails` → pdoc exit 1 with no output written. Fix: `PYTHONPATH="scripts:scripts/<each subdir without __init__.py>"`.
- **Import-time `SystemExit` kills the whole run** — env-guarded modules (`raise SystemExit("ERROR: %s is not set - run 'source env.sh' first")`) abort pdoc at import; the traceback's deepest frame is the guard's own line. Source the repo env file and export the root variable before invoking any generator.
- **pdoc only documents what you name** — a package whose `__init__.py` says `__all__ = ["strict", "facts"]` yields 2 pages out of 7 submodules, silently, with exit 0. Always run the coverage cross-check in 3.2.
- **Mixed package/namespace trees confuse the module name** — `scripts/core` may be a real package while `scripts/` itself has no `__init__.py`; both import fine (PEP 420 namespace packages), so pass package names where `__init__.py` exists and file paths for loose scripts rather than trying to document the parent directory.
- **`python -m venv` self-ignores** — venv writes `.venv/.gitignore` containing `*`, so `git check-ignore -v .venv` reports "not ignored" while `git status` stays clean. Do not "fix" `.gitignore` for it.
- **Sandboxes can forbid `/tmp`** — write logs to `$TMPDIR` (when it is inside `$HOME`) or `~/.cache/tmp/` instead of `/tmp`, or the whole command is blocked before the generator starts.
- **TypeDoc entry points** — positional CLI entry points have shifted between TypeDoc versions; the `typedoc.json` `entryPoints` field is the stable path (already section 2's approach).
- **TypeDoc path aliases** — resolved only via `tsconfig.json`, auto-detected at the repo root; add a `"tsconfig"` key to `typedoc.json` only when the config lives elsewhere.
- **JSDoc recursion** — without `-r`, only top-level files are documented.
- **gomarkdoc PATH** — `go install` puts the binary in `$(go env GOPATH)/bin`, usually not on PATH (`go env GOPATH` to find it).
- **gomarkdoc multi-package output** — `--output`/`-o` with `./...` and no `{{...}}` template writes every package to one same path, overwriting; per-package files need a `{{.Dir}}`-style template, one concatenated file needs stdout redirection.
- **Sphinx toctree** — `sphinx-apidoc` generates the .rst files but never adds the `api` entry to the master toctree; add it to `<conf_dir>/index.rst` if missing (a config edit, not prose).
- **Sphinx autodoc import failures** — `WARNING ... failed to import` means the package cannot be imported as `conf.py` resolves paths (fixed by `sys.path.insert` in that project's `conf.py`); report it rather than silently modifying `conf.py`.
