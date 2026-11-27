#!/bin/sh
# agents-install.sh - one entry point for the agent-facing machine setup.
#
# Sequences the four independent steps:
#   1. agents-md-sync.sh          global instruction chunks -> ~/.agents/AGENTS.md
#   2. agents-skills-install.sh   pinned upstream skills via npx skills
#   3. agents-skills-link.sh      authored skills symlinked into ~/.agents/skills
#   4. agents-shims.sh            per-agent instruction-file symlinks
#
# Every step is also runnable on its own; this wrapper only orders them and
# keeps going so one broken step does not hide the state of the others.
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH= cd -- "$script_dir/.." && pwd)

mode=check
dry_run=0
replace=
skip_md=0
skip_skills=0
skip_link=0
skip_shims=0

usage() {
    cat <<'EOF'
Usage: agents-install.sh [options]

Applies or verifies the agent environment for this machine: global instruction
chunks, pinned upstream skills, authored-skill links, per-agent shims.

Options:
  --check            Verify everything and change nothing (default)
  --apply            Apply all steps
  --dry-run          Show what --apply would do without doing it
  --replace          Pass --replace to agents-shims.sh (move existing real
                     instruction files aside and symlink the canonical file)
  --skip-md          Skip global instruction sync
  --skip-skills      Skip upstream skill installation
  --skip-link        Skip authored-skill linking
  --skip-shims       Skip per-agent shims
  -h, --help         This help

Exit status: 0 when everything is in sync/applied, 1 when check found work or a
step failed, 2 on a validation error (bad skill frontmatter, broken markers,
missing tooling).
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --check) mode=check ;;
        --apply) mode=apply ;;
        --dry-run) dry_run=1 ;;
        --replace) replace=--replace ;;
        --skip-md) skip_md=1 ;;
        --skip-skills) skip_skills=1 ;;
        --skip-link) skip_link=1 ;;
        --skip-shims) skip_shims=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

canonical=${AGENTS_MD_FILE:-$HOME/.agents/AGENTS.md}

fail=0
validation=0

step() { printf '\n== %s\n' "$1"; }

record() { # record <status>
    case "$1" in
        0) return 0 ;;
        1) fail=1 ;;
        *) validation=1 ;;
    esac
}

run() { # run <cmd...>; captures status without tripping set -e
    status=0
    "$@" || status=$?
    return 0
}

# 1. global instruction chunks
if [ "$skip_md" -eq 0 ]; then
    step "global instructions"
    if [ ! -f "$canonical" ]; then
        if [ "$dry_run" -eq 1 ]; then
            echo "WOULD seed $canonical (chunks only)"
        elif [ "$mode" = apply ]; then
            echo "no $canonical yet: seeding it empty (chunks only)"
            echo "the previous global file is left untouched; review it before"
            echo "passing --replace to the shims step"
            run "$script_dir/agents-md-sync.sh" --seed-empty --apply
            record $status
        else
            echo "MISSING: $canonical (run with --apply to seed it)"
            fail=1
        fi
    else
        if [ "$mode" = apply ]; then
            run "$script_dir/agents-md-sync.sh" --apply
        elif [ "$dry_run" -eq 1 ]; then
            run "$script_dir/agents-md-sync.sh" --dry-run
        else
            run "$script_dir/agents-md-sync.sh" --check
        fi
        record $status
    fi
fi

# 2. pinned upstream skills
if [ "$skip_skills" -eq 0 ]; then
    step "upstream skills (manifest)"
    command -v npx > /dev/null 2>&1 || {
        echo "npx not found; install node/npm (mise) first" >&2
        validation=1
        npx_missing=1
    }
    if [ "${npx_missing:-0}" -eq 0 ]; then
        if [ "$mode" = apply ] && [ "$dry_run" -eq 0 ]; then
            run "$script_dir/agents-skills-install.sh" --apply
        elif [ "$dry_run" -eq 1 ] && [ "$mode" = apply ]; then
            run "$script_dir/agents-skills-install.sh" --apply --dry-run
        else
            run "$script_dir/agents-skills-install.sh" --check
        fi
        record $status
    fi
fi

# 3. authored skills
if [ "$skip_link" -eq 0 ]; then
    step "authored skills (repo)"
    if [ "$mode" = apply ] && [ "$dry_run" -eq 0 ]; then
        run "$script_dir/agents-skills-link.sh" --apply
    else
        run "$script_dir/agents-skills-link.sh" --check
    fi
    record $status
fi

# 4. per-agent shims
if [ "$skip_shims" -eq 0 ]; then
    step "per-agent instruction shims"
    if [ "$mode" = apply ] && [ "$dry_run" -eq 0 ]; then
        # shellcheck disable=SC2086 # replace is intentionally optional
        run "$script_dir/agents-shims.sh" --apply $replace
    else
        run "$script_dir/agents-shims.sh" --check
    fi
    record $status
fi

printf '\n'
if [ "$validation" -ne 0 ]; then
    echo "agents-install: validation error - fix the messages above" >&2
    exit 2
fi
if [ "$fail" -ne 0 ]; then
    if [ "$mode" = apply ] && [ "$dry_run" -eq 0 ]; then
        echo "agents-install: one or more steps failed" >&2
    else
        echo "agents-install: work pending; run with --apply" >&2
    fi
    exit 1
fi
echo "agents-install: ok ($mode)"
