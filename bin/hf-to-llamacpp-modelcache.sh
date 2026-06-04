#!/usr/bin/env bash
# hf-to-llamacpp-modelcache.sh
#
# Creates hardlinks in the llama.cpp cache directory pointing at GGUF
# files found in the HuggingFace cache (~/.cache/huggingface/), so that
# llama-server (or llama-swap-config-gen.py) can discover them.
#
# Scans two locations inside the HF cache:
#   hub/models--<org>--<model>/snapshots/<commit>/*.gguf   (standard HF Hub)
#   models/<org>/<model>/*.gguf                             (hfdownloader copies)
#
# Duplicate detection across all search paths is done via content
# fingerprint (file-size + sha256 of first 64 KiB) to avoid linking
# the same model data more than once.
#
# Usage:
#   hf-to-llamacpp-modelcache.sh [OPTIONS]
#
# Options:
#   -c, --hf-cache-dir DIR  HuggingFace cache root (default: ~/.cache/huggingface,
#                            or $HF_CACHE if set)
#   -d, --dest-dir DIR      Destination directory for hardlinks
#                            (default: platform llama.cpp cache dir, or
#                             $LLAMA_CACHE if set)
#   -f, --force             Overwrite existing hardlinks
#   -S, --sudo              Use sudo to create links
#   -n, --dry-run           Print actions without making changes
#   -v, --verbose           Show extra detail
#   -h, --help              Show this help

set -euo pipefail

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
die()  { echo "ERROR: $*" >&2; exit 1; }
info() { echo "INFO:  $*"; }
dbg()  { [[ "${VERBOSE:-0}" == "1" ]] && echo "DEBUG: $*" || true; }

usage() {
    sed -E -n '/^# Usage:/,/^[^#]/{ /^[^#]/d; s/^# \{0,3\}//; p }' "$0"
    exit 0
}

# ---------------------------------------------------------------------------
# Platform-aware default llama.cpp cache directory
# ---------------------------------------------------------------------------
default_llama_cache_dir() {
    if [[ -n "${LLAMA_CACHE:-}" ]]; then
        echo "${LLAMA_CACHE%/}/"
        return
    fi
    local os
    os="$(uname -s)"
    case "$os" in
        Linux|*BSD|AIX)
            local base="${XDG_CACHE_HOME:-${HOME}/.cache}"
            echo "${base%/}/llama.cpp/"
            ;;
        Darwin)
            echo "${HOME}/Library/Caches/llama.cpp/"
            ;;
        *)
            echo "${HOME}/.cache/llama.cpp/"
            ;;
    esac
}

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
HF_CACHE="${HF_CACHE:-${HOME}/.cache/huggingface}"
DEST_DIR=""
SUDO=""
FORCE=0
DRY_RUN=0
VERBOSE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        -c|--hf-cache-dir) HF_CACHE="$2";  shift 2 ;;
        -d|--dest-dir)     DEST_DIR="$2";  shift 2 ;;
        -f|--force)        FORCE=1;        shift   ;;
        -S|--sudo)         SUDO=sudo;      shift   ;;
        -n|--dry-run)      DRY_RUN=1;      shift   ;;
        -v|--verbose)      VERBOSE=1;      shift   ;;
        -h|--help)         usage ;;
        *) die "Unknown option: $1" ;;
    esac
done

if [[ -z "$DEST_DIR" ]]; then
    DEST_DIR="$(default_llama_cache_dir)"
fi

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
[[ -d "$HF_CACHE" ]] || die "HuggingFace cache directory not found: $HF_CACHE"

command -v python3 &>/dev/null || \
    command -v python  &>/dev/null || \
    die "python3 (or python) is required for content fingerprinting"

PYTHON=$(command -v python3 2>/dev/null || command -v python)

# ---------------------------------------------------------------------------
# Create destination directory
# ---------------------------------------------------------------------------
if [[ "$DRY_RUN" -eq 0 ]]; then
    mkdir -p "$DEST_DIR"
fi

HF_CACHE="$(cd "$HF_CACHE" && pwd)"
info "HF cache dir       : $HF_CACHE"
info "Destination dir    : $DEST_DIR"
[[ "$DRY_RUN" -eq 1 ]] && info "(dry-run mode – no changes will be made)"
echo ""

# ---------------------------------------------------------------------------
# Find all .gguf files in the HF cache, deduplicate by content, and
# build hardlinks in the destination directory.
#
# Inline Python is used for:
#   - parsing the HF cache dir name for org/model
#   - computing the content-fingerprint (size + sha256 of first 64 KiB)
#   - deduplication and name-collision handling
#   - printing structured output that the shell part acts on
# ---------------------------------------------------------------------------

$PYTHON - "$HF_CACHE" "$DEST_DIR" "$FORCE" "$DRY_RUN" "$SUDO" "$VERBOSE" <<'PYEOF'
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def content_key(path: Path, chunk_size: int = 65536) -> str:
    """Return 'size:hexsha256_of_first_chunk' as a fast dedup fingerprint."""
    st = path.stat()
    size = st.st_size
    h = hashlib.sha256()
    with path.open("rb") as f:
        buf = f.read(chunk_size)
        if buf:
            h.update(buf)
    return f"{size}:{h.hexdigest()}"


def parse_hub_dirname(dirname: str):
    """Parse 'models--org--model' -> (org, model)."""
    # dirname looks like: models--ggml-org--gpt-oss-20b-GGUF
    parts = dirname.split("--", 2)
    if len(parts) >= 3 and parts[0] == "models":
        return parts[1], parts[2]
    return None, None


def sanitize(s: str) -> str:
    """Replace characters that are problematic in filenames."""
    return re.sub(r"[^\w.-]", "_", s)


def main():
    hf_cache = Path(sys.argv[1])
    dest_dir = Path(sys.argv[2])
    force = int(sys.argv[3])
    dry_run = int(sys.argv[4])
    sudo_cmd = sys.argv[5].strip()
    verbose = int(sys.argv[6])

    hf_cache_root = hf_cache.resolve()

    # Collect all .gguf files -------------------------------------------------
    # We scan both hub/ and models/ recursively.
    candidates: list[tuple[Path, str, str, str]] = []
    # (real_path, org, model, file_stem)

    hub_dir = hf_cache_root / "hub"
    if hub_dir.is_dir():
        # Walk hub/models--*/snapshots/*/*.gguf
        for model_dir in sorted(hub_dir.iterdir()):
            if not model_dir.is_dir() or not model_dir.name.startswith("models--"):
                continue
            org, model_name = parse_hub_dirname(model_dir.name)
            if org is None:
                continue
            snapshots_dir = model_dir / "snapshots"
            if not snapshots_dir.is_dir():
                continue
            for commit_dir in sorted(snapshots_dir.iterdir()):
                if not commit_dir.is_dir():
                    continue
                for f in sorted(commit_dir.iterdir()):
                    if f.suffix.lower() == ".gguf" and (f.is_file() or f.is_symlink()):
                        real = f.resolve()
                        if real.is_file():
                            candidates.append((real, org, model_name, f.stem))

    models_dir = hf_cache_root / "models"
    if models_dir.is_dir():
        for f in sorted(models_dir.rglob("*.gguf")):
            if not f.is_file():
                continue
            real = f.resolve()
            if not real.is_file():
                continue
            # Extract org/model from relative path under models/
            # Expect: models/<org>/<model>/<filename>
            rel = f.relative_to(models_dir)
            parts = rel.parts
            org = sanitize(parts[0]) if len(parts) > 0 else "unknown"
            model_name = sanitize(parts[1]) if len(parts) > 1 else parts[0]
            candidates.append((real, org, model_name, f.stem))

    # Also scan the root of HF cache for any loose .gguf files
    for f in sorted(hf_cache_root.glob("*.gguf")):
        if f.is_file():
            real = f.resolve()
            if real.is_file():
                candidates.append((real, "hf", "root", f.stem))

    if not candidates:
        print("INFO:  No .gguf files found under the HF cache.", file=sys.stderr)
        return 0

    if verbose:
        print(f"DEBUG: Found {len(candidates)} .gguf candidate(s)", file=sys.stderr)

    # Deduplicate by content key ---------------------------------------------
    seen_content: dict[str, Path] = {}       # content_key -> first real_path
    deduped: list[tuple[Path, str, str, str]] = []
    dup_count = 0
    for real, org, model_name, stem in candidates:
        ck = content_key(real)
        if ck in seen_content:
            if verbose:
                print(f"DEBUG:   duplicate content (skipping): {real}", file=sys.stderr)
            dup_count += 1
            continue
        seen_content[ck] = real
        deduped.append((real, org, model_name, stem))

    if verbose:
        print(f"DEBUG: {dup_count} duplicate(s) removed by content fingerprint", file=sys.stderr)

    # Resolve name collisions -------------------------------------------------
    used_names: dict[str, int] = {}
    resolved: list[tuple[Path, str]] = []   # (real_path, link_name)

    for real, org, model_name, stem in deduped:
        safe_org = sanitize(org)
        safe_model = sanitize(model_name)
        safe_stem = sanitize(stem)
        base_name = f"hf_{safe_org}_{safe_model}_{safe_stem}"
        count = used_names.get(base_name, 0) + 1
        used_names[base_name] = count
        name = base_name if count == 1 else f"{base_name}-{count}"
        link_name = f"{name}.gguf"
        resolved.append((real, link_name))

    # Create links -----------------------------------------------------------
    created = 0
    skipped = 0
    errors = 0

    for real, link_name in resolved:
        link_path = dest_dir / link_name
        abs_real = str(real)

        if link_path.exists():
            # Check if it's already a hardlink to the same file
            try:
                existing_inode = os.stat(str(link_path))
                target_inode = os.stat(abs_real)
                same = existing_inode.st_ino == target_inode.st_ino and \
                       existing_inode.st_dev == target_inode.st_dev
            except OSError:
                same = False

            if same:
                if verbose:
                    print(f"DEBUG: Already linked: {link_name}", file=sys.stderr)
                skipped += 1
                continue

            if force:
                print(f"INFO:  Replacing existing: {link_name}", file=sys.stderr)
                if dry_run == 0:
                    rm_cmd = ["rm", "-f", str(link_path)]
                    if sudo_cmd:
                        rm_cmd.insert(0, sudo_cmd)
                    subprocess.run(rm_cmd, check=True)
                    ln_cmd = ["ln", abs_real, str(link_path)]
                    if sudo_cmd:
                        ln_cmd.insert(0, sudo_cmd)
                    subprocess.run(ln_cmd, check=True)
                created += 1
            else:
                print(f"WARN:  {link_name} exists and differs – skipping (use -f to overwrite)", file=sys.stderr)
                skipped += 1
        else:
            print(f"INFO:  Creating hardlink: {link_name}", file=sys.stderr)
            if verbose:
                print(f"DEBUG:   -> {abs_real}", file=sys.stderr)
            if dry_run == 0:
                ln_cmd = ["ln", abs_real, str(link_path)]
                if sudo_cmd:
                    ln_cmd.insert(0, sudo_cmd)
                subprocess.run(ln_cmd, check=True)
            created += 1

    # Summary -----------------------------------------------------------------
    print(f"\nINFO:  Done.", file=sys.stderr)
    print(f"INFO:   Hardlinks created : {created}", file=sys.stderr)
    print(f"INFO:   Skipped           : {skipped}", file=sys.stderr)
    print(f"INFO:   Duplicates removed: {dup_count}", file=sys.stderr)
    print(f"INFO:   Errors            : {errors}", file=sys.stderr)
    print(file=sys.stderr)

    if dry_run == 0:
        print(f"Run 'llama-swap-config-gen.py' to regenerate your llama-swap config.", file=sys.stderr)

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)
PYEOF

# vim: ts=4 sw=4 et
