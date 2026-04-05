#!/bin/bash
set -euo pipefail

usage() {
    cat <<EOF
Usage: $0 -o ORG -r REPO -a ARTIFACT_TEMPLATE [-v VERSION] [-s SCRIPT] [-d DIR] [-x] [-m MAP]...

Options:
    -o ORG              GitHub organization/user
    -r REPO             GitHub repository name
    -a ARTIFACT_TEMPLATE Artifact name template (e.g., 'name-\${OS_UCFirst}-\${ARCH}.tar.gz')
    -v VERSION          Release version (default: latest)
    -s SCRIPT           Post-download script path (if omitted, only download)
    -d DIR              Download directory (default: current directory)
    -x                  Extract after download (to archive_name.d directory)
    -m MAP              Architecture mapping (internal_name=user_name), can repeat
    -h                  Show this help

Template variables:
    \${OS}           os (linux, darwin, windows)
    \${OS_UCFirst}   OS with first letter capitalized (Linux, Darwin, Windows)
    \${OS_FULL}      OS full name (Linux, Darwin, Windows)
    \${ARCH}         architecture (mapped)
    \${ARCH_UC}      architecture uppercase

Architecture mappings (-m):
    x86_64=amd64     - use amd64 instead of x86_64 on Linux/Windows, x64 on macOS
    aarch64=arm64    - use arm64 on macOS/Windows, aarch64 on Linux

Examples:
    $0 -o denysvitali -r searxng-mcp -a 'searxng-mcp_\${OS_UCFirst}_\${ARCH}.tar.gz'
    $0 -o denysvitali -r searxng-mcp -a 'name_\${ARCH}.tar.gz' -m x86_64=amd64 -m aarch64=arm64
    $0 -o owner/repo -a 'app_\${ARCH}.tar.gz' -x -s install.sh
EOF
    exit 1
}

detect_arch() {
    case "$(uname -m)" in
        x86_64)      echo "x86_64" ;;
        aarch64|arm64) echo "aarch64" ;;
        armv7l)      echo "armv7l" ;;
        *)           echo "x86_64" ;;
    esac
}

detect_os() {
    case "$(uname -s)" in
        Linux)  echo "linux" ;;
        Darwin) echo "darwin" ;;
        MINGW*|MSYS*|CYGWIN*) echo "windows" ;;
        *)      echo "linux" ;;
    esac
}

map_arch() {
    local arch="$1"
    local os="$2"

    case "$arch" in
        x86_64)
            [[ "$os" == "darwin" ]] && echo "x64" || echo "x86_64"
            ;;
        aarch64)
            [[ "$os" == "darwin" || "$os" == "windows" ]] && echo "arm64" || echo "aarch64"
            ;;
        armv7l)
            echo "armv7"
            ;;
        *)
            echo "$arch"
            ;;
    esac
}

map_os() {
    case "$1" in
        linux)  echo "Linux" ;;
        darwin) echo "Darwin" ;;
        windows) echo "Windows" ;;
        *)     echo "$1" ;;
    esac
}

ORG=""
REPO=""
ARTIFACT_TEMPLATE=""
VERSION=""
POST_SCRIPT=""
DOWNLOAD_DIR=""
EXTRACT_MODE=false
ARCH_MAPPINGS=()

while getopts "o:r:a:v:s:d:xm:h" opt; do
    case "$opt" in
        o) ORG="$OPTARG" ;;
        r) REPO="$OPTARG" ;;
        a) ARTIFACT_TEMPLATE="$OPTARG" ;;
        v) VERSION="$OPTARG" ;;
        s) POST_SCRIPT="$OPTARG" ;;
        d) DOWNLOAD_DIR="$OPTARG" ;;
        x) EXTRACT_MODE=true ;;
        m) ARCH_MAPPINGS+=("$OPTARG") ;;
        h) usage ;;
        *) usage ;;
    esac
done

[[ -z "$ORG" || -z "$REPO" || -z "$ARTIFACT_TEMPLATE" ]] && usage

WORK_DIR="${DOWNLOAD_DIR:-.}"
[[ -d "$WORK_DIR" ]] || mkdir -p "$WORK_DIR"

OS="$(detect_os)"
OS_UCFirst="$(map_os "$OS")"
OS_FULL="$OS_UCFirst"
RAW_ARCH="$(detect_arch)"

ARCH=$(map_arch "$RAW_ARCH" "$OS")

for mapping in "${ARCH_MAPPINGS[@]}"; do
    from="${mapping%%=*}"
    to="${mapping#*=}"
    [[ "$ARCH" == "$from" ]] && ARCH="$to"
done

ARCH_UC="$(echo "$ARCH" | tr '[:lower:]' '[:upper:]')"

build_artifact_name() {
    local tmpl="$1"
    local arch="$2"
    local arch_uc="$3"
    local result="$tmpl"
    result="${result//\$\{OS\}/$OS}"
    result="${result//\$\{OS_UCFirst\}/$OS_UCFirst}"
    result="${result//\$\{OS_FULL\}/$OS_FULL}"
    result="${result//\$\{ARCH\}/$arch}"
    result="${result//\$\{ARCH_UC\}/$arch_uc}"
    echo "$result"
}

ARTIFACT_NAME=$(build_artifact_name "$ARTIFACT_TEMPLATE" "$ARCH" "$ARCH_UC")

API_URL="https://api.github.com/repos/$ORG/$REPO/releases"
if [[ -z "$VERSION" ]]; then
    TAG=$(curl -s "$API_URL/latest" | grep -o '"tag_name": *"[^"]*"' | cut -d'"' -f4)
else
    TAG="$VERSION"
fi

download_artifact() {
    local name="$1"
    local url="https://github.com/$ORG/$REPO/releases/download/$TAG/$name"
    local tmpname=".$name.tmp"
    if curl -fsSL -o "$WORK_DIR/$tmpname" "$url" 2>/dev/null; then
        mv "$WORK_DIR/$tmpname" "$WORK_DIR/$name"
        echo "$name"
        return 0
    fi
    rm -f "$WORK_DIR/$tmpname"
    return 1
}

echo "Artifact: $ARTIFACT_NAME"
if ! download_artifact "$ARTIFACT_NAME"; then
    echo "ERROR: Could not download artifact"
    exit 1
fi

EXTRACT_DIR=""
if [[ "$EXTRACT_MODE" == "true" ]]; then
    BASENAME="${ARTIFACT_NAME%.tar.gz}"
    BASENAME="${BASENAME%.tar.xz}"
    BASENAME="${BASENAME%.tar.bz2}"
    BASENAME="${BASENAME%.tgz}"
    BASENAME="${BASENAME%.txz}"
    BASENAME="${BASENAME%.tbz2}"
    BASENAME="${BASENAME%.zip}"
    EXTRACT_DIR="$WORK_DIR/${BASENAME}.d"
    mkdir -p "$EXTRACT_DIR"

    case "$ARTIFACT_NAME" in
        *.tar.gz|*.tgz)
            tar -xzf "$WORK_DIR/$ARTIFACT_NAME" -C "$EXTRACT_DIR"
            ;;
        *.tar.xz|*.txz)
            tar -xJf "$WORK_DIR/$ARTIFACT_NAME" -C "$EXTRACT_DIR"
            ;;
        *.tar.bz2|*.tbz2)
            tar -xjf "$WORK_DIR/$ARTIFACT_NAME" -C "$EXTRACT_DIR"
            ;;
        *.tar)
            tar -xf "$WORK_DIR/$ARTIFACT_NAME" -C "$EXTRACT_DIR"
            ;;
        *.zip)
            unzip -q "$WORK_DIR/$ARTIFACT_NAME" -d "$EXTRACT_DIR"
            ;;
        *)
            cp -r "$WORK_DIR/$ARTIFACT_NAME" "$EXTRACT_DIR/"
            ;;
    esac
    echo "Extracted to: $EXTRACT_DIR"
fi

if [[ -n "$POST_SCRIPT" && -f "$POST_SCRIPT" ]]; then
    echo "Running post-download script: $POST_SCRIPT"
    chmod +x "$POST_SCRIPT"
    EXTRACT_DIR="$EXTRACT_DIR" WORK_DIR="$WORK_DIR" ARTIFACT_NAME="$ARTIFACT_NAME" bash "$POST_SCRIPT"
elif [[ -n "$POST_SCRIPT" ]]; then
    echo "Warning: Post-download script not found: $POST_SCRIPT"
fi

echo "Downloaded: $WORK_DIR/$ARTIFACT_NAME"
echo "Done!"
