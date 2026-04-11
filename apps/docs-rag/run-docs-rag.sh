#!/usr/bin/env sh
SCRIPTNAME="docs_rag.py"
SCRIPT="$(dirname "$0")/$SCRIPTNAME"
exec poetry run "$SCRIPT" "$@"
