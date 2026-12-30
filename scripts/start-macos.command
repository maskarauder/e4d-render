#!/usr/bin/env bash
set -euo pipefail

# Ensure Homebrew paths are available when double-clicked from macOS Finder.
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BIN=""

if [[ -x "$SCRIPT_DIR/e4d-render" ]]; then
  BIN="$SCRIPT_DIR/e4d-render"
elif [[ -x "$SCRIPT_DIR/../e4d-render" ]]; then
  BIN="$SCRIPT_DIR/../e4d-render"
elif [[ -x "$SCRIPT_DIR/../target/release/e4d-render" ]]; then
  BIN="$SCRIPT_DIR/../target/release/e4d-render"
elif command -v e4d-render >/dev/null 2>&1; then
  BIN="$(command -v e4d-render)"
fi

if [[ -z "$BIN" ]]; then
  echo "Could not find the e4d-render binary next to this script or in target/release."
  echo "Build it first with: cargo build --release"
  read -r -p "Press Enter to close..."
  exit 1
fi

set +e
"$BIN" quickstart "$@"
STATUS=$?
set -e

if [[ $STATUS -ne 0 ]]; then
  echo ""
  echo "e4d-render exited with code $STATUS."
  read -r -p "Press Enter to close..."
fi
exit $STATUS
