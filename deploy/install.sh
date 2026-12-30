#!/usr/bin/env bash
set -euo pipefail

# Idempotent Ubuntu installer for e4d-render (behind Caddy reverse proxy).
# Usage:
#   sudo bash deploy/install.sh \
#     --binary ./e4d-render \
#     --config ./e4d-render-private/config.json

BINARY=""
CONFIG=""
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIT_SRC="${SCRIPT_DIR}/e4d-render.service"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --binary) BINARY="$2"; shift 2 ;;
        --config) CONFIG="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ $EUID -ne 0 ]]; then
    echo "Run this installer with sudo/root." >&2
    exit 1
fi
if [[ -z "$BINARY" || -z "$CONFIG" ]]; then
    echo "Usage: sudo bash deploy/install.sh --binary <path> --config <path>" >&2
    exit 2
fi
if [[ ! -f "$BINARY" || ! -x "$BINARY" ]]; then
    echo "Binary '$BINARY' must exist and be executable." >&2
    exit 1
fi
if [[ ! -f "$CONFIG" ]]; then
    echo "Config '$CONFIG' does not exist." >&2
    exit 1
fi
if [[ ! -f "$UNIT_SRC" ]]; then
    echo "Missing systemd unit template at '$UNIT_SRC'." >&2
    exit 1
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "ffmpeg is not installed. Run: sudo apt-get update && sudo apt-get install --yes ffmpeg" >&2
    exit 1
fi
if systemctl is-active --quiet e4d-render.service 2>/dev/null; then
    echo "e4d-render.service is currently active. Stop it while idle first: sudo systemctl stop e4d-render" >&2
    exit 1
fi

# 1. Create unprivileged system account
if ! id -u e4drender >/dev/null 2>&1; then
    useradd --system --home-dir /var/lib/e4d-render --no-create-home --shell /usr/sbin/nologin e4drender
fi

# 2. Install binary and directories
install -o root -g root -m 0755 "$BINARY" /usr/local/bin/e4d-render
install -d -o root -g e4drender -m 0750 /etc/e4d-render
install -d -o e4drender -g e4drender -m 0750 /var/lib/e4d-render
install -d -o e4drender -g e4drender -m 0750 /var/lib/e4d-render/cache

# 3. Install private config (skip copy if --config already points to /etc/e4d-render/config.json)
DEST_CFG="/etc/e4d-render/config.json"
if [[ "$(realpath "$CONFIG")" != "$(realpath -m "$DEST_CFG")" ]]; then
    if [[ -f "$DEST_CFG" ]] && ! cmp -s "$CONFIG" "$DEST_CFG"; then
        echo "Refusing to overwrite differing existing config at $DEST_CFG." >&2
        echo "Back it up or pass --config $DEST_CFG to reuse the installed config." >&2
        exit 1
    fi
    install -o root -g e4drender -m 0640 "$CONFIG" "$DEST_CFG"
else
    chown root:e4drender "$DEST_CFG"
    chmod 0640 "$DEST_CFG"
fi

# 4. Preflight validation as the unprivileged service user
sudo -u e4drender /usr/local/bin/e4d-render check --config "$DEST_CFG"

# 5. Install and enable systemd unit
install -o root -g root -m 0644 "$UNIT_SRC" /etc/systemd/system/e4d-render.service
systemctl daemon-reload
systemctl enable --now e4d-render.service
systemctl status e4d-render.service --no-pager

echo ""
echo "e4d-render is installed and running on loopback."
echo "Next: add deploy/Caddyfile.snippet to /etc/caddy/Caddyfile, validate, and reload Caddy."
