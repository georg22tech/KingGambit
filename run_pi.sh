#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PROJECT_DIR}/.venv/bin/python"

[[ -x "$PYTHON" ]] || {
    printf 'KingGambit is not installed. Run: bash %s/install_pi.sh\n' "$PROJECT_DIR" >&2
    exit 1
}

cd "$PROJECT_DIR"
MODE="$(cat .kinggambit-mode 2>/dev/null || printf 'headless')"
if [[ "$MODE" == "headless" ]]; then
    exec "$PYTHON" main.py --headless "$@"
fi
exec "$PYTHON" main.py "$@"
