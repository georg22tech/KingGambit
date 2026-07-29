#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

[[ -d .git ]] || {
    printf 'This installation is not a git clone; update the files manually.\n' >&2
    exit 1
}

git config core.fileMode false
git pull --ff-only
MODE="$(cat .kinggambit-mode 2>/dev/null || printf 'headless')"
exec bash install_pi.sh "--${MODE}"
