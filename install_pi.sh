#!/usr/bin/env bash
set -Eeuo pipefail

APP_NAME="KingGambit"
MODE="desktop"
REPO_URL="https://github.com/georg22tech/KingGambit.git"
INSTALL_DIR="${KINGGAMBIT_INSTALL_DIR:-${HOME}/KingGambit}"
SKIP_SYSTEM_PACKAGES=0

usage() {
    cat <<'EOF'
KingGambit Raspberry Pi installer

Usage:
  bash install_pi.sh [options]

Options:
  --desktop                 Install the Qt desktop interface (default).
  --headless                Install the smaller command-line runtime.
  --repo URL                Override the KingGambit GitHub repository URL.
  --install-dir PATH        Clone destination (default: ~/KingGambit).
  --skip-system-packages    Do not run apt-get.
  -h, --help                Show this help.

Remote bootstrap example:
  curl -fsSL https://raw.githubusercontent.com/georg22tech/KingGambit/main/install_pi.sh | bash
EOF
}

log() {
    printf '[%s] %s\n' "$APP_NAME" "$*"
}

fail() {
    printf '[%s] ERROR: %s\n' "$APP_NAME" "$*" >&2
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --desktop)
            MODE="desktop"
            shift
            ;;
        --headless)
            MODE="headless"
            shift
            ;;
        --repo)
            [[ $# -ge 2 ]] || fail "--repo requires a URL."
            REPO_URL="$2"
            shift 2
            ;;
        --install-dir)
            [[ $# -ge 2 ]] || fail "--install-dir requires a path."
            INSTALL_DIR="$2"
            shift 2
            ;;
        --skip-system-packages)
            SKIP_SYSTEM_PACKAGES=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            fail "Unknown option: $1"
            ;;
    esac
done

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" 2>/dev/null && pwd || true)"

# A script piped from GitHub has no neighboring project files, so bootstrap a clone.
if [[ ! -f "${SCRIPT_DIR}/main.py" ]]; then
    if ! command -v git >/dev/null 2>&1; then
        [[ "$SKIP_SYSTEM_PACKAGES" -eq 0 ]] || fail "git is required but system package installation was skipped."
        command -v sudo >/dev/null 2>&1 || fail "sudo is required to install git."
        sudo apt-get update
        sudo apt-get install -y git ca-certificates
    fi
    if [[ -e "$INSTALL_DIR" ]]; then
        [[ -d "${INSTALL_DIR}/.git" ]] || fail "Install directory exists and is not a git repository: $INSTALL_DIR"
        log "Using existing repository at $INSTALL_DIR"
    else
        log "Cloning $REPO_URL into $INSTALL_DIR"
        git clone --depth 1 "$REPO_URL" "$INSTALL_DIR"
    fi
    bootstrap_args=("--install-dir" "$INSTALL_DIR")
    [[ "$MODE" == "headless" ]] && bootstrap_args+=("--headless") || bootstrap_args+=("--desktop")
    [[ "$SKIP_SYSTEM_PACKAGES" -eq 1 ]] && bootstrap_args+=("--skip-system-packages")
    exec bash "${INSTALL_DIR}/install_pi.sh" "${bootstrap_args[@]}"
fi

cd "$SCRIPT_DIR"

ARCHITECTURE="$(uname -m)"
if [[ "$ARCHITECTURE" != "aarch64" && "$ARCHITECTURE" != "arm64" ]]; then
    log "Warning: detected $ARCHITECTURE. Raspberry Pi desktop packages require 64-bit Raspberry Pi OS."
fi

if [[ "$SKIP_SYSTEM_PACKAGES" -eq 0 ]]; then
    command -v sudo >/dev/null 2>&1 || fail "sudo is required for system package installation."
    system_packages=(python3 python3-venv python3-pip ca-certificates git)
    if [[ "$MODE" == "desktop" ]]; then
        system_packages+=(fonts-dejavu-core libegl1 libgl1 libxcb-cursor0 libxkbcommon-x11-0)
    fi
    log "Installing Raspberry Pi OS packages"
    sudo apt-get update
    sudo apt-get install -y "${system_packages[@]}"
fi

command -v python3 >/dev/null 2>&1 || fail "python3 is not installed."
PYTHON_VERSION="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
case "$PYTHON_VERSION" in
    3.11|3.12)
        ;;
    *)
        log "Warning: Python $PYTHON_VERSION detected; Python 3.11 or 3.12 is recommended."
        ;;
esac

if [[ ! -d ".venv" ]]; then
    log "Creating Python virtual environment"
    python3 -m venv .venv
fi

VENV_PYTHON="${SCRIPT_DIR}/.venv/bin/python"
"$VENV_PYTHON" -m pip install --upgrade pip setuptools wheel
if [[ "$MODE" == "headless" ]]; then
    REQUIREMENTS="requirements-pi-headless.txt"
else
    REQUIREMENTS="requirements-pi.txt"
fi

log "Installing $MODE Python dependencies"
"$VENV_PYTHON" -m pip install -r "$REQUIREMENTS"
printf '%s\n' "$MODE" > .kinggambit-mode

chmod +x run_pi.sh update_pi.sh
if [[ -d .git ]]; then
    git config core.fileMode false
fi
mkdir -p "${HOME}/.local/bin"
ln -sfn "${SCRIPT_DIR}/run_pi.sh" "${HOME}/.local/bin/kinggambit"

if [[ "$MODE" == "desktop" ]]; then
    app_icon="${SCRIPT_DIR}/KG.ico"
    png_icon="${SCRIPT_DIR}/.kinggambit-icon.png"
    if QT_QPA_PLATFORM=offscreen "$VENV_PYTHON" - "$app_icon" "$png_icon" <<'PY'
import sys
from PySide6.QtGui import QImage

image = QImage(sys.argv[1])
if image.isNull() or not image.save(sys.argv[2], "PNG"):
    raise SystemExit(1)
PY
    then
        app_icon="$png_icon"
    else
        log "Warning: could not convert the app icon to PNG; using KG.ico."
    fi

    mkdir -p "${HOME}/.local/share/applications"
    desktop_file="${HOME}/.local/share/applications/kinggambit.desktop"
    {
        printf '%s\n' '[Desktop Entry]'
        printf '%s\n' 'Type=Application'
        printf '%s\n' 'Name=KingGambit RL'
        printf 'Comment=%s\n' 'RL trading evolution studio'
        printf 'Exec="%s/run_pi.sh"\n' "$SCRIPT_DIR"
        printf 'Icon=%s\n' "$app_icon"
        printf 'Path=%s\n' "$SCRIPT_DIR"
        printf '%s\n' 'Terminal=false'
        printf '%s\n' 'StartupNotify=true'
        printf '%s\n' 'StartupWMClass=KingGambit'
        printf '%s\n' 'Categories=Development;Science;'
    } > "$desktop_file"
    chmod +x "$desktop_file"

    desktop_dir="${HOME}/Desktop"
    if command -v xdg-user-dir >/dev/null 2>&1; then
        detected_desktop_dir="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
        [[ -n "$detected_desktop_dir" ]] && desktop_dir="$detected_desktop_dir"
    fi
    mkdir -p "$desktop_dir"
    desktop_shortcut="${desktop_dir}/KingGambit.desktop"
    cp "$desktop_file" "$desktop_shortcut"
    chmod +x "$desktop_shortcut"
    if command -v gio >/dev/null 2>&1; then
        gio set "$desktop_shortcut" metadata::trusted true >/dev/null 2>&1 || true
    fi
fi

log "Running installation self-check"
"$VENV_PYTHON" -m py_compile Agent.py model.py cli.py main.py genetic_trainer.py
if [[ "$MODE" == "desktop" ]]; then
    "$VENV_PYTHON" -m py_compile GUI.py
    QT_QPA_PLATFORM=offscreen "$VENV_PYTHON" -c \
        'from PySide6.QtWidgets import QApplication; from Agent import Agent; from GUI import Gui; app = QApplication([]); window = Gui(Agent); print(window.windowTitle())'
fi

log "Installation complete"
log "Run with: ${HOME}/.local/bin/kinggambit"
if [[ "$MODE" == "desktop" ]]; then
    log "KingGambit is available in the Applications menu and on the desktop."
fi
if [[ ":${PATH}:" != *":${HOME}/.local/bin:"* ]]; then
    log "If the command is not found, run: export PATH=\"${HOME}/.local/bin:${PATH}\""
fi
