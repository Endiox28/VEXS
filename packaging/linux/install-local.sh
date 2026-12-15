#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

BIN_DIR="${HOME}/.local/bin"
ICON_DIR="${HOME}/.local/share/icons/hicolor/512x512/apps"
APP_DIR="${HOME}/.local/share/applications"

RELEASE_BIN="${REPO_ROOT}/target/release/mantis-ui"

if [[ ! -x "${RELEASE_BIN}" ]]; then
    echo "Building MantisStudio in release mode..."
    cargo build --release --manifest-path "${REPO_ROOT}/Cargo.toml" -p mantis-ui
fi

mkdir -p "${BIN_DIR}" "${ICON_DIR}" "${APP_DIR}"

install -m 0755 "${RELEASE_BIN}" "${BIN_DIR}/mantis-studio"
install -m 0644 "${REPO_ROOT}/assets/logo.png" "${ICON_DIR}/mantis-studio.png"
install -m 0644 "${SCRIPT_DIR}/mantis-studio.desktop" "${APP_DIR}/mantis-studio.desktop"

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${APP_DIR}" || true
fi

if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -f -t "${HOME}/.local/share/icons/hicolor" || true
fi

echo "Installed MantisStudio:"
echo "  Binary : ${BIN_DIR}/mantis-studio"
echo "  Icon   : ${ICON_DIR}/mantis-studio.png"
echo "  Desktop: ${APP_DIR}/mantis-studio.desktop"
