#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

BIN_DIR="${HOME}/.local/bin"
ICON_DIR="${HOME}/.local/share/icons/hicolor/512x512/apps"
APP_DIR="${HOME}/.local/share/applications"

RELEASE_BIN="${REPO_ROOT}/target/release/rbs"

if [[ ! -x "${RELEASE_BIN}" ]]; then
    echo "Building RBS (Rust Broadcaster Software) in release mode..."
    cargo build --release --manifest-path "${REPO_ROOT}/Cargo.toml" -p rbs-ui --bin rbs
fi

mkdir -p "${BIN_DIR}" "${ICON_DIR}" "${APP_DIR}"

install -m 0755 "${RELEASE_BIN}" "${BIN_DIR}/rbs"
install -m 0644 "${REPO_ROOT}/assets/logo.png" "${ICON_DIR}/rbs.png"
install -m 0644 "${SCRIPT_DIR}/rbs.desktop" "${APP_DIR}/rbs.desktop"

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${APP_DIR}" || true
fi

if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -f -t "${HOME}/.local/share/icons/hicolor" || true
fi

echo "Installed RBS (Rust Broadcaster Software):"
echo "  Binary : ${BIN_DIR}/rbs"
echo "  Icon   : ${ICON_DIR}/rbs.png"
echo "  Desktop: ${APP_DIR}/rbs.desktop"
