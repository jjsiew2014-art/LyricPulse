#!/usr/bin/env bash
set -euo pipefail
# Native Apple Silicon build only. Intel/universal2 is not claimed by this script.
# --check/--dry-run validates source without producing a distributable.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DIST_DIR="${LYRICPULSE_DIST_DIR:-${PROJECT_ROOT}/dist/release-macos-arm64}"
VENV_DIR="${LYRICPULSE_BUILD_VENV:-${PROJECT_ROOT}/.venv-release-macos-arm64}"
SPEC_FILE="${PROJECT_ROOT}/packaging/karaoke_studio.spec"
CHECK_ONLY=0
for arg in "$@"; do
  case "$arg" in --check|--dry-run) CHECK_ONLY=1 ;; *) printf 'Unknown option: %s\n' "$arg" >&2; exit 2 ;; esac
done
BASE_PYTHON="${LYRICPULSE_BASE_PYTHON:-$(command -v python3 || command -v python || true)}"
[[ -n "$BASE_PYTHON" ]] || { printf 'Python is required\n' >&2; exit 1; }
for required in Cargo.toml pyproject.toml app/main.py packaging/karaoke_studio.spec; do
  [[ -f "${PROJECT_ROOT}/${required}" ]] || { printf 'Missing file: %s\n' "$required" >&2; exit 1; }
done
"$BASE_PYTHON" -m py_compile "$SPEC_FILE"
if [[ "$CHECK_ONLY" == 1 ]]; then
  printf '[Dry-Run / Check Mode] Native aarch64-apple-darwin build, isolated venv\n'
  printf 'Install ai-cpu + ai-macos-metal + packaging; maturin --release --locked\n'
  printf 'Install newest karaoke_studio-*.whl; stage native ffmpeg AND ffprobe and licensed CJK fonts\n'
  printf 'Freeze .app; run offline self-test; verify signing; create/notarize .dmg\n'
  exit 0
fi
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || { printf 'Run on native Apple Silicon macOS, not Windows/Linux/Rosetta\n' >&2; exit 1; }
cd "$PROJECT_ROOT"
[[ ! -e "${DIST_DIR}/LyricPulse.app" ]] || { printf 'Output exists; choose a new LYRICPULSE_DIST_DIR\n' >&2; exit 1; }
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then "$BASE_PYTHON" -m venv "$VENV_DIR"; fi
PYTHON_BIN="${VENV_DIR}/bin/python"
"$PYTHON_BIN" -c "import sys,platform; assert sys.platform=='darwin' and platform.machine()=='arm64', 'Native arm64 Python required'"
rustup target add aarch64-apple-darwin
"$PYTHON_BIN" -m pip install '.[ai-cpu,ai-macos-metal,packaging]'
"$PYTHON_BIN" -m pip check
"$PYTHON_BIN" scripts/prepare_release_assets.py
mkdir -p "${DIST_DIR}/wheels"
"$PYTHON_BIN" -m maturin build --release --locked --target aarch64-apple-darwin --interpreter "$PYTHON_BIN" --out "${DIST_DIR}/wheels"
LATEST_WHL="$("$PYTHON_BIN" -c 'from pathlib import Path; import sys; print(max(Path(sys.argv[1]).glob("karaoke_studio-*.whl"), key=lambda p:p.stat().st_mtime))' "${DIST_DIR}/wheels")"
"$PYTHON_BIN" -m pip install --force-reinstall --no-deps "$LATEST_WHL"
export LYRICPULSE_AI_BACKEND=metal
"$PYTHON_BIN" -m PyInstaller --noconfirm --clean --distpath "$DIST_DIR" --workpath "${PROJECT_ROOT}/build/release-macos-arm64" "$SPEC_FILE"
APP_BUNDLE="${DIST_DIR}/LyricPulse.app"
"${APP_BUNDLE}/Contents/MacOS/LyricPulse" --self-test --self-test-report "${DIST_DIR}/frozen-selftest.json"
DMG_PATH="${DIST_DIR}/LyricPulse-arm64.dmg"
[[ ! -e "$DMG_PATH" ]] || { printf 'DMG already exists\n' >&2; exit 1; }
hdiutil create -volname LyricPulse -srcfolder "$APP_BUNDLE" -format UDZO "$DMG_PATH"
if [[ -n "${CODESIGN_IDENTITY:-}" ]]; then
  codesign --verify --deep --strict --verbose=2 "$APP_BUNDLE"
  codesign --timestamp --sign "$CODESIGN_IDENTITY" "$DMG_PATH"
  if [[ -n "${NOTARY_PROFILE:-}" ]]; then
    xcrun notarytool submit "$DMG_PATH" --keychain-profile "$NOTARY_PROFILE" --wait
    xcrun stapler staple "$DMG_PATH"
    xcrun stapler validate "$DMG_PATH"
  else
    printf 'NOTARY_PROFILE missing: notarization NOT completed; do not certify this as a public Mac release\n' >&2
  fi
else
  printf 'Unsigned local test build only: Developer ID signing/notarization still required for public release\n' >&2
fi
printf 'Built %s. Perform real Mac installation/model/render acceptance before publication.\n' "$DMG_PATH"
