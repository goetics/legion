#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"

usage() {
  cat <<'EOF'
Usage: install.sh [OPTIONS]

Install, verify, or uninstall the legion CLI and run adapter/config setup.
Never runs git pull or mutates repository state.

Options:
  --check            Verify legion CLI and configuration without making changes
  --uninstall        Uninstall the legion CLI tool (preserves ~/.config/legion)
  --force            Reinstall legion CLI with `uv tool install --force --editable`
  --non-interactive  Forward --non-interactive to `legion install`
  --approve-detected Forward --approve-detected to `legion install`
  --no-config        Install/check CLI binary only; skip `legion install` / `legion doctor`
  -h, --help         Show this help message
EOF
}

MODE="install"
FORCE=0
NO_CONFIG=0
NON_INTERACTIVE=0
APPROVE_DETECTED=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check) MODE="check"; shift ;;
    --uninstall) MODE="uninstall"; shift ;;
    --force) FORCE=1; shift ;;
    --non-interactive) NON_INTERACTIVE=1; shift ;;
    --approve-detected) APPROVE_DETECTED=1; shift ;;
    --no-config) NO_CONFIG=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$MODE" in
  install)
    if ! command -v uv >/dev/null 2>&1; then
      echo "error: 'uv' is required to install legion. Install uv first (e.g. https://docs.astral.sh/uv/)." >&2
      exit 1
    fi
    if [[ "$FORCE" -eq 1 ]]; then
      uv tool install --force --editable "$REPO_DIR"
    else
      uv tool install --editable "$REPO_DIR"
    fi
    echo "ok: installed legion CLI (editable)"
    if [[ "$NO_CONFIG" -ne 1 ]]; then
      INSTALL_ARGS=()
      [[ "$NON_INTERACTIVE" -eq 1 ]] && INSTALL_ARGS+=(--non-interactive)
      [[ "$APPROVE_DETECTED" -eq 1 ]] && INSTALL_ARGS+=(--approve-detected)
      legion install "${INSTALL_ARGS[@]}"
    fi
    ;;
  check)
    if ! command -v legion >/dev/null 2>&1; then
      echo "missing: 'legion' CLI not found on PATH" >&2
      exit 1
    fi
    echo "ok: CLI legion -> $(command -v legion)"
    if [[ "$NO_CONFIG" -ne 1 ]]; then
      legion doctor
    fi
    ;;
  uninstall)
    if ! command -v uv >/dev/null 2>&1; then
      echo "warning: 'uv' not found on PATH; cannot uninstall legion CLI" >&2
      exit 1
    fi
    if uv tool list 2>/dev/null | grep -q "^legion "; then
      uv tool uninstall legion
      echo "removed: legion CLI (config under ~/.config/legion preserved)"
    else
      echo "ok: legion CLI not installed"
    fi
    ;;
esac
