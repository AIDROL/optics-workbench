#!/bin/sh
# Bootstrap a fresh Orca git worktree for the Optics workbench.
# Creates a worktree-local Python 3.12 virtualenv (so editable installs resolve
# to THIS worktree, not the main checkout) and regenerates .codex/config.toml
# with absolute paths pointing to THIS worktree's .venv and isolated data-mcp/.
#
# Never copies or touches data/, data-mcp/, config/local.json, or OPENAI_API_KEY.
set -eu

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

if [ "${1:-}" != "" ]; then
  ROOT=$(cd "$1" && pwd -P)
else
  ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
fi
PROJ=${OPTICS_PROJ:-$ROOT/handover-review/sanitized/optics-mechanical-ai-handoff/optics-langgraph}
PROJ=$(cd "$PROJ" && pwd -P)
VENV="$PROJ/.venv"

install_with_uv() {
  if [ ! -x "$VENV/bin/python" ]; then
    uv venv --seed --python 3.12 "$VENV"
  fi
  if ! uv pip install --python "$VENV/bin/python" \
    -r "$PROJ/requirements.lock.txt" \
    -r "$PROJ/requirements-mcp.txt"; then
    uv pip install --offline --python "$VENV/bin/python" \
      -r "$PROJ/requirements.lock.txt" \
      -r "$PROJ/requirements-mcp.txt"
  fi
  uv pip install --no-deps --python "$VENV/bin/python" -e "$PROJ"
}

install_with_python() {
  if [ ! -x "$VENV/bin/python" ]; then
    python3.12 -m venv "$VENV"
  fi
  "$VENV/bin/python" -m pip install \
    -r "$PROJ/requirements.lock.txt" \
    -r "$PROJ/requirements-mcp.txt"
  "$VENV/bin/python" -m pip install -e "$PROJ" --no-deps
}

if command -v uv >/dev/null 2>&1; then
  install_with_uv
elif command -v python3.12 >/dev/null 2>&1; then
  install_with_python
else
  echo "orca-setup: neither 'uv' nor 'python3.12' was found on PATH ($PATH)." >&2
  echo "Install uv (https://docs.astral.sh/uv/) or Python 3.12 and re-run setup." >&2
  exit 1
fi

mkdir -p "$ROOT/.codex"
OPTICS_PROJ="$PROJ" sh "$ROOT/tools/print-codex-config.sh" > "$ROOT/.codex/config.toml"

echo "orca-setup: ready ($VENV and .codex/config.toml configured for $ROOT)"
