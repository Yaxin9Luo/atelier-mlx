#!/bin/sh
# Install a checkout in an isolated environment. No weights or services here.
set -eu
cd "$(dirname "$0")"
profile=${1:-text}
case "$profile" in
  core) extras='' ;;
  text|vision)
    if [ "$(uname -s)-$(uname -m)" != Darwin-arm64 ]; then
      echo "MLX needs Apple Silicon. Use ./install.sh core for the offline demo." >&2
      exit 2
    fi
    extras="[$profile]" ;;
  dev) extras='[dev]' ;;
  *) echo "usage: ./install.sh [core|text|vision|dev]" >&2; exit 2 ;;
esac
if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 .venv
  elif command -v "${PYTHON:-python3.12}" >/dev/null 2>&1; then
    "${PYTHON:-python3.12}" -m venv .venv
  else
    echo "Install uv or CPython 3.12, then run this command again." >&2
    exit 2
  fi
fi
# Install a normal package. Some macOS desktop environments mark .pth
# files hidden, which silently disables Python's editable-package finder.
set -- ".$extras"
case "$profile" in
  text|vision)
    if ! .venv/bin/python -I -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
      echo "Use a CPython 3.12 environment for the pinned MLX runtime." >&2
      exit 2
    fi
    set -- -c constraints-macos-312.txt "$@" ;;
esac
if command -v uv >/dev/null 2>&1; then
  uv pip install --reinstall-package atelier-mlx --python .venv/bin/python "$@"
else
  .venv/bin/python -m pip install "$@"
fi
.venv/bin/python -I -c 'from atelier_mlx import cli'
./atelier doctor
