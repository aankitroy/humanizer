#!/usr/bin/env bash
# Deploy Humanizer to Modal using the tokens and password in .env.
#   ./deploy.sh setup   one-time: download the model into Modal storage
#   ./deploy.sh         deploy or update the web app
set -euo pipefail
cd "$(dirname "$0")"

[ -f .env ] || { echo "Missing .env (see README)"; exit 1; }
set -a; source .env; set +a

[ -n "${HUMANIZER_PASSWORD:-}" ] || { echo "Fill in HUMANIZER_PASSWORD in .env first"; exit 1; }

export MODAL_IMAGE_BUILDER_VERSION=2025.06
MODAL=.venv/bin/modal
[ -x "$MODAL" ] || .venv/bin/pip install -q modal

# Use the tokens from .env only when both are filled in; otherwise fall back to
# the login saved by `modal token new` (~/.modal.toml).
if [ -z "${MODAL_TOKEN_ID:-}" ] || [ -z "${MODAL_TOKEN_SECRET:-}" ]; then
  unset MODAL_TOKEN_ID MODAL_TOKEN_SECRET
  [ -f ~/.modal.toml ] || { echo "Not logged in to Modal. Run: .venv/bin/modal token new"; exit 1; }
fi

if [ "${1:-}" = "setup" ]; then
  "$MODAL" run modal_app.py::setup
else
  "$MODAL" deploy modal_app.py
fi
