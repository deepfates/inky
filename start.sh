#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8765}"
HOST="${HOST:-127.0.0.1}"

for arg in "$@"; do
  case "$arg" in
    --network|--lan)
      HOST="0.0.0.0"
      ;;
  esac
done

echo "Starting Inky on http://${HOST}:${PORT} ..."
if [[ "$HOST" == "0.0.0.0" ]]; then
  LAN_IP="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || hostname -I 2>/dev/null | awk '{print $1}' || true)"
  if [[ -n "$LAN_IP" ]]; then
    echo "  LAN / iPad / iPhone: http://${LAN_IP}:${PORT}"
  fi
  if command -v tailscale >/dev/null 2>&1; then
    TS_IP="$(tailscale ip -4 2>/dev/null | head -n 1 || true)"
    if [[ -n "$TS_IP" ]]; then
      echo "  Tailscale:           http://${TS_IP}:${PORT}"
    fi
  fi
fi

cd "${ROOT_DIR}/backend"
exec .venv/bin/uvicorn server:app --host "${HOST}" --port "${PORT}"
