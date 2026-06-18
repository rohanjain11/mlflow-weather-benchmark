#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

REQUESTED_PORT="${MLFLOW_PORT:-5001}"
HOST="${MLFLOW_HOST:-127.0.0.1}"
BACKEND_URI="sqlite:///$(pwd)/mlflow.db"
ARTIFACT_ROOT="$(pwd)/mlartifacts"

port_in_use() {
  lsof -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1
}

find_free_port() {
  python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()'
}

PORT="${REQUESTED_PORT}"
if port_in_use "${PORT}"; then
  PORT="$(find_free_port)"
  echo "Port ${REQUESTED_PORT} is already in use; starting on available port ${PORT}."
fi

echo "Starting MLflow UI at http://${HOST}:${PORT}"
echo "Backend: ${BACKEND_URI}"
echo "Press Ctrl+C to stop."
echo ""

exec mlflow ui \
  --host "${HOST}" \
  --port "${PORT}" \
  --backend-store-uri "${BACKEND_URI}" \
  --default-artifact-root "${ARTIFACT_ROOT}"
