#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEMO_DIR="$ROOT_DIR/demo/realtime_livekit"
LOG_DIR="$DEMO_DIR/logs"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"

mkdir -p "$LOG_DIR"
: > "$LOG_DIR/agent_worker.log"
printf "Default route uses local WebSocket streaming; no LiveKit agent worker is started. See backend.log.\n" > "$LOG_DIR/agent_worker.log"

is_port_listening() {
  local port="$1"
  lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1
}

start_screen() {
  local name="$1"
  shift
  screen -S "$name" -X quit >/dev/null 2>&1 || true
  screen -dmS "$name" bash -lc "$*"
}

stop_agent_worker_processes() {
  pkill -f "python.*-m demo.realtime_livekit.agent_worker" >/dev/null 2>&1 || true
}

stop_backend_processes() {
  pkill -f "python.*-m demo.realtime_livekit.backend.server" >/dev/null 2>&1 || true
  pkill -f "python.*-m demo.realtime_livekit.backend.streaming_server" >/dev/null 2>&1 || true
}

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Missing Python environment: $PYTHON_BIN"
  echo "Run: python3 -m venv .venv && .venv/bin/python -m pip install -r demo/realtime_livekit/requirements.txt"
  exit 1
fi

stop_backend_processes
stop_agent_worker_processes
sleep 0.5
if is_port_listening 8088; then
  echo "Port 8088 is already in use by a non-demo process; keeping it."
else
  start_screen voxmind_backend "cd '$ROOT_DIR' && REALTIME_PLANNER_MODE='${REALTIME_PLANNER_MODE:-local}' LOCAL_PLANNER_MODEL_PATH='${LOCAL_PLANNER_MODEL_PATH:-$ROOT_DIR/models/min_medical_action_model/model.json}' LOCAL_STT_MODEL='${LOCAL_STT_MODEL:-mlx-community/whisper-large-v3-turbo}' LOCAL_STT_LANGUAGE='${LOCAL_STT_LANGUAGE:-zh}' LOCAL_TTS_VOICE='${LOCAL_TTS_VOICE:-Tingting}' STREAM_VAD_START_RMS_THRESHOLD='${STREAM_VAD_START_RMS_THRESHOLD:-1100}' STREAM_VAD_ACTIVE_RMS_THRESHOLD='${STREAM_VAD_ACTIVE_RMS_THRESHOLD:-520}' STREAM_MIN_START_MS='${STREAM_MIN_START_MS:-140}' STREAM_END_SILENCE_MS='${STREAM_END_SILENCE_MS:-750}' '$PYTHON_BIN' -m demo.realtime_livekit.backend.streaming_server > '$LOG_DIR/backend.log' 2>&1"
  echo "Started local streaming backend on http://127.0.0.1:8088"
fi

if ! is_port_listening 5173; then
  start_screen voxmind_web "cd '$DEMO_DIR' && npm run dev -- --host 127.0.0.1 --port 5173 > '$LOG_DIR/web.log' 2>&1"
  echo "Started web UI on http://127.0.0.1:5173"
else
  echo "Web UI already listening on 5173"
fi

echo
echo "Open: http://127.0.0.1:5173"
echo "Logs: $LOG_DIR"
echo "Click Start once. The demo will keep listening and will auto-detect turns."
