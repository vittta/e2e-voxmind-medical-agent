#!/usr/bin/env bash
set -euo pipefail

for session in voxmind_agent voxmind_web voxmind_backend voxmind_livekit; do
  if screen -ls | grep -q "[.]$session"; then
    screen -S "$session" -X quit >/dev/null 2>&1 || true
    echo "Stopped $session"
  fi
done

pkill -f "python.*-m demo.realtime_livekit.agent_worker" >/dev/null 2>&1 || true
pkill -f "python.*-m demo.realtime_livekit.backend.server" >/dev/null 2>&1 || true
pkill -f "python.*-m demo.realtime_livekit.backend.streaming_server" >/dev/null 2>&1 || true

echo "Detached demo sessions stopped. Existing non-screen processes on the same ports were left alone."
