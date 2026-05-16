# Local Realtime Web Demo

This demo turns the offline medical action-token pipeline into a realtime
Chinese front-desk voice agent. The default path is fully local on the Mac for
voice transport, STT, planner, verifier, simulated tools, and TTS.

## Architecture

```text
Browser microphone
  -> local WebSocket PCM stream
  -> backend RMS VAD / streaming turn detection
  -> active speech WAIT trace
  -> local mlx-whisper STT on Apple Silicon
  -> local medical action planner
  -> verifier + simulated medical executor
  -> trace UI + local macOS say reply WAV
  -> browser audio playback with barge-in cancellation
```

LiveKit files remain in the folder for later SIP/WebRTC experiments, but the
default MVP no longer depends on LiveKit dispatch or cloud speech providers.
No Deepgram, Cartesia, or OpenAI Realtime speech keys are required.

## Local Dev

From the repo root:

```bash
demo/realtime_livekit/start_local_demo.sh
```

Open http://127.0.0.1:5173 and click `Start` once. After that the page keeps
listening, automatically detects speech turns, interrupts its own reply when
you speak, and sends only final transcripts to the planner.

To stop detached sessions started by the helper script:

```bash
demo/realtime_livekit/stop_local_demo.sh
```

The first local STT run downloads the configured MLX Whisper model. Defaults:

```bash
export REALTIME_PLANNER_MODE=local
export LOCAL_PLANNER_MODEL_PATH=models/min_medical_action_model/model.json
export LOCAL_STT_MODEL=mlx-community/whisper-large-v3-turbo
export LOCAL_STT_LANGUAGE=zh
export LOCAL_TTS_VOICE=Tingting
export STREAM_VAD_START_RMS_THRESHOLD=1100
export STREAM_VAD_ACTIVE_RMS_THRESHOLD=520
export STREAM_MIN_START_MS=140
export STREAM_END_SILENCE_MS=750
```

If you want to compare with the owned A800 recovered aware LoRA service later,
start the planner service and run with:

```bash
ssh -L 8099:127.0.0.1:8099 u-a800
export REALTIME_PLANNER_MODE=a800
export REALTIME_PLANNER_URL=http://127.0.0.1:8099
demo/realtime_livekit/start_local_demo.sh
```

## Safety Contract

- Active speech and non-final audio always records/executes `WAIT`.
- Final transcripts go through planner -> verifier -> executor.
- Mutating tools require `ASK_CONFIRM` before `COMMIT_TOOL`.
- Barge-in stops reply audio and logs interruption without submitting tools.
- Pending confirmation survives interruption unless the final user utterance
  explicitly cancels or retracts it.
