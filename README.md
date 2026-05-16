# E2E VoxMind Medical Agent

This repository contains a Chinese spoken medical front-desk tool-agent benchmark and execution stack. It studies whether a spoken agent can choose the right action, tool, arguments, and final state before creating side effects such as appointment creation, rescheduling, or cancellation.

The released code accompanies the course paper:

- Paper PDF: [`paper_course_template/main.pdf`](paper_course_template/main.pdf)
- Model adapter: https://huggingface.co/v1tavitavita/voxmind-medical-action-state-adapter
- Dataset: https://huggingface.co/datasets/v1tavitavita/voxmind-medical-action-state-stress

Release commits:

- Initial public code release: see the first commit in this history
- Model adapter: `0da1b462bd47a4a5107b90fba4e5fc82e2563cc3`
- Dataset: `e40b2169ff84726ed58c90792a28f39eb8620fd6`

## What Is Released

- Action-state execution code for medical front-desk tool use.
- Stress benchmark generation and evaluation scripts.
- Final Argument-Binding Stress manifest and SFT-style JSONL.
- Paper figures and LaTeX source.
- Reproducibility instructions and result summary.

Large model weights and WAV files are hosted on Hugging Face rather than GitHub.

## Main Result

On the held-out Argument-Binding Stress subset, the final adapter improves strict accuracy from `12/140` to `113/140` over the previous adapter, while reducing argument mismatches from `114` to `21`. It keeps earlier tool-choice, general-decision, and interruption-cancel behavior in the fixed regression matrix.

This result is limited to controlled server-side TTS and offline replay. It is not a live WebRTC/VAD test, not a hospital deployment, and not clinical advice.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Generate or refresh the final split:

```bash
python3 -m src.generate_stress_v45_args_binding_data
```

Synthesize WAV files for the final split:

```bash
python3 -m src.synthesize_manifest_tts \
  --manifest data/tts_stress_v45_args_binding_manifest.json \
  --backend edge \
  --result-out runs/stress_v45_args_binding_tts_resynthesis_public.json
```

Run the manifest oracle and evaluator:

```bash
python3 -m src.pipeline \
  --manifest data/tts_stress_v45_args_binding_manifest.json \
  --model-provider manifest-oracle \
  --trace-out runs/public_manifest_oracle_trace.json \
  --result-out runs/public_manifest_oracle_pipeline.json \
  --fail-on-mismatch

python3 -m src.evaluate \
  --trace runs/public_manifest_oracle_trace.json \
  --out runs/public_manifest_oracle_eval.json \
  --fail-on-metric-fail
```

Run contract tests:

```bash
python3 -m unittest tests.test_contracts tests.test_realtime_livekit_runtime
```

## Using the Released Adapter

The Hugging Face model repository contains a LoRA adapter only. It does not include the VoxMind base model. Prepare the base model separately from `leungtianle/VoxMind`, then pass the adapter path to the existing VoxMind LoRA runtime:

```bash
python3 -m src.pipeline \
  --manifest data/tts_stress_v45_args_binding_manifest.json \
  --model-provider voxmind-lora \
  --voxmind-repo /path/to/VoxMind \
  --voxmind-model /path/to/VoxMind-base \
  --voxmind-adapter /path/to/voxmind-medical-action-state-adapter \
  --device cuda \
  --verifier-aware-decoding
```

## Limitations

- Synthetic Chinese server-TTS data only; no real patient audio.
- No protected health information.
- Offline replay evaluation only.
- Not validated for live interruption timing, real VAD, telephony latency, hospital integration, diagnosis, or clinical advice.

## License

Apache-2.0.
