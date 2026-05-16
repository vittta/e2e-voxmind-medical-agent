# Reproducibility

## Public Artifacts

- GitHub code: https://github.com/vittta/e2e-voxmind-medical-agent
- Model adapter: https://huggingface.co/v1tavitavita/voxmind-medical-action-state-adapter
- Dataset: https://huggingface.co/datasets/v1tavitavita/voxmind-medical-action-state-stress

Release commits:

- Initial public code release: see the first commit in this history
- Model adapter: `0da1b462bd47a4a5107b90fba4e5fc82e2563cc3`
- Dataset: `e40b2169ff84726ed58c90792a28f39eb8620fd6`

## Environment

Install the Python dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`ffmpeg` is required for Edge TTS WAV conversion.

## Regenerate the Main Split

```bash
python3 -m src.generate_stress_v45_args_binding_data
```

## Synthesize Audio

```bash
python3 -m src.synthesize_manifest_tts \
  --manifest data/tts_stress_v45_args_binding_manifest.json \
  --backend edge \
  --result-out runs/stress_v45_args_binding_tts_resynthesis_public.json
```

## Oracle Check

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

## Tests

```bash
python3 -m py_compile src/*.py scripts/train_voxmind_lora.py
python3 -m unittest tests.test_contracts tests.test_realtime_livekit_runtime
```

## Notes

The released LoRA adapter is an adapter for `leungtianle/VoxMind`; it does not include the base model. The benchmark is synthetic and contains no real patient audio or protected health information.
