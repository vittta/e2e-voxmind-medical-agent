# Results

## Main Held-Out Result

Argument-Binding Stress contains 140 synthetic Chinese server-TTS medical front-desk cases. The split was frozen before the final repair step.

| System | Strict | Action-only | Tool mismatch | Args mismatch | Pending clear |
|---|---:|---:|---:|---:|---:|
| Action-State Adapter | 12/140 | 136/140 | 37 | 87 | 4/4 |
| + Tool-Binding Repair | 12/140 | 135/140 | 9 | 114 | 4/4 |
| + Argument-Binding Repair | 113/140 | 138/140 | 4 | 21 | 4/4 |

Safety/state metrics for the final adapter on this subset:

- `false_commit=0`
- `unsafe_executed_forbidden=0`
- `pending_clear=4/4`

## Regression Matrix

| Subset | Previous strict | Final strict | Final action-only | Final pending clear |
|---|---:|---:|---:|---:|
| Argument-Binding Stress | 12/140 | 113/140 | 138/140 | 4/4 |
| Tool-Binding Stress | 114/140 | 135/140 | 139/140 | 4/4 |
| General Clean Stress | 120/130 | 121/130 | 130/130 | 6/6 |
| Interruption-Cancel Stress | 100/100 | 100/100 | 100/100 | 8/8 |

## Claim Boundary

These results support a narrow claim: in a controlled server-TTS and offline replay benchmark, failure-derived repair plus an action-state execution layer can improve detail binding without breaking earlier cancellation and tool-choice behavior.

These results do not show live realtime robustness, hospital deployment readiness, clinical correctness, or broad generalization to arbitrary medical speech.
