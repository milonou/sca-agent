# SCA-agent benchmark results

## Per-configuration metrics

| Config | N | Accuracy | Unknown | FPR | FNR | Hallucination | Mean latency (s) | Mean tokens |
|---|---|---|---|---|---|---|---|---|
| ml_tool | 5 | 80.0% | 0.0% | 50.0% | 0.0% | 20.0% | 0.00 | 0 |
| tool_only | 5 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.00 | 0 |

## Per-dataset accuracy

| Dataset | ml_tool | tool_only |
|---|---|---|
| synth_aes_leaky_01 | 100.0% | 100.0% |
| synth_aes_leaky_02 | 100.0% | 100.0% |
| synth_aes_leaky_03 | 100.0% | 100.0% |
| synth_aes_masked_01 | 0.0% | 100.0% |
| synth_aes_masked_02 | 100.0% | 100.0% |

## ML vs statistical detector (deterministic baselines)

| Detector | Accuracy | FPR | FNR |
|---|---|---|---|
| tool_only | 100.0% | 0.0% | 0.0% |
| ml_tool | 80.0% | 50.0% | 0.0% |
