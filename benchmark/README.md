# SCA-agent benchmark harness

An open, reproducible benchmark for evaluating the SCA agent on side-channel
leakage-detection tasks with **known ground truth**, plus a grounding/verifier layer
that measures how often the agent's stated verdict disagrees with what its tools
actually measured (a hallucination rate).

This is the "small step beyond SCA-GPT" delta:

- **Delta 1 - Verifier / grounding layer** (`verifier.py`): SCA-GPT never checks that the
  agent's VULNERABLE/SECURE claim matches its tool output. We do, and report a
  hallucination rate.
- **Delta 2 - Open reproducible testbed** (`generate_synthetic.py`, `convert_*.py`,
  `datasets/manifest.json`): a public, seedable dataset suite with ground-truth labels and
  an N-run protocol measuring accuracy, FPR/FNR, efficiency and cross-run stability - no live
  hardware required.
- **Delta 3 - ML vs statistical comparison** (`run_benchmark.py` `ml_tool` config +
  `score.py`): quantifies statistical (TVLA/DPA) vs ML detectors on identical data.

## Layout

```
benchmark/
  sca_common.py         AES S-box/HW tables, universal-schema H5 writer, manifest helpers
  generate_synthetic.py leaky vs masked (non-leaking) synthetic datasets
  convert_ascad.py      map ASCAD (masked AES) into the universal schema
  convert_dpav4.py      map DPAcontest v4 into the universal schema
  verifier.py           parse agent verdict; compare to deterministic tool verdict
  run_benchmark.py      run configs (tool_only / base / kb / tools / kb_tools / ml_tool) x N
  score.py              aggregate runs.csv into Markdown tables + PNG plots
  datasets/manifest.json  auto-generated dataset registry with ground truth
  results/              runs.csv, summary.md, summary.json, *.png
```

## Prerequisites

Everything runs inside the existing `sca-agent` Docker image (the repo has no local
Python requirement). Mount the repo over `/app` so the container runs your current code:

```bash
docker run --rm -v "<repo>/sca-agent:/app" -w /app sca-agent:latest <command>
```

Agent configs (`base`, `kb`, `tools`, `kb_tools`) additionally need the LLM env vars
(`LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`) - pass them with `-e`. The deterministic
configs (`tool_only`, `ml_tool`) need no API key.

## Quick start

```bash
# 1) Generate the synthetic suite (writes benchmark/datasets/synthetic/*.h5 + manifest)
docker run --rm -v "<repo>/sca-agent:/app" -w /app sca-agent:latest \
  python -m benchmark.generate_synthetic

# 2) (optional) Add public datasets you have downloaded locally
docker run --rm -v "<repo>/sca-agent:/app" -w /app sca-agent:latest \
  python -m benchmark.convert_ascad --input path/to/ASCAD.h5 --dataset-id ascad_fixedkey

# DPAv4 positive case (Zaid et al. preprocessed folder with mask+offsets):
docker run --rm -v "<repo>/sca-agent:/app" -v "<path>/DPAv4_dataset:/dpav4:ro" -w /app sca-agent:latest \
  python -m benchmark.convert_dpav4 --zaid-dir /dpav4 --dataset-id dpav4_rsm

# 3) Run the deterministic baselines (no API key needed)
docker run --rm -v "<repo>/sca-agent:/app" -w /app sca-agent:latest \
  python -m benchmark.run_benchmark --configs tool_only ml_tool --runs 1

# 4) Run the agent (needs LLM env vars); 20 runs per dataset for stability stats
docker run --rm -v "<repo>/sca-agent:/app" -w /app \
  -e LLM_API_KEY -e LLM_BASE_URL -e LLM_MODEL sca-agent:latest \
  python -m benchmark.run_benchmark --configs base kb tools kb_tools --runs 20

# 5) Aggregate into tables + plots
docker run --rm -v "<repo>/sca-agent:/app" -w /app sca-agent:latest \
  python -m benchmark.score
```

## Configurations

| Config | RAG | Action tools | LLM | Purpose |
|---|---|---|---|---|
| `tool_only` | - | - | no | deterministic ground-truth attack (recommended attack per dataset) |
| `ml_tool`   | - | - | no | deterministic ML detector (features + SCA-ML-RF) for the ML delta |
| `base`      | no | no | yes | agent, reasoning only (ablation floor) |
| `kb`        | yes | no | yes | + RAG knowledge base |
| `tools`     | no | yes | yes | + attack-execution tools |
| `kb_tools`  | yes | yes | yes | full agent |

## Metrics (from `score.py`)

- **Accuracy**: verdict == ground truth.
- **FPR / FNR**: positive class = "vulnerable".
- **Hallucination rate**: agent verdict disagrees with the deterministic tool verdict
  on the same dataset (Delta 1).
- **Mean latency / mean tokens**: efficiency (Delta 2).
- **Per-dataset accuracy** and **ML-vs-statistical** table (Delta 3).

## Datasets and ground truth

`generate_synthetic.py` produces two AES-S-box archetypes (universal H5 schema):

- **leaky** (`vulnerable=True`): a first-order data-dependent leak
  `coeff * HW(Sbox(pt[0] ^ key[0]))` across a window - detectable by TVLA, DPA, CPA, and ML.
- **masked** (`vulnerable=False`): a correctly-masked / non-leaking control where the only
  data-dependent activity is the uniform random mask (secret-independent), so no first- or
  higher-order statistic of the traces depends on the secret.

Each entry in `datasets/manifest.json` records `ground_truth.vulnerable`,
`recommended_attack`, `source`, `algorithm`, `hardware`, and generation `notes`.

### Validated behaviour

**Synthetic** (600 traces × 400 samples):
- TVLA (`tool_only`): 5/5 correct (leaky → vulnerable, masked → secure).
- CPA key recovery: leaky → recovers key byte `0x2b`, rank 0, TTD≈360, max|corr|≈0.92;
  masked → fails (rank ≈189, max|corr|≈0.18).

**Real ASCAD fixed-key** (masked ATMega8515, first-order **negative** control):
- TVLA: max|t|=2.88 < 4.5 → secure; CPA recovers no key byte (ranks far from 0).

**Real DPAv4 RSM** (Zaid preprocessed attack split, known-mask **positive** case):
- Uses the public RSM mask table + per-trace offsets; CPA hypothesis is
  `HW(Sbox(pt⊕guess) ⊕ mask[(offset+byte+shift)%16])` (shift=1 for this packaging).
- CPA byte 0: recovers `0x82`, rank 0, TTD=37, max|corr|≈0.81.
- TVLA on the masked intermediate HW-split: max|t|≈20.8 → leakage detected.

## Limitations / honest scope

- No live hardware; leakage is simulated with an explicit, documented model. Public-dataset
  converters (ASCAD, DPAv4) let you add real captures.
- The agent configs are not exercised in CI here (they need LLM credentials); the full
  deterministic tool path they depend on is validated.
- Converters use a Hamming-weight group split to make first-order TVLA/DPA meaningful on
  fixed-key public captures; set `--vulnerable` per the specific dataset variant.
- The `ml_tool` leakage decision uses the toolbox's existing `accuracy > 0.5` rule; the
  benchmark measures (rather than fixes) this behaviour.
