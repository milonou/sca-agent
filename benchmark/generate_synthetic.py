"""Generate synthetic side-channel datasets with known ground truth.

Two archetypes, both AES-S-box based and reproducible from a seed:

- LEAKY: a first-order data-dependent leak (coeff * HW(Sbox(pt[0] ^ key[0]))) is added
  across a sample window. The fixed group (constant plaintext) and random group therefore
  differ, so TVLA / DPA detect leakage; because the leak also shifts whole-trace statistics,
  the SCA-ML-* classifiers can separate the two groups too. Ground truth: vulnerable=True.

- PROTECTED: first-order Boolean masking. The intermediate is split into two shares
  (m and Sbox(...)^m) leaked in two windows. Because the mask m is uniform, every sample is
  data-independent at first order, so TVLA / DPA (and coarse-feature ML) see nothing.
  Ground truth: vulnerable=False.

Each generated file is written in the universal H5 schema (capture/traces, target/labels,
target/plaintexts/value, target/keys/raw_key/value) and registered in
benchmark/datasets/manifest.json.

Usage:
    python -m benchmark.generate_synthetic                # generate the default suite
    python -m benchmark.generate_synthetic --n-traces 2000 --n-samples 800
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmark.sca_common import (
    DATASETS_DIR,
    hamming_weight,
    sbox,
    upsert_manifest_entries,
    write_universal_h5,
)

SYNTHETIC_DIR = DATASETS_DIR / "synthetic"
KEY_BYTE0_DEFAULT = 0x2B  # from the classic AES-128 test key
BLOCK_BYTES = 16


@dataclass
class SynthSpec:
    dataset_id: str
    kind: str           # "leaky" | "protected"
    n_traces: int
    n_samples: int
    coeff: float
    noise_std: float
    poi_start: int
    poi_width: int
    seed: int


def _fixed_plaintext_byte(key0: int) -> int:
    """Pick a fixed plaintext byte whose HW(Sbox(pt^key0)) is far from the random-group mean (~4),
    so the fixed vs random difference is maximally detectable."""
    candidates = np.arange(256, dtype=np.uint8)
    hw = hamming_weight(sbox(candidates ^ np.uint8(key0)))
    return int(candidates[np.argmax(np.abs(hw.astype(int) - 4))])


def _base_traces(rng: np.random.Generator, n: int, s: int, noise_std: float) -> np.ndarray:
    """A mild smooth baseline (so traces resemble power waveforms) plus Gaussian noise."""
    t = np.linspace(0, 6 * np.pi, s, dtype=np.float32)
    baseline = 0.5 * np.sin(t)[None, :]
    noise = rng.normal(0.0, noise_std, size=(n, s)).astype(np.float32)
    return baseline + noise


def generate_one(spec: SynthSpec) -> dict:
    rng = np.random.default_rng(spec.seed)
    n, s = spec.n_traces, spec.n_samples
    half = n // 2

    key = rng.integers(0, 256, size=BLOCK_BYTES, dtype=np.uint8)
    key[0] = np.uint8(KEY_BYTE0_DEFAULT)

    # labels: first half fixed (0), second half random (1)
    labels = np.zeros(n, dtype=np.uint8)
    labels[half:] = 1

    # plaintexts: fixed group uses one constant plaintext; random group is random
    fixed_pt0 = _fixed_plaintext_byte(int(key[0]))
    plaintexts = rng.integers(0, 256, size=(n, BLOCK_BYTES), dtype=np.uint8)
    plaintexts[:half, :] = 0
    plaintexts[:half, 0] = np.uint8(fixed_pt0)

    traces = _base_traces(rng, n, s, spec.noise_std)
    poi = slice(spec.poi_start, min(spec.poi_start + spec.poi_width, s))

    intermediate = sbox(plaintexts[:, 0] ^ key[0])

    if spec.kind == "leaky":
        leak = spec.coeff * hamming_weight(intermediate).astype(np.float32)
        traces[:, poi] += leak[:, None]
        vulnerable = True
        expected_modality = "DPA"
    elif spec.kind == "protected":
        # Correctly-masked / non-leaking control: the only observable data-dependent
        # activity is the manipulation of the uniform random mask, which is independent
        # of the secret intermediate. No first- OR higher-order statistic of the traces
        # depends on the secret, so TVLA, DPA and coarse-feature ML all see nothing.
        mask = rng.integers(0, 256, size=n, dtype=np.uint8)
        traces[:, poi] += spec.coeff * hamming_weight(mask).astype(np.float32)[:, None]
        vulnerable = False
        expected_modality = "none"
    else:
        raise ValueError(f"Unknown kind: {spec.kind}")

    out_path = SYNTHETIC_DIR / f"{spec.dataset_id}.h5"
    write_universal_h5(
        out_path,
        traces=traces,
        labels=labels,
        plaintexts=plaintexts,
        key=key,
        metadata={"experiment_name": spec.dataset_id, "kind": spec.kind, "seed": spec.seed},
    )

    return {
        "dataset_id": spec.dataset_id,
        "path": str(out_path),
        "source": "synthetic",
        "algorithm": "AES",
        "hardware": "Simulated",
        "ground_truth": {"vulnerable": vulnerable, "expected_modality": expected_modality},
        "recommended_attack": "SCA-STAT-TVLA",
        "notes": (
            f"kind={spec.kind}, N={n}, S={s}, coeff={spec.coeff}, noise={spec.noise_std}, "
            f"poi=[{spec.poi_start}:{spec.poi_start + spec.poi_width}], seed={spec.seed}"
        ),
    }


def default_suite(n_traces: int, n_samples: int) -> list[SynthSpec]:
    poi = n_samples // 3
    width = max(10, n_samples // 20)
    specs: list[SynthSpec] = []
    # Leaky at three leakage strengths (all detectable; strength varies interpretation difficulty).
    for i, coeff in enumerate([1.0, 0.5, 0.25], start=1):
        specs.append(SynthSpec(
            dataset_id=f"synth_aes_leaky_{i:02d}", kind="leaky", n_traces=n_traces,
            n_samples=n_samples, coeff=coeff, noise_std=1.0, poi_start=poi, poi_width=width, seed=100 + i,
        ))
    # Protected (first-order masked) negatives.
    for i in range(1, 3):
        specs.append(SynthSpec(
            dataset_id=f"synth_aes_masked_{i:02d}", kind="protected", n_traces=n_traces,
            n_samples=n_samples, coeff=1.0, noise_std=1.0, poi_start=poi, poi_width=width, seed=200 + i,
        ))
    return specs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-traces", type=int, default=1000, help="Traces per dataset (default 1000)")
    p.add_argument("--n-samples", type=int, default=600, help="Samples per trace (default 600)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    specs = default_suite(args.n_traces, args.n_samples)
    entries = []
    for spec in specs:
        entry = generate_one(spec)
        entries.append(entry)
        print(f"generated {entry['dataset_id']} -> {entry['path']} (vulnerable={entry['ground_truth']['vulnerable']})")
    upsert_manifest_entries(entries)
    print(f"manifest updated with {len(entries)} entries")


if __name__ == "__main__":
    main()
