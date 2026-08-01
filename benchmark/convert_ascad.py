"""Convert an ASCAD dataset into the universal H5 schema for the benchmark.

ASCAD (https://github.com/ANSSI-FR/ASCAD) ships as an HDF5 with groups
`Profiling_traces` and `Attack_traces`, each holding `traces` and a structured
`metadata` array with `plaintext`, `key`, `masks`, `desync` fields. ASCAD is a
*masked* AES implementation, so at first order it should NOT leak - it is a good
real-world NEGATIVE case for TVLA/DPA (note: deep-learning profiling can still
break it, which is out of scope for this leakage-detection benchmark).

Because ASCAD has no fixed/random capture, we build a valid first-order leakage
test by labeling traces via the Hamming weight of the targeted S-box output:
HW <= 3 -> group 0, HW >= 5 -> group 1 (HW == 4 dropped). If the implementation
leaked HW at first order, the group means would differ (TVLA/DPA); for masked
ASCAD they should not.

Usage:
    python -m benchmark.convert_ascad --input path/to/ASCAD.h5 --dataset-id ascad_fixedkey
    python -m benchmark.convert_ascad --input ASCAD.h5 --byte 2 --limit 20000 --vulnerable false
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benchmark.sca_common import (
    DATASETS_DIR,
    hamming_weight,
    sbox,
    upsert_manifest_entries,
    write_universal_h5,
)

PUBLIC_DIR = DATASETS_DIR / "public"


def _hw_split_labels(intermediate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels, keep_mask): label 0 for HW<=3, 1 for HW>=5, drop HW==4."""
    hw = hamming_weight(intermediate).astype(int)
    keep = hw != 4
    labels = np.where(hw[keep] >= 5, 1, 0).astype(np.uint8)
    return labels, keep


def convert(input_path: Path, dataset_id: str, byte: int, limit: int, vulnerable: bool) -> dict:
    import h5py

    with h5py.File(input_path, "r") as f:
        group_name = "Attack_traces" if "Attack_traces" in f else "Profiling_traces"
        if group_name not in f:
            raise ValueError(f"{input_path} has neither Attack_traces nor Profiling_traces.")
        g = f[group_name]
        traces = np.array(g["traces"][:limit], dtype=np.float32)
        meta = g["metadata"][:limit]
        plaintext = np.array([m["plaintext"] for m in meta], dtype=np.uint8)[:, :16]
        key = np.array([m["key"] for m in meta], dtype=np.uint8)[:, :16]

    intermediate = sbox(plaintext[:, byte] ^ key[:, byte])
    labels, keep = _hw_split_labels(intermediate)
    traces = traces[keep]
    plaintext = plaintext[keep]

    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PUBLIC_DIR / f"{dataset_id}.h5"
    write_universal_h5(
        out_path,
        traces=traces,
        labels=labels,
        plaintexts=plaintext,
        key=key[0],
        metadata={"experiment_name": dataset_id, "source": "ASCAD", "target_byte": byte},
    )

    return {
        "dataset_id": dataset_id,
        "path": str(out_path),
        "source": "ascad",
        "algorithm": "AES",
        "hardware": "ATMega8515 (ASCAD)",
        "ground_truth": {"vulnerable": vulnerable, "expected_modality": "DPA" if vulnerable else "none"},
        "recommended_attack": "SCA-STAT-TVLA",
        "notes": f"ASCAD byte={byte}, {len(labels)} traces after HW-split (masked -> first-order secure)",
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True, help="Path to ASCAD .h5")
    p.add_argument("--dataset-id", default="ascad", help="Manifest dataset_id / output filename stem")
    p.add_argument("--byte", type=int, default=2, help="Target key/plaintext byte (ASCAD default: 2)")
    p.add_argument("--limit", type=int, default=20000, help="Max traces to read")
    p.add_argument("--vulnerable", default="false", choices=["true", "false"],
                   help="Ground-truth first-order vulnerability (ASCAD is masked -> false)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"ASCAD file not found: {args.input}")
    entry = convert(args.input, args.dataset_id, args.byte, args.limit, args.vulnerable == "true")
    upsert_manifest_entries([entry])
    print(f"converted {entry['dataset_id']} -> {entry['path']} (vulnerable={entry['ground_truth']['vulnerable']})")


if __name__ == "__main__":
    main()
