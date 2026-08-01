"""Convert a DPAcontest v4 capture into the universal H5 schema for the benchmark.

DPAcontest v4 (http://www.dpacontest.org/v4/) is distributed in several formats
(Riscure .trs, MATLAB, per-trace files). Rather than hard-code one loader, this
converter reads a normalized intermediate file that you prepare once: either

  * an .npz with arrays  traces [N,S] (float), plaintext [N,16] (uint8),
    and optionally key [16] (uint8); or
  * an .h5 with datasets  traces, plaintext, and optionally key
    (dataset names overridable via --traces-key/--plaintext-key/--key-key).

Labels are built by the Hamming weight of the targeted S-box output
(HW<=3 -> group 0, HW>=5 -> group 1, HW==4 dropped), giving a valid first-order
leakage test. The commonly used DPAv4 (RSM) exhibits exploitable first-order
leakage in practice, so the default ground truth is vulnerable=True.

Usage:
    python -m benchmark.convert_dpav4 --input dpav4.npz --dataset-id dpav4_rsm
    python -m benchmark.convert_dpav4 --input dpav4.h5 --traces-key traces --plaintext-key pt --byte 0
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


def _load_source(input_path: Path, traces_key: str, plaintext_key: str, key_key: str, limit: int):
    suffix = input_path.suffix.lower()
    if suffix == ".npz":
        data = np.load(input_path, allow_pickle=False)
        traces = np.asarray(data[traces_key], dtype=np.float32)[:limit]
        plaintext = np.asarray(data[plaintext_key], dtype=np.uint8)[:limit]
        key = np.asarray(data[key_key], dtype=np.uint8) if key_key in data else None
        return traces, plaintext, key
    if suffix in (".h5", ".hdf5"):
        import h5py
        with h5py.File(input_path, "r") as f:
            traces = np.array(f[traces_key][:limit], dtype=np.float32)
            plaintext = np.array(f[plaintext_key][:limit], dtype=np.uint8)
            key = np.array(f[key_key][:]) if key_key in f else None
        return traces, plaintext, key
    raise ValueError(f"Unsupported source format '{suffix}'. Use .npz or .h5.")


def _hw_split_labels(intermediate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hw = hamming_weight(intermediate).astype(int)
    keep = hw != 4
    labels = np.where(hw[keep] >= 5, 1, 0).astype(np.uint8)
    return labels, keep


def convert(input_path: Path, dataset_id: str, byte: int, key_byte_value: int,
            traces_key: str, plaintext_key: str, key_key: str, limit: int, vulnerable: bool) -> dict:
    traces, plaintext, key = _load_source(input_path, traces_key, plaintext_key, key_key, limit)
    if plaintext.ndim == 1:
        plaintext = plaintext[:, None]

    k = int(key[byte]) if key is not None and np.ndim(key) >= 1 and len(key) > byte else key_byte_value
    intermediate = sbox(plaintext[:, byte] ^ np.uint8(k))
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
        key=(key if key is not None else np.full(16, k, dtype=np.uint8)),
        metadata={"experiment_name": dataset_id, "source": "DPAcontest_v4", "target_byte": byte},
    )

    return {
        "dataset_id": dataset_id,
        "path": str(out_path),
        "source": "dpav4",
        "algorithm": "AES",
        "hardware": "Atmel (DPAcontest v4)",
        "ground_truth": {"vulnerable": vulnerable, "expected_modality": "DPA" if vulnerable else "none"},
        "recommended_attack": "SCA-STAT-TVLA",
        "notes": f"DPAv4 byte={byte}, {len(labels)} traces after HW-split",
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True, help="Path to normalized .npz or .h5")
    p.add_argument("--dataset-id", default="dpav4", help="Manifest dataset_id / output filename stem")
    p.add_argument("--byte", type=int, default=0, help="Target byte index")
    p.add_argument("--key-byte-value", type=int, default=0, help="Key byte value if no key array present")
    p.add_argument("--traces-key", default="traces")
    p.add_argument("--plaintext-key", default="plaintext")
    p.add_argument("--key-key", default="key")
    p.add_argument("--limit", type=int, default=20000)
    p.add_argument("--vulnerable", default="true", choices=["true", "false"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"DPAv4 source not found: {args.input}")
    entry = convert(
        args.input, args.dataset_id, args.byte, args.key_byte_value,
        args.traces_key, args.plaintext_key, args.key_key, args.limit, args.vulnerable == "true",
    )
    upsert_manifest_entries([entry])
    print(f"converted {entry['dataset_id']} -> {entry['path']} (vulnerable={entry['ground_truth']['vulnerable']})")


if __name__ == "__main__":
    main()
