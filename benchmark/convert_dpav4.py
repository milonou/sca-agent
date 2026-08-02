"""Convert a DPAcontest v4 capture into the universal H5 schema for the benchmark.

Supports three inputs:

1. Normalized .npz with arrays ``traces``, ``plaintext``, optional ``key``,
   and for RSM known-mask CPA also ``mask`` [16] and ``offsets`` [N].
2. Normalized .h5 with the same dataset names (overridable via CLI).
3. The widely used Zaid et al. preprocessed folder
   (``profiling_*_dpav4.npy`` / ``attack_*_dpav4.npy`` + ``key.npy`` + ``mask.npy``).
   Only the attack split carries per-trace offsets, so that split is used for the
   known-mask positive case.

DPAv4 RSM has a *public* 16-byte mask table; with known per-trace offsets the
standard first-order attack uses
``HW(Sbox(pt[b] ^ guess) ^ mask[(offset + b + shift) % 16])``.
The Zaid attack-set labels match ``shift=1`` for byte 0.

Usage:
    python -m benchmark.convert_dpav4 --zaid-dir path/to/DPAv4_dataset --dataset-id dpav4_rsm
    python -m benchmark.convert_dpav4 --input dpav4.npz --dataset-id dpav4_rsm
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
    hw = hamming_weight(intermediate).astype(int)
    keep = hw != 4
    labels = np.where(hw[keep] >= 5, 1, 0).astype(np.uint8)
    return labels, keep


def _load_source(input_path: Path, traces_key: str, plaintext_key: str, key_key: str, limit: int):
    suffix = input_path.suffix.lower()
    mask = offsets = None
    if suffix == ".npz":
        data = np.load(input_path, allow_pickle=False)
        traces = np.asarray(data[traces_key], dtype=np.float32)[:limit]
        plaintext = np.asarray(data[plaintext_key], dtype=np.uint8)[:limit]
        key = np.asarray(data[key_key], dtype=np.uint8) if key_key in data else None
        if "mask" in data:
            mask = np.asarray(data["mask"], dtype=np.uint8)
        if "offsets" in data:
            offsets = np.asarray(data["offsets"], dtype=np.uint8)[:limit]
        return traces, plaintext, key, mask, offsets
    if suffix in (".h5", ".hdf5"):
        import h5py
        with h5py.File(input_path, "r") as f:
            traces = np.array(f[traces_key][:limit], dtype=np.float32)
            plaintext = np.array(f[plaintext_key][:limit], dtype=np.uint8)
            key = np.array(f[key_key][:]) if key_key in f else None
            mask = np.array(f["mask"][:], dtype=np.uint8) if "mask" in f else None
            offsets = np.array(f["offsets"][:limit], dtype=np.uint8) if "offsets" in f else None
        return traces, plaintext, key, mask, offsets
    raise ValueError(f"Unsupported source format '{suffix}'. Use .npz or .h5.")


def load_zaid_dir(zaid_dir: Path, use_split: str = "attack") -> tuple:
    """Load the Zaid et al. preprocessed DPAv4.2 npy folder.

    The attack split includes per-trace offsets required for known-mask CPA.
    """
    zaid_dir = Path(zaid_dir)
    key = np.load(zaid_dir / "key.npy").astype(np.uint8)
    mask = np.load(zaid_dir / "mask.npy").astype(np.uint8)

    if use_split == "attack":
        traces = np.load(zaid_dir / "attack_traces_dpav4.npy").astype(np.float32)
        plaintext = np.load(zaid_dir / "attack_plaintext_dpav4.npy").astype(np.uint8)
        offsets = np.load(zaid_dir / "attack_offset_dpav4.npy").astype(np.uint8)[:, 0]
    elif use_split == "profiling":
        traces = np.load(zaid_dir / "profiling_traces_dpav4.npy").astype(np.float32)
        plaintext = np.load(zaid_dir / "profiling_plaintext_dpav4.npy").astype(np.uint8)
        offsets = None  # not shipped in the Zaid packaging
    else:
        raise ValueError("use_split must be 'attack' or 'profiling'")

    return traces, plaintext, key, mask, offsets


def convert(
    input_path: Path | None,
    dataset_id: str,
    byte: int,
    key_byte_value: int,
    traces_key: str,
    plaintext_key: str,
    key_key: str,
    limit: int,
    vulnerable: bool,
    zaid_dir: Path | None = None,
    rsm_mask_shift: int = 1,
) -> dict:
    if zaid_dir is not None:
        traces, plaintext, key, mask, offsets = load_zaid_dir(zaid_dir, use_split="attack")
        traces = traces[:limit]
        plaintext = plaintext[:limit]
        if offsets is not None:
            offsets = offsets[:limit]
    else:
        if input_path is None:
            raise ValueError("Either --input or --zaid-dir is required")
        traces, plaintext, key, mask, offsets = _load_source(
            input_path, traces_key, plaintext_key, key_key, limit
        )

    if plaintext.ndim == 1:
        plaintext = plaintext[:, None]

    k = int(key[byte]) if key is not None and np.ndim(key) >= 1 and len(key) > byte else key_byte_value

    # Label by the intermediate the CPA will actually attack.
    if mask is not None and offsets is not None:
        share_idx = (offsets.astype(np.int16) + byte + rsm_mask_shift) % 16
        intermediate = sbox(plaintext[:, byte] ^ np.uint8(k)) ^ mask[share_idx]
        notes_extra = f", RSM known-mask shift={rsm_mask_shift}"
    else:
        intermediate = sbox(plaintext[:, byte] ^ np.uint8(k))
        notes_extra = ""

    labels, keep = _hw_split_labels(intermediate)
    traces = traces[keep]
    plaintext = plaintext[keep]
    if offsets is not None:
        offsets = np.asarray(offsets)[keep]

    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PUBLIC_DIR / f"{dataset_id}.h5"
    write_universal_h5(
        out_path,
        traces=traces,
        labels=labels,
        plaintexts=plaintext,
        key=(key if key is not None else np.full(16, k, dtype=np.uint8)),
        mask=mask,
        offsets=offsets,
        rsm_mask_shift=rsm_mask_shift,
        metadata={
            "experiment_name": dataset_id,
            "source": "DPAcontest_v4",
            "target_byte": byte,
            "rsm_mask_shift": rsm_mask_shift,
        },
    )

    return {
        "dataset_id": dataset_id,
        "path": str(out_path),
        "source": "dpav4",
        "algorithm": "AES",
        "hardware": "Atmel ATMega-163 (DPAcontest v4 RSM)",
        "ground_truth": {
            "vulnerable": vulnerable,
            "expected_modality": "CPA" if vulnerable else "none",
        },
        "recommended_attack": "SCA-POWER-CPA",
        "notes": (
            f"DPAv4 byte={byte}, {len(labels)} traces after HW-split"
            f"{notes_extra}; known-mask RSM first-order CPA positive case"
        ),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=None, help="Path to normalized .npz or .h5")
    p.add_argument("--zaid-dir", type=Path, default=None, help="Path to Zaid DPAv4_dataset/ npy folder")
    p.add_argument("--dataset-id", default="dpav4_rsm", help="Manifest dataset_id / output filename stem")
    p.add_argument("--byte", type=int, default=0, help="Target byte index")
    p.add_argument("--key-byte-value", type=int, default=0, help="Key byte value if no key array present")
    p.add_argument("--traces-key", default="traces")
    p.add_argument("--plaintext-key", default="plaintext")
    p.add_argument("--key-key", default="key")
    p.add_argument("--limit", type=int, default=20000)
    p.add_argument("--rsm-mask-shift", type=int, default=1,
                   help="Share index = (offset + byte + shift) %% 16 (Zaid attack labels use 1)")
    p.add_argument("--vulnerable", default="true", choices=["true", "false"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.zaid_dir is None and (args.input is None or not args.input.exists()):
        raise FileNotFoundError("Provide --zaid-dir or an existing --input file")
    if args.zaid_dir is not None and not args.zaid_dir.exists():
        raise FileNotFoundError(f"Zaid dir not found: {args.zaid_dir}")

    entry = convert(
        input_path=args.input,
        dataset_id=args.dataset_id,
        byte=args.byte,
        key_byte_value=args.key_byte_value,
        traces_key=args.traces_key,
        plaintext_key=args.plaintext_key,
        key_key=args.key_key,
        limit=args.limit,
        vulnerable=args.vulnerable == "true",
        zaid_dir=args.zaid_dir,
        rsm_mask_shift=args.rsm_mask_shift,
    )
    upsert_manifest_entries([entry])
    print(f"converted {entry['dataset_id']} -> {entry['path']} (vulnerable={entry['ground_truth']['vulnerable']})")
    print(f"notes: {entry['notes']}")


if __name__ == "__main__":
    main()
