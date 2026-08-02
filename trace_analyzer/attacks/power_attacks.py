"""
Power analysis attack implementations.
"""

from trace_analyzer.core.logging_utils import setup_logger
from .base_attack import BaseAttack
import numpy as np
from trace_analyzer.attacks.attack_result import AttackResult
from trace_analyzer.utils.file_utils import get_path_or_fail

logger = setup_logger(__name__)

# AES S-box and Hamming-weight table for CPA key recovery.
_AES_SBOX = np.array([
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
], dtype=np.uint8)
_HW_TABLE = np.array([bin(x).count("1") for x in range(256)], dtype=np.float64)

class PowerAttack(BaseAttack):
    """Base class for power analysis attacks"""
    
    def __init__(self, config=None):
        super().__init__(config)
    
    def _get_attack_settings(self, attack_settings: dict, settings_key: str) -> dict:
        """Get attack-specific settings with fallback to empty dict."""
        return attack_settings.get(settings_key, {})

class SPAAttack(PowerAttack):
    """Simple Power Analysis attack"""
    
    def __init__(self, config=None):
        super().__init__(config)
        self.attack_type = "SCA-POWER-SPA"
        self.attack_label = "SPA"
    
    def execute(self):
        logger.info("Executing SPA attack")
        attack_settings, target_settings = self.get_settings()
        return self._spa_attack(attack_settings, target_settings)

    def _spa_attack(self, attack_settings, target_settings):
        """Perform a Simple Power Analysis attack."""
        logger.info("Performing SPA attack...")
        
        progress = self._prepare_progress()
        
        # Load H5 trace data
        try:
            trace_file = get_path_or_fail(target_settings, "trace_file", "Trace file")
        except Exception as e:
            progress.attack_failed(str(e))
            raise
        all_traces, labels, metadata_dict = self._load_h5_traces(trace_file, require_labels=True, progress=progress)
        
        # Use fixed traces for SPA analysis
        fixed_label = metadata_dict['fixed_label']
        traces_fixed = all_traces[labels == fixed_label]
        
        if traces_fixed.shape[0] == 0:
            progress.attack_failed("No fixed traces in H5")
            raise ValueError(f"H5 file must contain fixed traces (label={fixed_label}) for SPA.")

        logger.info(f"Fixed traces shape: {traces_fixed.shape}")
        
        # Perform SPA analysis
        mean_trace = np.mean(traces_fixed, axis=0)
        
        spa_settings = self._get_attack_settings(attack_settings, self.attack_type)
        std_dev_threshold = spa_settings.get('std_dev_threshold', 3.0)
        
        mean_of_mean = np.mean(mean_trace)
        std_of_mean = np.std(mean_trace)
        upper_bound = mean_of_mean + std_dev_threshold * std_of_mean
        points_of_interest = np.where(mean_trace > upper_bound)[0]
        
        leakage_detected = len(points_of_interest) > 0
        logger.info(f"Found {len(points_of_interest)} points of interest.")

        severity = "high" if leakage_detected else "low"
        metrics = [
            {"type": "points_of_interest_count", "value": int(len(points_of_interest))},
            {"type": "std_dev_threshold", "value": float(std_dev_threshold)}
        ]
        extra = {
            "points_of_interest": points_of_interest.tolist(),
        }
        progress.attack_completed_leakage(bool(leakage_detected), severity)
        return AttackResult(
            severity_level=severity,
            leakage_detected=bool(leakage_detected),
            metrics=metrics,
            extra=extra,
        ).to_dict()

class CPAAttack(PowerAttack):
    """Correlation Power Analysis attack"""
    
    def __init__(self, config=None):
        super().__init__(config)
        self.attack_type = "SCA-POWER-CPA"
        self.attack_label = "CPA"
    
    def execute(self):
        logger.info("Executing CPA attack")
        attack_settings, target_settings = self.get_settings()
        return self._cpa_attack(attack_settings, target_settings)

    @staticmethod
    def _correlate(hyp: np.ndarray, traces: np.ndarray) -> np.ndarray:
        """Pearson correlation between each key-hypothesis column and each trace sample.

        hyp: [N, G] hypothetical leakage per guess; traces: [N, S].
        Returns [G, S] correlation matrix.
        """
        hyp = hyp.astype(np.float64)
        traces = traces.astype(np.float64)
        hyp_c = hyp - hyp.mean(axis=0, keepdims=True)
        tr_c = traces - traces.mean(axis=0, keepdims=True)
        cov = hyp_c.T @ tr_c  # [G, S]
        hyp_ss = np.sqrt(np.sum(hyp_c ** 2, axis=0))  # [G]
        tr_ss = np.sqrt(np.sum(tr_c ** 2, axis=0))     # [S]
        denom = np.outer(hyp_ss, tr_ss)
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.where(denom > 0, cov / denom, 0.0)
        return corr

    def _cpa_attack(self, attack_settings, target_settings):
        """Perform a Correlation Power Analysis key-recovery attack.

        Runs the classic AES first-round S-box CPA: for each of the 256 candidate key-byte
        values, builds the Hamming-weight hypothesis HW(Sbox(plaintext_byte ^ guess)) and
        correlates it against every trace sample. The guess with the strongest correlation is
        the recovered key byte. When the true key is present in the H5, we also report key rank
        (guessing entropy) and traces-to-disclosure.
        """
        logger.info("Performing CPA attack...")

        progress = self._prepare_progress()

        try:
            trace_file = get_path_or_fail(target_settings, "trace_file", "Trace file")
        except Exception as e:
            progress.attack_failed(str(e))
            raise
        all_traces, _labels, metadata_dict = self._load_h5_traces(trace_file, require_labels=False, progress=progress)

        if "plaintexts" not in metadata_dict:
            msg = ("CPA key recovery requires plaintexts in the H5 file "
                   "(universal schema: target/plaintexts/value).")
            progress.attack_failed(msg)
            raise ValueError(msg)

        traces = np.asarray(all_traces)
        plaintexts = np.asarray(metadata_dict["plaintexts"])
        if plaintexts.ndim == 1:
            plaintexts = plaintexts[:, None]

        cpa_settings = self._get_attack_settings(attack_settings, self.attack_type)
        threshold = cpa_settings.get("correlation_threshold", 0.4)
        target_byte = int(cpa_settings.get("target_byte", 0))
        if target_byte >= plaintexts.shape[1]:
            target_byte = 0

        if traces.shape[0] != plaintexts.shape[0]:
            progress.attack_failed("Traces and plaintexts length mismatch")
            raise ValueError("Number of traces must match the number of plaintexts.")

        logger.info(f"Traces shape: {traces.shape}, targeting plaintext byte {target_byte}")

        pt_byte = plaintexts[:, target_byte].astype(np.uint8)
        guesses = np.arange(256, dtype=np.uint8)
        # Hypothesis matrix [N, 256]: HW(Sbox(pt ^ guess)) for every candidate key byte.
        # When DPAv4 RSM mask+offsets are present, use the known-mask intermediate
        # HW(Sbox(pt ^ guess) ^ mask[(offset + byte + shift) % 16]) — the standard
        # first-order attack against rotating S-box masking with a public mask table.
        sbox_out = _AES_SBOX[pt_byte[:, None] ^ guesses[None, :]]
        rsm_used = False
        if "mask" in metadata_dict and "offsets" in metadata_dict:
            mask_table = np.asarray(metadata_dict["mask"], dtype=np.uint8).flatten()
            offsets = np.asarray(metadata_dict["offsets"], dtype=np.uint8).flatten()
            if len(offsets) != traces.shape[0]:
                progress.attack_failed("RSM offsets length mismatch")
                raise ValueError("Number of RSM offsets must match the number of traces.")
            if len(mask_table) < 16:
                progress.attack_failed("RSM mask table must have 16 entries")
                raise ValueError("RSM mask table must contain 16 bytes.")
            shift = int(cpa_settings.get(
                "rsm_mask_shift",
                metadata_dict.get("rsm_mask_shift", 0),
            ))
            share_idx = (offsets.astype(np.int16) + target_byte + shift) % 16
            mask_share = mask_table[share_idx]  # [N]
            sbox_out = np.bitwise_xor(sbox_out, mask_share[:, None])
            rsm_used = True
            logger.info(f"CPA using RSM known-mask hypothesis (shift={shift})")
        hyp = _HW_TABLE[sbox_out]  # [N, 256]

        corr = self._correlate(hyp, traces)          # [256, S]
        guess_scores = np.max(np.abs(corr), axis=1)  # [256]
        ranking = np.argsort(guess_scores)[::-1]     # best-first
        recovered_key_byte = int(ranking[0])
        max_correlation = float(guess_scores[recovered_key_byte])

        metrics = [
            {"type": "max_correlation", "value": max_correlation},
            {"type": "correlation_threshold", "value": float(threshold)},
            {"type": "recovered_key_byte", "value": recovered_key_byte},
            {"type": "target_byte", "value": target_byte},
            {"type": "rsm_known_mask", "value": int(rsm_used)},
        ]
        extra = {"recovered_key_byte_hex": f"0x{recovered_key_byte:02x}", "rsm_known_mask": rsm_used}

        # If the true key is available, report key rank / guessing entropy / traces-to-disclosure.
        correct_recovery = None
        if "key" in metadata_dict:
            key = np.asarray(metadata_dict["key"]).astype(np.uint8).flatten()
            if target_byte < len(key):
                correct_key_byte = int(key[target_byte])
                key_rank = int(np.where(ranking == correct_key_byte)[0][0])
                correct_recovery = key_rank == 0
                ttd = self._traces_to_disclosure(hyp, traces, correct_key_byte)
                metrics.extend([
                    {"type": "correct_key_byte", "value": correct_key_byte},
                    {"type": "key_rank", "value": key_rank},
                    {"type": "guessing_entropy", "value": key_rank},
                    {"type": "traces_to_disclosure", "value": ttd if ttd is not None else -1},
                ])
                extra["correct_key_byte_hex"] = f"0x{correct_key_byte:02x}"
                extra["key_recovered"] = bool(correct_recovery)

        # Leakage is detected if a candidate stands out above threshold; if we know the key,
        # successful recovery is the stronger evidence.
        leakage_detected = bool(max_correlation > threshold) or bool(correct_recovery)
        severity = "high" if leakage_detected else "low"
        logger.info(f"CPA best guess=0x{recovered_key_byte:02x}, max|corr|={max_correlation:.4f}")

        progress.attack_completed_leakage(bool(leakage_detected), severity)
        return AttackResult(
            severity_level=severity,
            leakage_detected=bool(leakage_detected),
            metrics=metrics,
            extra=extra,
        ).to_dict()

    def _traces_to_disclosure(self, hyp: np.ndarray, traces: np.ndarray, correct_key: int, steps: int = 10):
        """Smallest trace count (over `steps` checkpoints) at which the correct key byte ranks first."""
        n = traces.shape[0]
        checkpoints = np.linspace(max(20, n // steps), n, steps, dtype=int)
        for count in checkpoints:
            corr = self._correlate(hyp[:count], traces[:count])
            scores = np.max(np.abs(corr), axis=1)
            if int(np.argmax(scores)) == correct_key:
                return int(count)
        return None

class DPAAttack(PowerAttack):
    """Differential Power Analysis attack"""
    
    def __init__(self, config=None):
        super().__init__(config)
        self.attack_type = "SCA-POWER-DPA"
        self.attack_label = "DPA"
    
    def execute(self):
        logger.info("Executing DPA attack")
        attack_settings, target_settings = self.get_settings()
        return self._dpa_attack(attack_settings, target_settings)

    def _dpa_attack(self, attack_settings, target_settings):
        """Perform a Differential Power Analysis attack."""
        logger.info("Performing DPA attack...")

        progress = self._prepare_progress()

        # Load H5 trace data
        try:
            trace_file = get_path_or_fail(target_settings, "trace_file", "Trace file")
        except Exception as e:
            progress.attack_failed(str(e))
            raise
        all_traces, labels, metadata_dict = self._load_h5_traces(trace_file, require_labels=True, progress=progress)
        
        # Split traces based on labels for DPA analysis
        fixed_label = metadata_dict['fixed_label']
        random_label = metadata_dict['random_label']
        group1_traces = all_traces[labels == fixed_label]
        group2_traces = all_traces[labels == random_label]

        if group1_traces.shape[0] == 0:
            logger.warning(f"No fixed traces found in the H5 file (label={fixed_label}).")
        if group2_traces.shape[0] == 0:
            logger.warning(f"No random traces found in the H5 file (label={random_label}).")
        if group1_traces.shape[0] == 0 or group2_traces.shape[0] == 0:
            progress.attack_failed("Missing fixed/random groups in H5")
            raise ValueError(f"H5 file must contain both fixed (label={fixed_label}) and random (label={random_label}) traces for DPA.")

        logger.info(f"Group 1 traces shape: {group1_traces.shape}, Group 2 traces shape: {group2_traces.shape}")
        
        # Calculate the difference of means
        mean_group1 = np.mean(group1_traces, axis=0)
        mean_group2 = np.mean(group2_traces, axis=0)
        difference_trace = np.abs(mean_group1 - mean_group2)
        
        max_difference = np.max(difference_trace)
        
        dpa_settings = self._get_attack_settings(attack_settings, self.attack_type)
        threshold = dpa_settings.get('difference_threshold', 0.5)
        
        leakage_detected = max_difference > threshold
        logger.info(f"Maximum difference of means found: {max_difference:.4f}")

        severity = "high" if leakage_detected else "low"
        metrics = [
            {"type": "max_difference", "value": float(max_difference)},
            {"type": "difference_threshold", "value": float(threshold)}
        ]
        progress.attack_completed_leakage(bool(leakage_detected), severity)
        return AttackResult(
            severity_level=severity,
            leakage_detected=bool(leakage_detected),
            metrics=metrics,
        ).to_dict()