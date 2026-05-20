"""
Statistical side-channel attacks implementation (refactored).
"""

import numpy as np
from scipy.stats import ttest_ind
from trace_analyzer.attacks.base_attack import BaseAttack
from trace_analyzer.core.logging_utils import setup_logger
from trace_analyzer.core.config import ATTACKS
from trace_analyzer.attacks.attack_result import AttackResult
from trace_analyzer.utils.file_utils import get_path_or_fail

logger = setup_logger(__name__)


class StatisticalAttackBase(BaseAttack):
    """Base class for statistical side-channel attacks with trace loading helpers."""

    @staticmethod
    def _align_groups_cross_correlation(group_fixed: np.ndarray, group_random: np.ndarray):
        """Align random group to fixed group using mean-trace cross-correlation (non-circular).

        Returns:
            (fixed_aligned, random_aligned, alignment_stats)

        Notes:
            We intentionally do NOT use circular shifts (np.roll) because that wraps samples from the
            end to the start (or vice versa) and can create artificial differences. Instead we keep
            only the overlapping region between fixed and shifted-random.
        """
        mean_fixed = np.mean(group_fixed, axis=0)
        mean_rand = np.mean(group_random, axis=0)

        correlation = np.correlate(mean_rand, mean_fixed, mode="full")
        lags = np.arange(-len(mean_fixed) + 1, len(mean_fixed))
        estimated_shift = int(lags[np.argmax(correlation)])

        # Previous behavior used: np.roll(group_random, shift=-estimated_shift, axis=1)
        # Here we compute the equivalent non-circular overlap-only alignment.
        n_samples = int(group_fixed.shape[1])
        applied_shift = -estimated_shift  # shift applied to random to align to fixed

        if applied_shift == 0:
            fixed_slice = slice(0, n_samples)
            rand_slice = slice(0, n_samples)
            logger.info("No alignment needed")
        elif applied_shift > 0:
            # Random shifted RIGHT by applied_shift: aligned_random[:, applied_shift:] = random[:, :n-applied_shift]
            fixed_slice = slice(applied_shift, n_samples)
            rand_slice = slice(0, n_samples - applied_shift)
            logger.info(f"Applied alignment shift: {estimated_shift} (non-circular, dropping first {applied_shift} samples)")
        else:
            # Random shifted LEFT by -applied_shift: aligned_random[:, :n-k] = random[:, k:]
            k = -applied_shift
            fixed_slice = slice(0, n_samples - k)
            rand_slice = slice(k, n_samples)
            logger.info(f"Applied alignment shift: {estimated_shift} (non-circular, dropping last {k} samples)")

        group_fixed_aligned = group_fixed[:, fixed_slice]
        group_random_aligned = group_random[:, rand_slice]

        alignment_stats = {
            "method": "cross_correlation",
            "estimated_shift": estimated_shift,
            "applied_shift": applied_shift,
            "fixed_slice": [int(fixed_slice.start or 0), int(fixed_slice.stop or n_samples)],
            "random_slice": [int(rand_slice.start or 0), int(rand_slice.stop or n_samples)],
            "effective_samples": int(group_fixed_aligned.shape[1]),
            "correlation_peak": float(np.max(correlation)),
            "original_correlation": float(np.corrcoef(mean_fixed, mean_rand)[0, 1]),
            "aligned_correlation": float(
                np.corrcoef(
                    np.mean(group_fixed_aligned, axis=0),
                    np.mean(group_random_aligned, axis=0),
                )[0, 1]
            ),
        }

        return group_fixed_aligned, group_random_aligned, alignment_stats


class TVLAAttack(StatisticalAttackBase):
    """Implementation of TVLA statistical attack."""

    def execute(self):
        logger.info("Executing TVLA attack")
        attack_settings, target_settings = self.get_settings()
        return self._run(attack_settings, target_settings)

    def _run(self, attack_settings, target_settings):
        progress = self._prepare_progress()

        try:
            trace_file = get_path_or_fail(target_settings, "trace_file", "Trace file")
            traces, labels, metadata_dict = self._load_h5_traces(trace_file, require_labels=True, progress=progress)
            fixed_label = metadata_dict.get("fixed_label", 0)
            random_label = metadata_dict.get("random_label", 1)
            traces_fixed, traces_rand = self._split_fixed_random_groups(traces, labels, fixed_label, random_label)
            logger.info(f"Fixed traces: {traces_fixed.shape}, Random traces: {traces_rand.shape}")

            tvla_settings = attack_settings.get("SCA-STAT-TVLA", {})
            threshold = float(tvla_settings.get("threshold", ATTACKS["SETTINGS"]["SCA-STAT-TVLA"]["threshold"]))
            alpha = float(tvla_settings.get("alpha", ATTACKS["SETTINGS"]["SCA-STAT-TVLA"].get("alpha", 0.05)))
            use_bonferroni = bool(tvla_settings.get("use_bonferroni", ATTACKS["SETTINGS"]["SCA-STAT-TVLA"].get("use_bonferroni", True)))

            # --- Statistical test (Welch t-test) ---
            # TVLA leakage decision is based on p-values (optionally Bonferroni-corrected) vs alpha.
            t_values, p_values = ttest_ind(traces_fixed, traces_rand, axis=0, equal_var=False)
            # t_values = np.nan_to_num(np.array(t_values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
            # p_values = np.nan_to_num(np.array(p_values, dtype=float), nan=1.0, posinf=1.0, neginf=1.0)

            # Plot TVLA t-values in a notebook-friendly way, but normalized to reduce the "huge |t|"
            # effect that comes purely from large N.
            #
            # Normalization: t_norm = t * sqrt(1/n_fixed + 1/n_random)
            # This behaves like an effect-size scale (related to Cohen's d) and is much less sensitive to N.
            try:
                from IPython import get_ipython  # type: ignore
                if get_ipython() is not None:
                    import matplotlib.pyplot as plt  # type: ignore

                    n_f = max(int(traces_fixed.shape[0]), 1)
                    n_r = max(int(traces_rand.shape[0]), 1)
                    norm_factor = float(np.sqrt((1.0 / abs(n_f)) + (1.0 / abs(n_r))))
                    t_norm = np.abs(np.array(t_values, dtype=float)) * norm_factor

                    plt.figure(figsize=(10, 3))
                    # plt.plot(t_norm, linewidth=0.8, label="|t|")
                    plt.plot(np.abs(np.array(t_values, dtype=float)), linewidth=0.8, label="|t|")

                    # Show the user-provided threshold in the same normalized units (display only).
                    try:
                        plt.axhline(
                            float(threshold),
                            color="r",
                            linestyle="--",
                            linewidth=1.0,
                            label="threshold",
                        )
                    except Exception:
                        pass

                    plt.title("TVLA Results (Welch t-values)")
                    plt.xlabel("Time samples")
                    plt.ylabel("|t|")
                    plt.legend()
                    plt.tight_layout()
                    plt.show()
            except Exception:
                pass

            m = int(p_values.shape[0])
            min_p_uncorrected = float(np.min(p_values)) if m > 0 else 1.0
            if use_bonferroni and m > 0:
                p_values_used = np.minimum(p_values * float(m), 1.0)
            else:
                p_values_used = p_values

            min_p_value = float(np.min(p_values_used)) if m > 0 else 1.0
            leaking_points = np.where(p_values_used < alpha)[0]
            leakage_detected = leaking_points.size > 0

            max_abs_t_value = float(np.max(np.abs(t_values))) if t_values.size > 0 else 0.0
            ratio_to_threshold = (max_abs_t_value / float(threshold)) if float(threshold) > 0 else float("inf")

            # Severity based on *fraction* of leaking points (as requested):
            # - high: leaking points > 2/3 of all samples
            # - medium: leaking points in [1/3, 2/3]
            # - low: leaking points == 0 (and we treat <1/3 as low as well)
            m = int(p_values_used.shape[0])
            leak_count = int(leaking_points.size)
            leak_frac = (float(leak_count) / float(m)) if m > 0 else 0.0

            if leak_count == 0:
                severity = "low"
            elif leak_frac > (2.0 / 3.0):
                severity = "high"
            elif leak_frac >= (1.0 / 3.0):
                severity = "medium"
            else:
                severity = "low"

            logger.info(
                "TVLA completed. "
                f"min_p={min_p_value:.3e} (uncorrected={min_p_uncorrected:.3e}, bonferroni={bool(use_bonferroni)}), "
                f"Leakage={leakage_detected}, leaking_points={int(leaking_points.size)}, "
                f"max_abs_t={max_abs_t_value:.4f}"
            )

            metrics = [
                {"type": "max_abs_t_value", "value": max_abs_t_value},
                {"type": "threshold", "value": float(threshold)},
                {"type": "max_abs_t_over_threshold", "value": float(ratio_to_threshold)},
                {"type": "num_leaking_points", "value": int(leaking_points.size)},
                {"type": "alpha", "value": float(alpha)},
                {"type": "bonferroni_enabled", "value": bool(use_bonferroni)},
                {"type": "min_p_value", "value": float(min_p_value)},
                {"type": "min_p_value_uncorrected", "value": float(min_p_uncorrected)},
                {"type": "m_tests", "value": int(m)},
            ]
            extra = {
                "fixed_label": int(fixed_label),
                "random_label": int(random_label),
                "num_fixed_traces": int(traces_fixed.shape[0]),
                "num_random_traces": int(traces_rand.shape[0]),
            }
            progress.attack_completed_leakage(leakage_detected, severity)
            return AttackResult(severity, leakage_detected, metrics, extra).to_dict()

        except Exception as e:
            logger.error(f"TVLA attack failed: {e}")
            progress.attack_failed(str(e))
            raise
