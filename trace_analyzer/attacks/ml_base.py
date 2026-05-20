import logging
import os
from datetime import datetime
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score
from trace_analyzer.attacks.base_attack import BaseAttack
from trace_analyzer.ui.progress_wrapper import ProgressWrapper
from trace_analyzer.utils.file_utils import load_features_dataset
from trace_analyzer.utils.path_utils import get_models_dir
from trace_analyzer.utils.model_io import ModelIO
from trace_analyzer.attacks.attack_result import AttackResult
from trace_analyzer.machine_learning.training.training import AttackTrainer
from trace_analyzer.core.config import PATHS

logger = logging.getLogger(__name__)


class MLAttackBase(BaseAttack):
    """Shared helpers for supervised ML attacks to avoid duplication."""

    attack_label: str = "ML Attack"
    framework: str = "sklearn"
    train_fn: str = ""
    test_fn: str = ""
    default_model_name: str = "default_model.pkl"

    def execute(self):
        logger.info("Executing %s attack", self.attack_label)
        attack_settings, target_settings = self.get_settings()
        progress = self._prepare_progress()

        try:
            leakage, leakage_metrics = self._perform_attack(attack_settings, target_settings, progress)
        except Exception as e:
            progress.attack_failed(str(e))
            raise

        leak_keys_to_exclude = {"severity_level", "leakage_detected", "impact_description", "metrics"}
        extra_leakage = {k: v for k, v in leakage.items() if k not in leak_keys_to_exclude}

        metric_entries: List[Dict[str, Any]] = []
        if isinstance(leakage_metrics, dict):
            nested = leakage_metrics.get("metrics")
            if isinstance(nested, list) and all(isinstance(item, dict) and "type" in item and "value" in item for item in nested):
                metric_entries.extend({"type": str(item["type"]), "value": item["value"]} for item in nested)
            else:
                for key, value in leakage_metrics.items():
                    if key == "metrics":
                        continue
                    metric_entries.append({"type": str(key), "value": value})

        return AttackResult(
            severity_level=leakage.get("severity_level", "unknown"),
            leakage_detected=bool(leakage.get("leakage_detected", False)),
            metrics=metric_entries,
            extra=extra_leakage,
        ).to_dict()

    # ------------------------
    # Helpers
    # ------------------------

    def _get_dataset_or_fail(self, target_settings: dict, progress: ProgressWrapper) -> pd.DataFrame:
        logger.info(f"Getting dataset for: {self.attack_label}")
        features_file_path = target_settings.get("features_file")
        if not features_file_path:
            msg = "Missing features_file in target_settings"
            progress.attack_failed(msg)
            raise ValueError(msg)
        return load_features_dataset(features_file_path)

    def _get_algo_settings(self, attack_settings: dict) -> dict:
        """Extract algorithm-specific settings from attack_settings."""
        # Prefer the exact attack code used by the UI (e.g., 'SCA-ML-RF')
        config_key = (self.config or {}).get('type')
        if config_key and config_key in attack_settings:
            return attack_settings.get(config_key, {})
        derived_key = f"SCA-ML-{self.attack_label.replace(' ', '').upper()}"
        return attack_settings.get(derived_key, {})

    def _severity_from_accuracy(self, accuracy: float) -> str:
        return self.map_severity(accuracy)

    def _save_timestamped_model(self, model) -> None:
        """Persist a timestamped snapshot named after the specific attack.

        Uses the attack's default_model_name as the base, appends a timestamp, and selects
        the extension based on the configured framework (sklearn=.pkl, tensorflow=.h5, pytorch=.pth).
        Non-fatal on errors.
        """
        try:
            dest_dir = get_models_dir(PATHS['DEFAULT_PATHS']['MODELS'])
            base_stem, _ = os.path.splitext(self.default_model_name)
            
            # Detect if we're dealing with an sklearn model (e.g., CNN fallback to MLP)
            # Check if model has sklearn-like attributes
            is_sklearn_model = hasattr(model, 'fit') and hasattr(model, 'predict') and hasattr(model, 'get_params')
            
            if self.framework == "tensorflow" and not is_sklearn_model:
                ext = ".h5"
                framework = "tensorflow"
            elif self.framework == "pytorch" and not is_sklearn_model:
                ext = ".pth"
                framework = "pytorch"
            else:
                # Use sklearn format for sklearn models or fallback cases
                ext = ".pkl"
                framework = "sklearn"
                # Update base_stem for fallback cases to reflect actual model type
                if self.framework in ["tensorflow", "pytorch"] and is_sklearn_model:
                    base_stem = base_stem.replace("cnn_", "mlp_fallback_")
                    
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            dest_path = os.path.join(dest_dir, f"{base_stem}_{ts}{ext}")
            ModelIO.save(model, dest_path, framework=framework)
        except Exception:
            logger.warning("Could not save timestamped model snapshot; continuing")

            
    def _print_classification_report(self, labels, preds) -> float:

        print("\n--- Classification report ---")
        print(classification_report(labels, preds))
        return float(accuracy_score(labels, preds))

    # ------------------------
    # Core Attack
    # ------------------------

    def _perform_attack(self, attack_settings, target_settings, progress: ProgressWrapper):
        logger.info(f"Performing {self.attack_label} attack with settings: {attack_settings}")
        dataset = self._get_dataset_or_fail(target_settings, progress)
        algo_settings = self._get_algo_settings(attack_settings)

        if algo_settings.get("retrain"):
            accuracy = self._train_and_report(dataset, algo_settings, progress)
        else:
            from trace_analyzer.utils.file_utils import get_path_or_fail
            model_file_path = get_path_or_fail(target_settings, "model_file", "Model file")
            accuracy = self._load_and_report(model_file_path, dataset, progress)

        severity = self._severity_from_accuracy(accuracy)
        confidence = round(accuracy, 2)
        progress.attack_completed(confidence, severity)

        leakage = {
            "severity_level": severity,
            "leakage_detected": accuracy > 0.5,
        }
        leakage_metrics = {"metrics": [{"type": "accuracy", "value": confidence}]}
        return leakage, leakage_metrics

    # ------------------------
    # Training / Evaluation
    # ------------------------

    def _train_and_report(self, dataset, algo_settings, progress):
        progress.start_training()
        trainer = AttackTrainer(dataset, algo_settings)
        
        train_fn = getattr(trainer, self.train_fn)
        model = train_fn()

        progress.model_evaluation()
        test_fn = getattr(trainer, self.test_fn)
        labels, preds = test_fn(model)

        # Save snapshot of newly trained model
        self._save_timestamped_model(model)
        return self._print_classification_report(labels, preds)

    def _load_and_report(self, model_file, dataset, progress):
        progress.loading_model(model_file)
        trainer = AttackTrainer(dataset, {})

        progress.model_evaluation()
        model = ModelIO.load(model_file, framework=self.framework)
        test_fn = getattr(trainer, self.test_fn)
        labels, preds = test_fn(model)

        return self._print_classification_report(labels, preds)

