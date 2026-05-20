"""
Refactored base for auto-optimized ML attacks + example AutoRandomForestAttack.
"""

import time
import os
import json
from typing import Any, Dict, Tuple, Optional, List
import warnings

import pandas as pd
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.exceptions import ConvergenceWarning

from trace_analyzer.core.logging_utils import setup_logger
from trace_analyzer.core.config import ATTACKS
from trace_analyzer.utils.file_utils import get_path_or_fail
from trace_analyzer.utils.model_io import ModelIO
from trace_analyzer.preprocessing import preprocessing
from trace_analyzer.attacks.base_attack import BaseAttack
from trace_analyzer.attacks.attack_result import AttackResult
from datetime import datetime

logger = setup_logger(__name__)

# TensorFlow detection (quiet)
try:
    import tensorflow 
    TENSORFLOW_AVAILABLE = True
except Exception:
    TENSORFLOW_AVAILABLE = False


class AutoMLAttackBase(BaseAttack):
    """Shared helpers for AutoML attacks."""

    attack_label: str = "Auto ML"

    # ---------- Execution ----------
    def execute(self) -> Dict[str, Any]:
        logger.info("Executing %s attack", self.attack_label)
        attack_settings, target_settings = self.get_settings()
        progress = self._prepare_progress()

        try:
            leakage, leakage_metrics = self._perform_attack(attack_settings, target_settings)
        except Exception as e:
            progress.attack_failed(str(e))
            raise

        # Ensure UI gets notified (best-effort)
        try:
            accuracy_for_progress: Optional[float] = None
            if isinstance(leakage_metrics, dict):
                metric_entries = leakage_metrics.get("metrics")
                if isinstance(metric_entries, list):
                    for entry in metric_entries:
                        if isinstance(entry, dict) and entry.get("type") == "accuracy":
                            try:
                                accuracy_for_progress = float(entry.get("value"))
                            except (TypeError, ValueError):
                                accuracy_for_progress = None
                            break
            if accuracy_for_progress is not None and hasattr(progress, "attack_completed"):
                progress.attack_completed(accuracy_for_progress, str(leakage.get("severity_level", "unknown")))
        except Exception:
            pass

        leak_keys_to_exclude = {"severity_level", "leakage_detected", "impact_description", "metrics"}
        extra = {k: v for k, v in leakage.items() if k not in leak_keys_to_exclude}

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
        result = AttackResult(
            severity_level=leakage.get("severity_level", "unknown"),
            leakage_detected=bool(leakage.get("leakage_detected", False)),
            metrics=metric_entries,
            extra=extra,
        )
        return result.to_dict()

    # ---------- Cross-validation helper ----------
    def _resolve_cv(self, y_labels, cv_setting: Any) -> StratifiedKFold:
        """
        Resolve a StratifiedKFold instance.
         - 'auto' or missing: choose n_splits based on data and class counts.
         - int >=2: use that many splits.
        """
        try:
            # auto: choose fewer folds when dataset is large, and cap by min class count
            if isinstance(cv_setting, str) and cv_setting.lower() == "auto":
                n_samples = len(y_labels)
                default_k = 5 if n_samples < 2000 else 3

                try:
                    import numpy as np
                    counts = np.bincount(y_labels)
                    class_counts = counts[counts > 0]
                    if class_counts.size > 0:
                        min_class = int(class_counts.min())
                        # don't set folds larger than the smallest class count
                        k = max(2, min(default_k, min_class))
                    else:
                        k = max(2, default_k)
                except Exception:
                    k = max(2, default_k)

                return StratifiedKFold(n_splits=k, shuffle=True, random_state=42)

            # explicit integer
            if isinstance(cv_setting, int) and cv_setting >= 2:
                return StratifiedKFold(n_splits=cv_setting, shuffle=True, random_state=42)

        except Exception:
            logger.exception("Failed to resolve CV; falling back to 5-fold stratified")

        return StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    @staticmethod
    def _summarize_param_grid(param_grid: dict) -> str:
        """Return a compact JSON summary of a sklearn param grid for logging."""
        def summarize_value(v: Any) -> Any:
            if isinstance(v, (list, tuple)):
                if len(v) <= 6:
                    return list(v)
                return {"count": len(v), "head": list(v)[:3], "tail": list(v)[-2:]}
            return v

        try:
            summary = {str(k): summarize_value(v) for k, v in (param_grid or {}).items()}
            return json.dumps(summary, default=str)
        except Exception:
            return str(param_grid)

    # ---------- Load existing model ----------
    def _load_existing_model(self, attack_settings: dict, target_settings: dict, model_name: str) -> Tuple[dict, dict]:
        """
        Load a previously optimized model and evaluate it on the test split.
        Returns (leakage, leakage_metrics).
        """
        logger.info("Loading existing optimized %s model...", model_name)
        try:
            features_file = get_path_or_fail(target_settings, "features_file", "Features file")
            model_file = get_path_or_fail(target_settings, "model_file", "Model file")
        except Exception as e:
            logger.error("Required file missing: %s", e)
            raise ValueError(f"Required file not found: {e}")

        dataset = pd.read_csv(features_file)
        X_train, X_test, y_train, y_test = preprocessing.ecc_training_preprocess(dataset)

        # Log the settings used for this auto-attack (reproducibility / debugging)
        try:
            auto_code = f"SCA-ML-{model_name.upper()}-AUTO"
            logger.info("Auto-%s settings: %s", model_name, json.dumps(attack_settings.get(auto_code, {}), default=str))
        except Exception:
            pass

        # framework-specific prediction
        if model_name.upper() == "CNN":
            if not TENSORFLOW_AVAILABLE:
                raise ValueError("TensorFlow is required to load CNN models, but it's not available.")
            model = ModelIO.load(model_file, framework="tensorflow")
            y_pred_prob = model.predict(X_test)
            # If model outputs probability vectors, choose argmax; otherwise handle 1d
            try:
                import numpy as np
                y_pred = np.argmax(y_pred_prob, axis=1) if y_pred_prob.ndim > 1 else (y_pred_prob > 0.5).astype(int).flatten()
            except Exception:
                # Fallback: try to treat as flat predictions
                y_pred = y_pred_prob.flatten()
        else:
            model = ModelIO.load(model_file, framework="sklearn")
            y_pred = model.predict(X_test)

        test_accuracy = float(accuracy_score(y_test, y_pred))
        logger.info("Loaded %s model accuracy: %.4f", model_name, test_accuracy)
        print("--- Classification report ---")
        print(f"\n{classification_report(y_test, y_pred)}")

        # Save a timestamped copy of the evaluated model next to the original
        try:
            dest_dir = os.path.dirname(model_file)
            base, ext = os.path.splitext(os.path.basename(model_file))
            if model_name.upper() == "CNN":
                ext = ext or ".h5"
                framework = "tensorflow"
            else:
                ext = ext or ".pkl"
                framework = "sklearn"
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            dest_path = os.path.join(dest_dir, f"{base}_{ts}{ext}")
            ModelIO.save(model, dest_path, framework=framework)
            saved_path = dest_path
        except Exception:
            logger.warning("Could not save timestamped copy of evaluated model; continuing")
            saved_path = None

        formatted_accuracy = round(test_accuracy, 2)
        severity = self.map_severity(test_accuracy)
        leakage = {
            "severity_level": severity,
            "leakage_detected": test_accuracy > 0.5,
            "model_loaded": True,
            "model_file": model_file,
        }
        if saved_path:
            leakage["saved_model"] = saved_path
        leakage_metrics = {"metrics": [{"type": "accuracy", "value": formatted_accuracy}]}
        try:
            logger.info("Auto-%s results: %s", model_name, json.dumps({"leakage": leakage, "metrics": leakage_metrics}, default=str))
        except Exception:
            pass
        return leakage, leakage_metrics

    # ---------- Optimization core ----------
    def _perform_optimization(
        self,
        attack_settings: dict,
        target_settings: dict,
        model_cls_or_pipeline: Any,
        param_grid: dict,
        model_name: str,
        optimization_method: Optional[str] = None,
    ) -> Tuple[dict, dict]:
        """
        Common optimization flow: load data, resolve CV, run Grid/Random search, evaluate and return leakage dict.
        - model_cls_or_pipeline: estimator class or pipeline instance
        - param_grid: parameter grid appropriate for the estimator (use pipeline param names if pipeline used)
        """
        logger.info("Performing %s auto-optimization attack...", model_name)
        try:
            features_file = get_path_or_fail(target_settings, "features_file", "Features file")
        except Exception as e:
            logger.error("Error locating features_file: %s", e)
            raise ValueError(f"Features file is required, but could not be located: {e}")

        dataset = pd.read_csv(features_file)
        X_train, X_test, y_train, y_test = preprocessing.ecc_training_preprocess(dataset)

        auto_code = f"SCA-ML-{model_name.upper()}-AUTO"
        auto_settings = attack_settings.get(auto_code, ATTACKS["SETTINGS"].get(auto_code, {}))

        optimization_method = optimization_method or auto_settings.get("optimization_method", "grid_search")
        cv_setting = auto_settings.get("cv_folds", "auto")
        scoring_metric = auto_settings.get("scoring_metric", "accuracy")
        max_iter = int(auto_settings.get("max_iter", 50))

        # Normalize RandomizedSearchCV random_state: UI/config may provide [42].
        rs = auto_settings.get("random_state", 42)
        if isinstance(rs, (list, tuple)):
            rs = rs[0] if rs else 42
        try:
            random_state = int(rs) if rs is not None else None
        except Exception:
            random_state = 42

        cv = self._resolve_cv(y_train, cv_setting)
        try:
            n_splits = cv.get_n_splits()
        except Exception:
            n_splits = "auto"
        logger.info("Using %s with CV=%s, scoring: %s", optimization_method, n_splits, scoring_metric)
        try:
            logger.info(
                "Auto-%s search settings: %s",
                model_name,
                json.dumps(
                    {
                        "optimization_method": optimization_method,
                        "cv_folds": n_splits,
                        "scoring_metric": scoring_metric,
                        "max_iter": max_iter,
                        "random_state": random_state,
                        "auto_settings": auto_settings,
                    },
                    default=str,
                ),
            )
            logger.info("Auto-%s param grid: %s", model_name, self._summarize_param_grid(param_grid))
        except Exception:
            pass

        if optimization_method == "grid_search":
            search = GridSearchCV(model_cls_or_pipeline, param_grid, cv=cv, scoring=scoring_metric, n_jobs=-1, verbose=1)
        else:
            # RandomizedSearchCV expects distributions or lists; use n_iter=max_iter
            search = RandomizedSearchCV(
                model_cls_or_pipeline,
                param_grid,
                n_iter=max_iter,
                cv=cv,
                scoring=scoring_metric,
                n_jobs=-1,
                verbose=1,
                random_state=random_state,
            )

        start_time = time.time()
        # Auto-ML may try many hyperparameter candidates; some (especially MLP) can hit iteration
        # limits and emit ConvergenceWarning. These are noisy but not fatal; suppress them here.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            search.fit(X_train, y_train)
        optimization_time = time.time() - start_time

        best_model = search.best_estimator_
        best_params = search.best_params_
        best_score = float(search.best_score_)

        y_pred = best_model.predict(X_test)
        test_accuracy = float(accuracy_score(y_test, y_pred))

        try:
            logger.info("Auto-%s best_params: %s", model_name, json.dumps(best_params, default=str))
            logger.info("Auto-%s best_cv_score(%s): %.4f", model_name, scoring_metric, best_score)
            logger.info("Auto-%s test_accuracy: %.4f", model_name, test_accuracy)
        except Exception:
            pass

        logger.info("%s test accuracy: %.4f", model_name, test_accuracy)
        print("--- Classification report ---")
        print(f"\n{classification_report(y_test, y_pred)}")

        formatted_accuracy = round(test_accuracy, 2)
        severity = self.map_severity(test_accuracy)

        leakage = {
            "severity_level": severity,
            "leakage_detected": test_accuracy > 0.5,
            "optimization_time": optimization_time,
            "best_parameters": best_params,
            "cv_score": float(best_score),
        }
        leakage_metrics = {
            "metrics": [
                {"type": "accuracy", "value": formatted_accuracy},
                {"type": "cv_score", "value": round(best_score, 2)},
            ]
        }
        try:
            logger.info("Auto-%s results payload: %s", model_name, json.dumps({"leakage": leakage, "metrics": leakage_metrics}, default=str))
        except Exception:
            pass

        # Optionally save best model (ModelIO handles framework)
        try:
            models_dir = os.path.join(os.getcwd(), ATTACKS["DEFAULT_MODELS_DIR"]) if "DEFAULT_MODELS_DIR" in ATTACKS else os.path.join(os.getcwd(), "models")
            os.makedirs(models_dir, exist_ok=True)
            filename = f"{model_name.lower()}_optimized.pkl"
            save_path = os.path.join(models_dir, filename)
            # ModelIO.save will handle sklearn/pickle vs tensorflow if implemented
            ModelIO.save(best_model, save_path, framework="sklearn")
            leakage["saved_model"] = save_path
        except Exception:
            logger.warning("Could not save optimized model automatically; skipping model persistence")

        return leakage, leakage_metrics


# ------------------------------
# Example subclass: AutoRandomForestAttack
# ------------------------------
from sklearn.ensemble import RandomForestClassifier


class AutoRandomForestAttack(AutoMLAttackBase):
    attack_label = "Auto RF"

    # Preset dictionaries are easier to maintain than if/elif blocks
    PRESET_DEFS = {
        "Quick": {
            "n_estimators": [50, 100],
            "max_depth": [5, 10, None],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
            "max_features": ["sqrt", "log2"],
            "bootstrap": [True],
            "cv_folds": 3,
            "max_iter": 20,
            "optimization_method": "random_search",
        },
        "Thorough": {
            "n_estimators": [50, 100, 200, 300],
            "max_depth": [5, 10, 15, 20, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2", None],
            "bootstrap": [True, False],
            "cv_folds": 5,
            "max_iter": 60,
            "optimization_method": "grid_search",
        },
        "Default": {
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 10, 15, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2"],
            "bootstrap": [True, False],
            "cv_folds": 5,
            "max_iter": 40,
            "optimization_method": "random_search",
        },
    }

    DEFAULT_GRID = {
        "n_estimators": [100],
        "max_depth": [None],
        "min_samples_split": [2],
        "min_samples_leaf": [1],
        "max_features": ["sqrt"],
        "bootstrap": [True],
        "random_state": 42,
    }

    def _perform_attack(self, attack_settings: dict, target_settings: dict):
        auto_settings = attack_settings.get("SCA-ML-RF-AUTO", {})
        should_retrain = auto_settings.get("retrain", True)
        if not should_retrain:
            logger.info("Loading existing optimized Random Forest model...")
            return self._load_existing_model(attack_settings, target_settings, "RF")

        # Determine preset (default fallback)
        preset = auto_settings.get("preset", "Default")
        preset_ranges = self.PRESET_DEFS.get(preset, self.PRESET_DEFS["Default"])

        # Merge with UI-specified defaults (if any) - attempt to read AttackWidgetFactory if available
        try:
            from trace_analyzer.ui.components.attack_widget_factory import AttackWidgetFactory
            factory = AttackWidgetFactory()
            ui_defaults = factory.get_auto_parameter_ranges("SCA-ML-RF-AUTO") or {}
        except Exception:
            ui_defaults = {}

        # Merge: auto_settings -> preset_ranges -> ui_defaults -> DEFAULT_GRID
        def pick(name):
            return auto_settings.get(name,
                   preset_ranges.get(name,
                   ui_defaults.get(name,
                   self.DEFAULT_GRID.get(name))))

        param_grid = {
            "n_estimators": pick("n_estimators"),
            "max_depth": pick("max_depth"),
            "min_samples_split": pick("min_samples_split"),
            "min_samples_leaf": pick("min_samples_leaf"),
            "max_features": pick("max_features"),
            "bootstrap": pick("bootstrap"),
            "random_state": [auto_settings.get("random_state", 42)],
        }

        # Delegate to shared optimization routine
        return self._perform_optimization(attack_settings, target_settings, RandomForestClassifier(), param_grid, "RF")
