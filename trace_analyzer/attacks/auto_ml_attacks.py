"""
Auto-optimized machine learning based attack implementations.
"""

from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Any, Dict, Tuple

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from trace_analyzer.attacks.auto_ml_base import AutoMLAttackBase
from trace_analyzer.core.config import ATTACKS, PATHS
from trace_analyzer.core.logging_utils import setup_logger
from trace_analyzer.preprocessing import preprocessing
from trace_analyzer.utils.file_utils import get_path_or_fail
from trace_analyzer.utils.model_io import ModelIO
from trace_analyzer.utils.path_utils import find_project_root

# TensorFlow availability for CNN auto-optimization.
try:
    import tensorflow 
    TENSORFLOW_AVAILABLE = True
except Exception:
    TENSORFLOW_AVAILABLE = False

logger = setup_logger(__name__)

class AutoMLAttack(AutoMLAttackBase):
    """Base class for ML attacks with automatic hyperparameter optimization"""
    # _resolve_cv, _load_existing_model, _perform_optimization inherited

class AutoRandomForestAttack(AutoMLAttackBase):
    attack_label = "Auto RF"

    PRESET_DEFS = ATTACKS.get('AUTO_PRESETS', {}).get('SCA-ML-RF-AUTO', {}).get('PRESETS', {})
    DEFAULT_GRID = ATTACKS.get('AUTO_PRESETS', {}).get('SCA-ML-RF-AUTO', {}).get('DEFAULT_GRID', {})

    def _perform_attack(self, attack_settings: dict, target_settings: dict):
        auto_settings = attack_settings.get("SCA-ML-RF-AUTO", {})
        if not auto_settings.get("retrain", True):
            logger.info("Loading existing optimized Random Forest model...")
            return self._load_existing_model(attack_settings, target_settings, "RF")

        preset = auto_settings.get("preset", "Default")
        preset_ranges = self.PRESET_DEFS.get(preset, self.PRESET_DEFS.get("Default", {}))

        try:
            from trace_analyzer.ui.components.attack_widget_factory import AttackWidgetFactory
            factory = AttackWidgetFactory()
            ui_defaults = factory.get_auto_parameter_ranges("SCA-ML-RF-AUTO") or {}
        except Exception:
            ui_defaults = {}

        def pick(name):
            return auto_settings.get(name, preset_ranges.get(name, ui_defaults.get(name, self.DEFAULT_GRID.get(name))))

        param_grid = {
            "n_estimators": pick("n_estimators"),
            "max_depth": pick("max_depth"),
            "min_samples_split": pick("min_samples_split"),
            "min_samples_leaf": pick("min_samples_leaf"),
            "max_features": pick("max_features"),
            "bootstrap": pick("bootstrap"),
            "random_state": [auto_settings.get("random_state", 42)],
        }

        return self._perform_optimization(attack_settings, target_settings, RandomForestClassifier(), param_grid, "RF")


class AutoSVMAttack(AutoMLAttackBase):
    attack_label = "Auto SVM"

    PRESET_DEFS = ATTACKS.get('AUTO_PRESETS', {}).get('SCA-ML-SVM-AUTO', {}).get('PRESETS', {})
    DEFAULT_GRID = ATTACKS.get('AUTO_PRESETS', {}).get('SCA-ML-SVM-AUTO', {}).get('DEFAULT_GRID', {})

    def _perform_attack(self, attack_settings: dict, target_settings: dict):
        auto_settings = attack_settings.get("SCA-ML-SVM-AUTO", {})
        if not auto_settings.get("retrain", True):
            logger.info("Loading existing optimized SVM model...")
            return self._load_existing_model(attack_settings, target_settings, "SVM")

        preset = auto_settings.get("preset", "Default")
        preset_ranges = self.PRESET_DEFS.get(preset, self.PRESET_DEFS.get("Default", {}))

        try:
            from trace_analyzer.ui.components.attack_widget_factory import AttackWidgetFactory
            factory = AttackWidgetFactory()
            ui_defaults = factory.get_auto_parameter_ranges("SCA-ML-SVM-AUTO") or {}
        except Exception:
            ui_defaults = {}

        def pick(name):
            return auto_settings.get(name, preset_ranges.get(name, ui_defaults.get(name, self.DEFAULT_GRID.get(name))))

        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC()),
        ])

        param_grid = {
            "svm__kernel": pick("kernel_options"),
            "svm__C": pick("C_range"),
            "svm__gamma": pick("gamma_options"),
            "svm__degree": pick("degree_range"),
            "svm__class_weight": pick("class_weight_options"),
            "svm__random_state": [auto_settings.get("random_state", 42)],
        }

        merged = dict(preset_ranges)
        merged.update(ui_defaults)
        merged.update(auto_settings)
        attack_settings["SCA-ML-SVM-AUTO"] = merged

        return self._perform_optimization(
            attack_settings,
            target_settings,
            pipeline,
            param_grid,
            "SVM"
        )


class AutoMLPAttack(AutoMLAttackBase):
    attack_label = "Auto MLP"

    PRESET_DEFS = ATTACKS.get('AUTO_PRESETS', {}).get('SCA-ML-MLP-AUTO', {}).get('PRESETS', {})
    DEFAULT_GRID = ATTACKS.get('AUTO_PRESETS', {}).get('SCA-ML-MLP-AUTO', {}).get('DEFAULT_GRID', {})

    def _perform_attack(self, attack_settings: dict, target_settings: dict):
        auto_settings = attack_settings.get("SCA-ML-MLP-AUTO", {})
        if not auto_settings.get("retrain", True):
            logger.info("Loading existing optimized MLP model...")
            return self._load_existing_model(attack_settings, target_settings, "MLP")

        preset = auto_settings.get("preset", "Default")
        preset_ranges = self.PRESET_DEFS.get(preset, self.PRESET_DEFS.get("Default", {}))

        try:
            from trace_analyzer.ui.components.attack_widget_factory import AttackWidgetFactory
            factory = AttackWidgetFactory()
            ui_defaults = factory.get_auto_parameter_ranges("SCA-ML-MLP-AUTO") or {}
        except Exception:
            ui_defaults = {}

        def pick(name):
            return auto_settings.get(name, preset_ranges.get(name, ui_defaults.get(name, self.DEFAULT_GRID.get(name))))

        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier()),
        ])

        param_grid = {
            "mlp__hidden_layer_sizes": pick("hidden_layers_options"),
            "mlp__activation": pick("activation_options"),
            "mlp__solver": pick("solver_options"),
            "mlp__alpha": pick("alpha_range"),
            "mlp__learning_rate": pick("learning_rate_options"),
            "mlp__learning_rate_init": pick("learning_rate_init_range"),
            "mlp__max_iter": pick("max_iter_options"),
            "mlp__random_state": [auto_settings.get("random_state", 42)],
        }

        merged = dict(preset_ranges)
        merged.update(ui_defaults)
        merged.update(auto_settings)
        attack_settings["SCA-ML-MLP-AUTO"] = merged

        return self._perform_optimization(
            attack_settings,
            target_settings,
            pipeline,
            param_grid,
            "MLP"
        )

class AutoCNNAttack(AutoMLAttack):
    attack_label = "Auto CNN"

    def _perform_attack(self, attack_settings, target_settings):
        # CNN auto-optimization requires TensorFlow.
        if not TENSORFLOW_AVAILABLE:
            logger.warning("TensorFlow not available. CNN auto-optimization will fall back to MLP.")
            auto_mlp = AutoMLPAttack(self.config)
            return auto_mlp._perform_attack(attack_settings, target_settings)

        auto_settings = attack_settings.get("SCA-ML-CNN-AUTO", {})
        should_retrain = auto_settings.get("retrain", True)
        if not should_retrain:
            logger.info("Loading existing optimized CNN model...")
            return self._load_existing_model(attack_settings, target_settings, "CNN")

        # ----------------------------
        # Manual random search (no scikeras dependency)
        # ----------------------------
        try:
            features_file = get_path_or_fail(target_settings, "features_file", "Features file")
        except Exception as e:
            raise ValueError(f"Features file is required for Auto-CNN, but could not be located: {e}")

        dataset = pd.read_csv(features_file)
        X_train, X_test, y_train, y_test = preprocessing.ecc_training_preprocess(dataset)
        # Keras Conv1D expects (batch, timesteps, channels)
        X_train_cnn = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
        X_test_cnn = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

        # Search settings
        scoring_metric = auto_settings.get("scoring_metric", "accuracy")
        max_trials = int(auto_settings.get("max_iter", 30))
        random_state = int(auto_settings.get("random_state", 42))
        preset = str(auto_settings.get("preset", "Balanced"))

        # Candidate space (kept small to be practical in-container)
        if preset.lower() == "quick":
            epoch_options = [10, 15]
        elif preset.lower() == "thorough":
            epoch_options = [30, 50]
        else:  # Balanced/default
            epoch_options = [15, 25]

        layer_options = [2, 3]
        filters_options = [
            [16, 32],
            [32, 64],
            [32, 64, 128],
        ]
        kernel_options = [2, 3]
        lr_options = [1e-3, 5e-4]
        batch_options = [32, 64]

        logger.info(
            "Auto-CNN search settings: preset=%s, trials=%s, scoring=%s, random_state=%s",
            preset,
            max_trials,
            scoring_metric,
            random_state,
        )
        logger.info(
            "Auto-CNN candidate space: layers=%s, filters=%s, kernel=%s, lr=%s, batch=%s, epochs=%s",
            layer_options,
            filters_options,
            kernel_options,
            lr_options,
            batch_options,
            epoch_options,
        )

        import random
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, Dense, Flatten, Dropout
        from tensorflow.keras.optimizers import Adam
        from tensorflow.keras.callbacks import EarlyStopping

        rng = random.Random(random_state)
        start_time = time.time()

        best_acc = float("-inf")
        best_params = None
        best_model = None

        for trial in range(max_trials):
            layers = rng.choice(layer_options)
            filters = rng.choice(filters_options)
            kernel_size = int(rng.choice(kernel_options))
            learning_rate = float(rng.choice(lr_options))
            batch_size = int(rng.choice(batch_options))
            epochs = int(rng.choice(epoch_options))

            # Ensure filters list length matches layers
            if len(filters) < layers:
                filters = filters + [filters[-1]] * (layers - len(filters))
            if len(filters) > layers:
                filters = filters[:layers]

            # Build model (padding='same' + conditional pooling to avoid collapsing short sequences)
            current_length = int(X_train_cnn.shape[1])
            effective_kernel = min(kernel_size, max(1, current_length))

            model = Sequential()
            # Prefer an explicit Input layer to avoid Keras warnings about passing input_shape to Conv1D.
            model.add(Input(shape=(X_train_cnn.shape[1], 1)))
            model.add(
                Conv1D(
                    filters=filters[0],
                    kernel_size=effective_kernel,
                    activation="relu",
                    padding="same",
                )
            )
            if current_length >= 2:
                model.add(MaxPooling1D(pool_size=2))
                current_length = max(1, current_length // 2)

            for i in range(1, layers):
                model.add(
                    Conv1D(
                        filters=filters[i],
                        kernel_size=effective_kernel,
                        activation="relu",
                        padding="same",
                    )
                )
                if current_length >= 2:
                    model.add(MaxPooling1D(pool_size=2))
                    current_length = max(1, current_length // 2)
                model.add(Dropout(0.2))

            model.add(Flatten())
            model.add(Dense(128, activation="relu"))
            model.add(Dropout(0.5))
            model.add(Dense(64, activation="relu"))
            model.add(Dense(1, activation="sigmoid"))

            model.compile(optimizer=Adam(learning_rate=learning_rate), loss="binary_crossentropy", metrics=["accuracy"])
            early = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

            model.fit(
                X_train_cnn,
                y_train,
                batch_size=batch_size,
                epochs=epochs,
                validation_data=(X_test_cnn, y_test),
                callbacks=[early],
                verbose=0,
            )

            # Evaluate
            loss, acc = model.evaluate(X_test_cnn, y_test, verbose=0)
            acc = float(acc)

            if acc > best_acc:
                best_acc = acc
                best_model = model
                best_params = {
                    "layers": layers,
                    "filters": filters,
                    "kernel_size": effective_kernel,
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                    "epochs": epochs,
                }

        optimization_time = time.time() - start_time
        if best_model is None or best_params is None:
            raise RuntimeError("Auto-CNN failed to produce a model.")

        formatted_accuracy = round(best_acc, 2)
        severity = self.map_severity(best_acc)

        leakage = {
            "severity_level": severity,
            "leakage_detected": best_acc > 0.5,
            "optimization_time": optimization_time,
            "best_parameters": best_params,
            # No CV here; use best holdout accuracy as a proxy.
            "cv_score": float(best_acc),
        }
        leakage_metrics = {
            "metrics": [
                {"type": "accuracy", "value": formatted_accuracy},
                {"type": "cv_score", "value": round(best_acc, 2)},
            ]
        }

        # Save best model into the default models dir under project root
        try:
            root = find_project_root()
            models_dir = os.path.join(root, PATHS["DEFAULT_PATHS"]["MODELS"])
            os.makedirs(models_dir, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(models_dir, f"cnn_auto_optimized_{ts}.h5")
            ModelIO.save(best_model, save_path, framework="tensorflow")
            leakage["saved_model"] = save_path
        except Exception:
            logger.warning("Could not save Auto-CNN model; continuing")

        logger.info("Auto-CNN best params: %s", best_params)
        logger.info("Auto-CNN best accuracy: %.4f (severity=%s)", best_acc, severity)

        return leakage, leakage_metrics