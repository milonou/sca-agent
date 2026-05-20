"""
Basic machine learning based attack implementations.
"""

from trace_analyzer.core.logging_utils import setup_logger
from trace_analyzer.attacks.ml_base import MLAttackBase

# TensorFlow imports for CNN model loading
try:
    import tensorflow as tf  # type: ignore
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

logger = setup_logger(__name__)

class RandomForestAttack(MLAttackBase):
    attack_label = "Random Forest"
    framework = "sklearn"
    train_fn = "train_rf"
    test_fn = "test_rf"
    default_model_name = "rf_classifier_model.pkl"

class SVMAttack(MLAttackBase):
    attack_label = "SVM"
    framework = "sklearn"
    train_fn = "train_svm"
    test_fn = "test_svm"
    default_model_name = "svm_classifier_model.pkl"

class MLPAttack(MLAttackBase):
    attack_label = "MLP"
    framework = "sklearn"
    train_fn = "train_mlp"
    test_fn = "test_mlp"
    default_model_name = "mlp_classifier_model.pkl"

class CNNAttack(MLAttackBase):
    attack_label = "CNN"
    framework = "tensorflow"
    train_fn = "train_cnn"
    test_fn = "test_cnn"
    default_model_name = "cnn_classifier_model.h5" 