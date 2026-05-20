import os
import pickle
from typing import Any

try:
    # Reduce TensorFlow native (C++) log noise. Must be set before importing TF.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf  # type: ignore
    TENSORFLOW_AVAILABLE = True
    try:
        # Silence absl warnings such as:
        # "Compiled the loaded model, but the compiled metrics have yet to be built..."
        tf.get_logger().setLevel("ERROR")
        from absl import logging as absl_logging  # type: ignore
        absl_logging.set_verbosity(absl_logging.ERROR)
    except Exception:
        pass
except Exception:
    TENSORFLOW_AVAILABLE = False

try:
    import torch  # type: ignore
    PYTORCH_AVAILABLE = True
except Exception:
    PYTORCH_AVAILABLE = False


class ModelIO:
    @staticmethod
    def save(model: Any, path: str, framework: str = "sklearn") -> None:
        if framework == "sklearn":
            with open(path, "wb") as f:
                pickle.dump(model, f)
        elif framework == "tensorflow":
            if not TENSORFLOW_AVAILABLE:
                raise RuntimeError("TensorFlow not available for saving models")
            model.save(path)
        elif framework == "pytorch":
            if not PYTORCH_AVAILABLE:
                raise RuntimeError("PyTorch not available for saving models")
            import torch
            torch.save(model.state_dict(), path)
        else:
            raise ValueError(f"Unsupported framework: {framework}")

    @staticmethod
    def load(path: str, framework: str = "sklearn", factory: Any = None) -> Any:
        if framework == "sklearn":
            with open(path, "rb") as f:
                return pickle.load(f)
        elif framework == "tensorflow":
            if not TENSORFLOW_AVAILABLE:
                raise RuntimeError("TensorFlow not available for loading models")
            import tensorflow as tf
            return tf.keras.models.load_model(path)
        elif framework == "pytorch":
            if not PYTORCH_AVAILABLE:
                raise RuntimeError("PyTorch not available for loading models")
            if factory is None:
                raise ValueError("A factory callable is required to rebuild the PyTorch model architecture")
            model = factory()
            import torch
            state = torch.load(path, map_location="cpu")
            model.load_state_dict(state)
            model.eval()
            return model
        else:
            raise ValueError(f"Unsupported framework: {framework}") 