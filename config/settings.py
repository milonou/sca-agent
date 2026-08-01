import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Project root ───────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent

# ── LLM provider ──────────────────────────────────────────────────
LLM_API_KEY  = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL    = os.getenv("LLM_MODEL",    "llama-3.3-70b-versatile")

# ── RAG / Qdrant — bundled inside the repo ────────────────────────
QDRANT_PATH = os.getenv(
    "QDRANT_PATH",
    str(ROOT / "qdrant_data" / "all-mpnet-base-v2_cosine_v1.0"),
)
RAG_DATA_PATH = ROOT / "rag_data"
EMBED_MODEL   = os.getenv("EMBED_MODEL", "sentence-transformers/all-mpnet-base-v2")

# Long-term memory collection boost
LTM_COLLECTION   = "long_term_memory"
LTM_BOOST        = 0.70
TITLE_SIM_WEIGHT = 0.80
RAG_TOP_K        = 5

# ── I/O paths ─────────────────────────────────────────────────────
IO_BASE     = ROOT / os.getenv("IO_BASE_PATH", "io")
DATASETS    = IO_BASE / "inputs" / "datasets"
ATTACKS_DIR = IO_BASE / "inputs" / "attacks"
FEATURES    = IO_BASE / "inputs" / "features"
MODELS      = IO_BASE / "inputs" / "models"
REPORTS     = IO_BASE / "outputs" / "reports"

# ── Attack defaults (mirrors SCA-Toolbox core/config.py ATTACKS["SETTINGS"]) ─
ATTACK_DEFAULTS = {
    "SCA-STAT-TVLA": {"threshold": 4.5, "alpha": 0.05, "use_bonferroni": True},
    "SCA-POWER-DPA": {"difference_threshold": 0.5, "num_traces": 1000},
    "SCA-POWER-SPA": {"std_dev_threshold": 3.0},
    "SCA-POWER-CPA": {"correlation_threshold": 0.4, "num_traces": 5000},
    "SCA-ML-CNN":    {"layers": 3, "filters": [32, 64, 128], "kernel_size": 3,
                      "epochs": 50, "batch_size": 32, "learning_rate": 0.001, "retrain": False},
    "SCA-ML-RF":     {"n_estimators": 100, "max_depth": 10, "random_state": 0, "retrain": False},
    "SCA-ML-SVM":    {"kernel": "rbf", "C": 1.0, "gamma": "scale", "retrain": False},
    "SCA-ML-MLP":    {"hidden_layers": [64, 64], "activation": "relu", "solver": "adam",
                      "max_iter": 200, "learning_rate_init": 0.001, "retrain": False},
    "SCA-ML-RF-AUTO":  {"optimization_method": "random_search", "cv_folds": 5,
                        "scoring_metric": "accuracy", "max_iter": 100, "random_state": 42, "retrain": True},
    "SCA-ML-SVM-AUTO": {"optimization_method": "random_search", "cv_folds": 5,
                        "scoring_metric": "accuracy", "max_iter": 80, "random_state": 42, "retrain": True},
    "SCA-ML-CNN-AUTO": {"optimization_method": "random_search", "cv_folds": 3,
                        "scoring_metric": "accuracy", "max_iter": 30, "random_state": 42, "retrain": True},
    "SCA-ML-MLP-AUTO": {"optimization_method": "random_search", "cv_folds": 5,
                        "scoring_metric": "accuracy", "max_iter": 60, "random_state": 42, "retrain": True},
}