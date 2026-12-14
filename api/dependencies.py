from functools import lru_cache
from pathlib import Path

from src.hybrid_nids import HybridNIDSEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"


@lru_cache(maxsize=1)
def get_engine() -> HybridNIDSEngine:
    return HybridNIDSEngine(
        model_dir=MODEL_DIR,
        anomaly_detector="isolation_forest",
    )
