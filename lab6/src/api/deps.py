from functools import lru_cache
from fastapi import HTTPException
from src.config import CONFIG
from src.repository.local import LocalModelRepository
from src.services.prediction_service import PredictionService


@lru_cache(maxsize=1)
def get_service():
    try:
        return PredictionService(LocalModelRepository(), CONFIG["version"])
    except (OSError, ValueError, EOFError, ImportError) as error:
        raise HTTPException(503, "Model unavailable. Run python main.py") from error
