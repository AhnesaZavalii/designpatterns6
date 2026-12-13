from typing import Annotated
from fastapi import FastAPI, Depends, Body, HTTPException
from src.api.deps import get_service
from src.api.schemas import HouseFeatures, PredictionResponse
from src.services.prediction_service import PredictionService

app = FastAPI(title="Ames Housing", version="1.0")
Service = Annotated[PredictionService, Depends(get_service)]


@app.get("/health")
def health():
    try:
        get_service()
    except HTTPException as error:
        raise HTTPException(503, detail={"status": "unavailable", "loaded": False}) from error
    return {"status": "ok", "loaded": True}


@app.get("/model/info")
def model_info(service: Service):
    return service.meta


@app.get("/features")
def features(service: Service):
    return service.schema


@app.post("/predict")
def predict(payload: HouseFeatures, service: Service) -> PredictionResponse:
    value = service.predict_one(payload.model_dump())
    return PredictionResponse(prediction=round(value, 2), model_version=service.version)


@app.post("/predict/batch")
def batch(payload: Annotated[list[HouseFeatures], Body(min_length=1, max_length=100)],
          service: Service) -> list[PredictionResponse]:
    values = service.predict_many([house.model_dump() for house in payload])
    return [PredictionResponse(prediction=round(value, 2), model_version=service.version)
            for value in values]
