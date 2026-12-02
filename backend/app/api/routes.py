from fastapi import APIRouter

from app.schemas.prediction import ErrorResponse, HealthResponse, PredictRequest, PredictResponse
from app.services.audio import process_audio
from app.services.download import temporary_audio, validate_url
from app.services.model import classify, model_available, require_model

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["health"])
def health() -> HealthResponse:
    return HealthResponse(model_available=model_available())


@router.post(
    "/predict",
    response_model=PredictResponse,
    tags=["prediction"],
    responses={code: {"model": ErrorResponse} for code in (400, 413, 422, 502, 503, 500)},
)
def predict(payload: PredictRequest) -> PredictResponse:
    url = validate_url(payload.url)
    require_model()
    with temporary_audio(url) as path:
        log_mel, tempo = process_audio(path)
    result = classify(log_mel)
    return PredictResponse(
        **result,
        tempo_bpm=tempo,
        warning="Clasificación de baja confianza" if result["confidence"] < 0.50 else None,
    )
