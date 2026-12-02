import logging
from threading import BoundedSemaphore
from fastapi import APIRouter
from app.errors import APIError

from app.schemas.prediction import ErrorResponse, HealthResponse, PredictRequest, PredictResponse
from app.services.audio import process_audio
from app.services.download import temporary_audio, validate_url
from app.services.model import classify, model_available, require_model

router = APIRouter()
logger = logging.getLogger('uvicorn.error')
analysis_slot = BoundedSemaphore(1)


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
    if not analysis_slot.acquire(blocking=False):
        raise APIError('ANALYSIS_BUSY')
    try:
        url = validate_url(payload.url)
        require_model()
        logger.info('MelodIA: obteniendo audio')
        with temporary_audio(url) as path:
            logger.info('MelodIA: procesando audio y BPM')
            log_mel, tempo = process_audio(path)
        logger.info('MelodIA: clasificando audio')
        result = classify(log_mel)
        logger.info('MelodIA: análisis terminado')
    finally:
        analysis_slot.release()
    return PredictResponse(
        **result,
        tempo_bpm=tempo,
        warning="Clasificación de baja confianza" if result["confidence"] < 0.50 else None,
    )
