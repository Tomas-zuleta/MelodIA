import logging
from statistics import median
import soundfile
from ai.src.config import ANALYSIS_SECONDS
from threading import BoundedSemaphore
from fastapi import APIRouter
from app.errors import APIError

from app.schemas.prediction import ErrorResponse, HealthResponse, PredictRequest, PredictResponse
from app.services.audio import process_audio
from app.services.download import temporary_audio, validate_url
from app.services.model import classify, model_available, require_model, supported_classes

router = APIRouter()
logger = logging.getLogger('uvicorn.error')
analysis_slot = BoundedSemaphore(1)


@router.get("/health", response_model=HealthResponse, tags=["health"])
def health() -> HealthResponse:
    available = model_available()
    return HealthResponse(model_available=available, classes=supported_classes() if available else [])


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
            try:
                info = soundfile.info(path)
            except soundfile.LibsndfileError as exc:
                raise APIError("UNSUPPORTED_AUDIO") from exc
            count = max(1, min(3, int(info.duration // ANALYSIS_SECONDS)))
            votes = []
            tempos = []
            for index in range(count):
                try:
                    mel, bpm = process_audio(path, index / max(1, count - 1))
                except APIError as error:
                    if error.detail["code"] == "SILENT_AUDIO" and count > 1:
                        continue
                    raise
                votes.append(classify(mel)["probabilities"])
                if bpm is not None:
                    tempos.append(bpm)
            if not votes:
                raise APIError("SILENT_AUDIO")
            probabilities = [{"genre": group[0]["genre"],
                              "probability": sum(item["probability"] for item in group) / len(group)}
                             for group in zip(*votes, strict=True)]
            best = max(probabilities, key=lambda item: item["probability"])
            confidence = best["probability"]
            result = {"genre": best["genre"] if confidence >= 0.5 else None,
                      "confidence": confidence, "probabilities": probabilities}
            tempo = median(tempos) if tempos else None
        logger.info('MelodIA: análisis terminado')
    finally:
        analysis_slot.release()
    return PredictResponse(
        **result,
        tempo_bpm=tempo,
        warning="Clasificación de baja confianza" if result["confidence"] < 0.50 else None,
    )
