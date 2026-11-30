from fastapi import APIRouter, HTTPException, status

from app.schemas.prediction import HealthResponse, PredictRequest, PredictResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["health"])
def health() -> HealthResponse:
    # Se conectará a la comprobación real del artefacto CNN cuando IA lo entregue.
    return HealthResponse(status="ok", model_available=False)


@router.post(
    "/predict",
    response_model=PredictResponse,
    tags=["prediction"],
    responses={503: {"description": "La CNN todavía no está disponible"}},
)
def predict(payload: PredictRequest) -> PredictResponse:
    # Punto de integración: validar/descargar URL, procesar audio y llamar
    # a la interfaz de inferencia documentada en ai/INFERENCE_CONTRACT.md.
    # No devolver predicciones ficticias mientras el modelo no esté integrado.
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail={
            "code": "MODEL_NOT_READY",
            "message": "El modelo de clasificación todavía no está disponible.",
        },
    )
