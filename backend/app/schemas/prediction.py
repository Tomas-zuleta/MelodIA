from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: HttpUrl

    @field_validator("url")
    @classmethod
    def require_https(cls, value: HttpUrl) -> HttpUrl:
        if value.scheme != "https":
            raise ValueError("La URL debe utilizar HTTPS.")
        return value


class GenreProbability(BaseModel):
    genre: str = Field(min_length=1)
    probability: float = Field(ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    genre: str | None = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: list[GenreProbability]
    tempo_bpm: float | None = Field(default=None, ge=0.0)
    warning: str | None = None


class HealthResponse(BaseModel):
    status: str = "ok"
    model_available: bool
    classes: list[str] = Field(default_factory=list)


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: dict | list | str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
