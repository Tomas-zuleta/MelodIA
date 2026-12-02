from fastapi import HTTPException

ERRORS = {
    "INVALID_AUDIO_URL": (400, "La URL debe ser HTTPS, tener un destino público y apuntar directamente a un MP3 o WAV."),
    "UNSUPPORTED_AUDIO": (400, "El contenido no es un MP3 o WAV válido."),
    "AUDIO_TOO_SHORT": (400, "El audio debe durar al menos 10 segundos."),
    "SILENT_AUDIO": (400, "El audio no contiene suficiente señal sonora."),
    "AUDIO_TOO_LARGE": (413, "El audio supera el límite de 50 MB."),
    "AUDIO_SOURCE_ERROR": (502, "No fue posible descargar el audio remoto."),
    "MODEL_NOT_READY": (503, "El modelo de clasificación todavía no está disponible."),
}


class APIError(HTTPException):
    def __init__(self, code):
        status_code, message = ERRORS[code]
        super().__init__(status_code, detail={"code": code, "message": message})
