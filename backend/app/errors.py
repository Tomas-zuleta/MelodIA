from fastapi import HTTPException

ERRORS = {
    'ANALYSIS_BUSY': (503, 'Ya hay un análisis en curso. Espera a que termine.'),
    "YOUTUBE_TOOLS_MISSING": (503, "Instala FFmpeg y FFprobe y reinicia el backend."),
    "YOUTUBE_BUSY": (503, "Ya hay una descarga de YouTube en curso. Intenta más tarde."),
    "YOUTUBE_TIMEOUT": (502, "YouTube no entregó el fragmento dentro de 90 segundos."),
    "YOUTUBE_DISABLED": (503, "Activa el modo local de YouTube para analizar audio autorizado."),
    "YOUTUBE_SOURCE_ERROR": (502, "No se pudo obtener el audio de YouTube. Verifica el enlace, yt-dlp y FFmpeg."),
    "INVALID_AUDIO_URL": (400, "La URL debe ser HTTPS, tener un destino público y apuntar a un MP3, WAV o video de YouTube válido."),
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
