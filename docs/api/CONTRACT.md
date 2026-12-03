# Contrato de comunicación MelodIA

Versión: 1.0  
Estado: contrato acordado para la integración inicial.

Este documento es la fuente común para frontend, backend e IA. Si cambia un campo, los tres módulos deben actualizarse en el mismo cambio.

## 1. Flujo

1. El frontend recibe una URL HTTPS directa a un MP3/WAV y envía JSON al backend.
2. El backend valida la URL y su destino público (incluidos DNS y redirecciones), descarga temporalmente el audio autorizado y comprueba el contenido real, el tamaño y la duración.
3. El backend procesa el audio con la configuración aprobada y calcula BPM.
4. El backend llama al módulo de inferencia CNN entregado por `ai/`.
5. El backend devuelve una respuesta JSON al frontend.
6. Los temporales se eliminan siempre, incluso ante errores.

El modo local admite enlaces de YouTube autorizados con `MELODIA_ENABLE_YOUTUBE=1`, FFmpeg y ffprobe. La UI obtiene las clases activas de `GET /health` en el campo `classes`.

## 2. Base URL y rutas

En desarrollo, la base URL por defecto es `http://localhost:8000`.

| Método | Ruta | Uso |
|---|---|---|
| GET | `/health` | Estado de API y disponibilidad del modelo |
| POST | `/predict` | Clasificar un audio indicado por URL |

## 3. Solicitud POST /predict

Content-Type: `application/json`

```json
{
  "url": "https://ejemplo.com/audio/cancion.mp3"
}
```

Reglas:
- `url` es obligatoria.
- Solo HTTPS.
- Debe ser un enlace directo y autorizado a MP3 o WAV.
- Máximo 50 MB.
- Duración mínima: 10 segundos.
- El servidor debe bloquear loopback, redes privadas, link-local, destinos reservados y cambios DNS/redirecciones hacia esos destinos.
- El backend debe verificar el tipo real del contenido; no confiar únicamente en extensión o Content-Type.
- Timeouts y límites de descarga deben aplicarse en servidor.

## 4. Respuesta exitosa (200)

```json
{
  "genre": "vallenato",
  "confidence": 0.87,
  "probabilities": [
    { "genre": "vallenato", "probability": 0.87 },
    { "genre": "cumbia", "probability": 0.08 },
    { "genre": "salsa", "probability": 0.05 }
  ],
  "tempo_bpm": 120,
  "warning": null
}
```

- `genre`: etiqueta con mayor probabilidad si alcanza 0.50, o `null` cuando el modelo rechaza la pista.
- `confidence`: probabilidad máxima, número entre 0 y 1.
- `probabilities`: distribución entregada por la CNN; cada probabilidad está entre 0 y 1. La suma debe ser aproximadamente 1.
- `tempo_bpm`: BPM numérico o `null` si no se pudo estimar.
- `warning`: texto o `null`. Si `confidence < 0.50`, debe contener exactamente `Clasificación de baja confianza`.
- No redondear ni inventar métricas para aparentar certeza. El ejemplo es ilustrativo, no un resultado real.

## 5. Errores

Todos los errores de aplicación usan esta forma:

```json
{
  "error": {
    "code": "INVALID_AUDIO_URL",
    "message": "La URL debe ser HTTPS y apuntar directamente a un MP3 o WAV.",
    "details": null
  }
}
```

Códigos previstos:

| HTTP | code | Significado |
|---|---|---|
| 400 | INVALID_AUDIO_URL | URL ausente, mal formada o esquema no HTTPS |
| 400 | UNSUPPORTED_AUDIO | No es un MP3/WAV directo válido |
| 400 | AUDIO_TOO_SHORT | Duración inferior a 10 segundos |
| 400 | SILENT_AUDIO | No hay señal sonora suficiente |
| 413 | AUDIO_TOO_LARGE | Supera 50 MB |
| 422 | INVALID_REQUEST | JSON o campos inválidos |
| 502 | AUDIO_SOURCE_ERROR | No se pudo obtener/leer el audio remoto |
| 503 | MODEL_NOT_READY | CNN no instalada o no disponible |
| 500 | INTERNAL_ERROR | Error inesperado; no exponer trazas internas |

La API puede devolver otros códigos HTTP de transporte, pero los errores de aplicación deben conservar el objeto `error`.

## 6. Respuesta GET /health

Mientras la CNN no esté instalada:

```json
{
  "status": "ok",
  "model_available": false
}
```

Cuando el backend pueda cargar y verificar la CNN, `model_available` será `true`. La salud de la API no implica que el modelo esté listo.

## 7. Contrato de procesamiento compartido

- Frecuencia: 22.050 Hz.
- Canales: mono.
- Audio original mínimo: 10 segundos.
- Analizar primeros 30 segundos.
- Completar con ceros si el audio real dura menos de 30 segundos.
- log-Mel: 128 bandas, FFT 2.048, hop length 512, center=True.
- Entrada CNN esperada: `(128, 1292, 1)`.
- BPM se calcula sobre audio real, nunca sobre el padding artificial.

El mismo preprocesamiento y orden de etiquetas debe usarse en entrenamiento e inferencia.

## 8. Responsables

- Frontend: consumir este contrato y mostrar estados/respuestas.
- Backend: implementar validación, descarga segura, procesamiento, BPM, inferencia y limpieza temporal.
- IA: entregar una función de inferencia estable y los artefactos/versiones documentados. La CNN es el modelo principal; Random Forest es solo comparativo.

## 9. Criterio de integración

La integración se considera lista cuando el backend tiene la CNN disponible, las pruebas de contrato pasan y una URL de audio autorizada completa el flujo de extremo a extremo. La API responde `503 MODEL_NOT_READY` mientras el artefacto CNN falte o no supere la verificación.
