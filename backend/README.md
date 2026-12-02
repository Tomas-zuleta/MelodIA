# Backend de MelodIA

La API FastAPI recibe enlaces HTTPS directos a MP3/WAV y devuelve el género, la distribución de probabilidades y el tempo estimado.

## Ejecutar en Windows

Desde la raíz del repositorio, con Python 3.11 o 3.12:

```powershell
py -3.12 -m venv backend/.venv
backend/.venv/Scripts/python -m pip install -r backend/requirements.txt
backend/.venv/Scripts/python -m uvicorn app.main:app --app-dir backend --reload
```

En macOS o Linux, usa `python3.12 -m venv backend/.venv` y `backend/.venv/bin/python` para los otros comandos.

La documentación interactiva está en http://localhost:8000/docs. Configura `CORS_ORIGINS` como variable de entorno para cambiar el origen permitido. Para usar un archivo local, copia `backend/.env.example` a `backend/.env` y añade `--env-file backend/.env` al comando de Uvicorn.

## API

- `GET /health` informa si la API está disponible y si la CNN ha superado una inferencia de verificación.
- `POST /predict` recibe JSON con el campo `url`. El contrato completo está en [Contrato de API](../docs/api/CONTRACT.md).
- Instala la CNN entrenada en `ai/artifacts/melodia_cnn.keras` y reinicia el servidor después de actualizarla. Mientras falte, las solicitudes válidas de predicción devuelven `503 MODEL_NOT_READY`. Consulta el [contrato de inferencia](../ai/INFERENCE_CONTRACT.md) para generar el artefacto.

## Procesamiento

La descarga verifica todos los resultados DNS y conecta directamente a una IP pública validada. Conserva el hostname para TLS y valida de nuevo cada redirección. Aplica un máximo de 50.000.000 bytes, cinco redirecciones, 30 segundos en total y hasta ocho segundos por operación de red. Los archivos temporales se eliminan al salir del procesamiento.

El formato se identifica con libsndfile. El backend decodifica hasta 30 segundos, exige diez segundos originales y aplica un umbral inicial de silencio de RMS inferior a 0,0001 (−80 dBFS) sobre la señal mono antes del relleno. El preprocesamiento log-Mel se comparte con el entrenamiento. El tempo se estima sobre la señal real y se devuelve como `null` cuando la detección no encuentra un ritmo válido.

## Pruebas

Desde la raíz del repositorio, con el entorno virtual activo:

```powershell
python -m pip install pytest httpx
python -m pytest -o pythonpath=backend backend/tests ai/tests/test_prediction.py ai/tests/test_preprocessing.py
```

Las pruebas de contrato usan audios generados y sustituyen la clasificación en las pruebas de respuesta exitosa. Para una verificación de producción, instala la CNN entrenada y envía a `POST /predict` una URL autorizada de audio.
