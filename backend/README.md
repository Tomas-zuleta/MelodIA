# Backend — Integrante 2

API REST con FastAPI y servicios Python.

## Ejecutar el esqueleto de API

Desde la carpeta `backend/`:

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# Copiar .env.example como .env y ajustar CORS_ORIGINS si es necesario.
uvicorn app.main:app --reload
```

Documentación interactiva: `http://localhost:8000/docs`.

## Contrato

- `GET /health`: informa disponibilidad de API y modelo.
- `POST /predict`: recibe JSON `{"url":"https://..."}`.
- Especificación compartida: `../docs/api/CONTRACT.md` y `../docs/api/openapi.yaml`.

El endpoint de predicción devuelve temporalmente `503 MODEL_NOT_READY` hasta que se implementen la descarga segura, el procesamiento y la integración con la CNN real. No devuelve predicciones inventadas.

## Responsabilidades

- Validación SSRF completa (HTTPS, DNS, IP pública, redirecciones).
- Descarga directa autorizada, máximo 50 MB y timeout.
- Verificación de formato real MP3/WAV, duración mínima de 10 segundos y señal suficiente.
- Procesamiento Librosa/NumPy conforme a la configuración aprobada.
- BPM calculado sin incluir padding.
- Inferencia mediante el contrato `ai/INFERENCE_CONTRACT.md`.
- Limpieza garantizada de temporales.
