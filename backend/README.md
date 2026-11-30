# Backend — Integrante 2

API REST con FastAPI y servicios Python.

## Responsabilidades

- Definir y documentar el contrato JSON de la API.
- Implementar `POST /predict` recibiendo `{"url":"https://..."}`.
- Validar esquema HTTPS, DNS, IP pública, redirecciones y destino para prevenir SSRF.
- Descargar únicamente audio directo y autorizado, con límite de 50 MB y timeout.
- Verificar el formato real MP3/WAV, duración mínima de 10 segundos y presencia de señal.
- Procesar con Librosa/NumPy: 22.050 Hz, mono, fragmento de 30 segundos, padding y log-Mel.
- Estimar BPM usando audio real, sin contar el padding.
- Cargar y ejecutar la CNN entregada por el módulo `ai/`.
- Eliminar archivos temporales en un bloque de limpieza garantizada, también ante errores.

El backend integra los modelos; no es responsable de entrenarlos. Mantener separado el acceso HTTP, la lógica de negocio, el procesamiento y la inferencia.
