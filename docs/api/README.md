# Contrato de API

El contrato definitivo se acuerda entre frontend y backend y se documenta aquí antes de integrar.

## Endpoint previsto

- Método: `POST`
- Ruta: `/predict`
- Entrada JSON: `{"url":"https://..."}`
- La URL debe apuntar directamente a un MP3 o WAV accesible de forma autorizada.

La respuesta debe contemplar género principal, probabilidades, BPM y advertencias/errores según `Project_spec.md`. Definir nombres y tipos exactos de campos antes de implementar la integración.

El backend es la autoridad para validar URL, destino, formato, tamaño, duración y seguridad SSRF. El frontend no sustituye estas validaciones.
