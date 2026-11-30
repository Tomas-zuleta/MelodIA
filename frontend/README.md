# Frontend — Integrante 1

Interfaz React + Material UI. La comunicación HTTP compartida está en `src/services/api.js`.

## Configurar API

Copiar `.env.example` a `.env` y configurar `VITE_API_BASE_URL` (por defecto `http://localhost:8000`).

## Funciones de servicio

- `predictAudio(url)`: envía `POST /predict` con JSON `{"url": "..."}`.
- `getHealth()`: consulta `GET /health`.
- `ApiError`: expone `message`, `code`, `status` y `details`.

El frontend solo hace validaciones de experiencia de usuario. La seguridad y validación definitiva de URL y audio corresponde al backend.
