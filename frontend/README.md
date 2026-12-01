# Frontend — Integrante 1

Interfaz React + Material UI. La comunicación HTTP compartida está en `src/services/api.js`.

## Ejecutar en local

Desde la raíz del repositorio:

```sh
cd frontend
npm install
npm run dev
```

Abre `http://localhost:5173`. Usa `npm run build` para generar el frontend de producción en `dist/`.

La interfaz permite previsualizar una pista mediante un enlace HTTPS directo a MP3 o WAV y consultar género, confianza, probabilidades y BPM. La clasificación depende del estado del modelo publicado por FastAPI.

## Configurar API

Copiar `.env.example` a `.env` y configurar `VITE_API_BASE_URL` (por defecto `http://localhost:8000`).

## Funciones de servicio

- `predictAudio(url)`: envía `POST /predict` con JSON `{"url": "..."}`.
- `getHealth()`: consulta `GET /health`.
- `ApiError`: expone `message`, `code`, `status` y `details`.

El frontend solo hace validaciones de experiencia de usuario. La seguridad y validación definitiva de URL y audio corresponde al backend.
