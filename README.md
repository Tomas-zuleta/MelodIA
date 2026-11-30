# MelodIA

Aplicación web para clasificar géneros musicales mediante una CNN entrenada con espectrogramas log-Mel y comparar su rendimiento con un modelo Random Forest.

## Estructura

- `frontend/`: interfaz React + Material UI (Integrante 1).
- `backend/`: API FastAPI, validación segura de URL y procesamiento de audio (Integrante 2).
- `ai/`: datasets, entrenamiento, evaluación y artefactos de CNN/Random Forest (Integrante 3).
- `docs/`: documentación de arquitectura, API y modelos.

Los documentos de alcance y decisiones del proyecto están en la raíz: `Constitution.md`, `Project_spec.md`, `Plan.md` y `Tasks.md`. Deben prevalecer sobre cualquier decisión de implementación.

## Alcance de entrada

La aplicación recibe una URL HTTPS directa a un archivo MP3 o WAV; no se implementa subida manual. El backend debe validar destino público, DNS y redirecciones para prevenir SSRF, limitar la descarga a 50 MB y eliminar los archivos temporales incluso si ocurre un error. No se deben intentar extraer audios de plataformas ni eludir DRM o restricciones de acceso.

## Configuración de audio compartida

- 22.050 Hz, mono.
- Duración mínima original: 10 segundos.
- Analizar los primeros 30 segundos y completar con ceros cuando corresponda.
- Espectrograma log-Mel: 128 bandas, FFT 2.048 y hop length 512.
- Entrada esperada de la CNN: 128 × 1292 × 1.

El preprocesamiento de entrenamiento y predicción debe ser idéntico. Los cambios a estos parámetros requieren acuerdo entre backend e IA y actualización de la documentación.

## Responsabilidades

1. **Frontend:** interfaz, validaciones de experiencia de usuario, reproductor y consumo de la API.
2. **Backend:** endpoint REST, validación SSRF/archivo, procesamiento de audio, BPM, carga y ejecución de la CNN, limpieza temporal.
3. **IA:** dataset autorizado, división sin fuga por canción, entrenamiento CNN y Random Forest, evaluación y entrega de artefactos/configuración.

La CNN es el modelo principal de predicción. Random Forest es únicamente el modelo de referencia para la comparación.

## Desarrollo

Las instrucciones específicas de instalación y ejecución se documentarán cuando se definan las dependencias y scripts de cada módulo. No se deben inventar métricas ni marcar tareas como completadas sin ejecutar las pruebas correspondientes.
