# Contrato de inferencia IA ↔ Backend

Responsable: integrante 3 (IA). Consumidor: integrante 2 (backend).

## Interfaz implementada

El módulo expone la función:

```python
from ai.src.prediction import predict_log_mel

result = predict_log_mel(log_mel)
```

Entrada:
- `log_mel`: array NumPy convertible a `float32`, con forma exacta `(128, 1292, 1)`.

Salida:
- `genre`: identificador de género con mayor probabilidad.
- `confidence`: probabilidad máxima, entre 0 y 1.
- `probabilities`: lista de objetos `{"genre": str, "probability": float}`, en el orden canónico de `ai/labels.json`.

La función acepta opcionalmente `model_path` para pruebas o configuraciones alternativas. El backend no debe descargar audios ni pasar URLs al módulo IA; debe entregar el tensor log-Mel ya procesado.

## Ubicación y artefactos

- Implementación de inferencia: `ai/src/prediction.py`.
- Modelo CNN: `ai/artifacts/melodia_cnn.keras`.
- Etiquetas canónicas: `ai/labels.json`.
- Configuración de dimensiones y audio: `ai/src/config.py`.
- Dependencias: `ai/requirements.txt` (TensorFlow `>=2.16,<3.0`).
- Métricas CNN: `ai/reports/cnn_metrics.json`, generadas por el evaluador después del entrenamiento.

El modelo y los reportes generados permanecen fuera del control de versiones por defecto. No se debe asumir que el modelo existe antes de entrenarlo.

## Errores

- `InferenceInputError`: el tensor tiene dimensiones incorrectas o contiene valores no finitos.
- `ModelNotAvailableError`: el modelo no existe, no puede cargarse o devuelve una salida incompatible.

El backend debe convertir estos errores en respuestas API controladas. Nunca debe mostrar una predicción ficticia cuando el artefacto no esté disponible.

## Invariantes

- Entrada CNN: `(128, 1292, 1)`.
- Log-Mel: 128 bandas Mel, FFT 2048, hop 512, `center=True`.
- El mismo preprocesamiento y orden de clases deben usarse durante entrenamiento e inferencia.
- Cada probabilidad debe estar en [0, 1] y la suma debe ser aproximadamente 1.
- `confidence` debe coincidir con la probabilidad máxima.
- CNN es el clasificador de producción; Random Forest es únicamente una referencia comparativa.
