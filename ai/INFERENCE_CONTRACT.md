# Contrato de inferencia IA ↔ Backend

Responsable: integrante 3 (IA). Consumidor: integrante 2 (backend).

## Entrega mínima

El módulo IA debe exponer una interfaz Python estable equivalente a:

```python
def predict_log_mel(log_mel):
    """
    Entrada:
      log_mel: array NumPy float32 con forma (128, 1292, 1).

    Salida:
      dict con:
        genre: str
        confidence: float entre 0 y 1
        probabilities: lista de {"genre": str, "probability": float}
    """
```

La función debe cargar/usar la CNN entrenada en formato .keras. No debe descargar audios ni conocer URLs; el backend se encarga de obtener y procesar el audio.

## Artefactos que se entregan al backend

- Modelo CNN en formato `.keras`.
- Archivo de etiquetas que preserve exactamente el orden de clases usado durante entrenamiento.
- Configuración de preprocesamiento y versión del modelo.
- Dependencias y pasos de carga.
- Métricas reales de evaluación y reporte.

Random Forest se conserva para experimentación y comparación; no reemplaza a la CNN en el endpoint de producción.

## Invariantes

- Entrada de CNN: `(128, 1292, 1)`.
- log-Mel de 128 bandas, FFT 2048, hop 512, center=True.
- El mismo preprocesamiento y orden de clases en entrenamiento y predicción.
- Probabilidades en rango [0, 1], suma aproximada 1.
- `confidence` coincide con la probabilidad máxima.
- No generar valores simulados si falta el modelo o sus etiquetas: informar indisponibilidad.

## Definición pendiente antes de integrar

El equipo debe acordar el nombre real del módulo Python, ubicación del artefacto, versión de TensorFlow/Keras y formato final del archivo de etiquetas. Documentar esos valores aquí antes de conectar la carga del modelo.
