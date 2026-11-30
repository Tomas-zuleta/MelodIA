# Modelos

La CNN TensorFlow/Keras es el modelo principal y recibe espectrogramas log-Mel de dimensiones 128 × 1292 × 1. El modelo se guarda en formato `.keras`.

Random Forest es el modelo de referencia y se evalúa con características numéricas del audio. Ambos modelos se comparan sobre el mismo conjunto de prueba.

Los nombres de clases, el orden de etiquetas y la configuración de preprocesamiento deben versionarse junto al modelo. Registrar aquí arquitectura definitiva, hiperparámetros, fuentes de datos, licencias y métricas reales una vez ejecutados los experimentos.
