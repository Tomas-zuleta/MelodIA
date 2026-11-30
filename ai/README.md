# IA y datos — Integrante 3

Módulo independiente de preparación de datos, entrenamiento y evaluación.

## Responsabilidades

- Revisar licencias, procedencia, calidad y etiquetas de datasets autorizados.
- Incluir los géneros internacionales y colombianos definidos en las especificaciones.
- Separar entrenamiento/validación/prueba aproximadamente 70/15/15 por canción, evitando fuga entre conjuntos.
- Implementar preprocesamiento idéntico al acordado con backend.
- Entrenar CNN con TensorFlow/Keras usando espectrogramas log-Mel.
- Entrenar Random Forest con características numéricas como modelo de referencia.
- Evaluar ambos modelos sobre las mismas canciones de prueba.
- Documentar accuracy, precision, recall, F1-score, F1 macro y matrices de confusión.
- Entregar el modelo CNN `.keras`, etiquetas y configuración de preprocesamiento.

No inventar métricas ni afirmar que se alcanzó la meta del 80 % sin evaluación real. Los datos y modelos generados localmente no se deben subir al repositorio salvo autorización y revisión de tamaño/licencia.
