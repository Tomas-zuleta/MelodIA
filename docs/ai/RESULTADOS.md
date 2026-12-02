# Resultados de evaluacion - MelodIA IA

## Modelo evaluado y alcance real

Los modelos se entrenaron y evaluaron con datos reales verificados locales (300 segmentos, 296 pistas originales, 10 generos). Debido a un **bloqueo real de datos** documentado en `docs/ai/DATASET.md`, no fue posible cubrir los 20 generos aprobados: 10 generos no tienen audio autorizado disponible (merengue, vallenato, champeta, porro, musica_popular_colombiana) y 3 estan por debajo del minimo de 7 pistas originales requerido para particionar sin fuga (cumbia 1, currulao 1, trap 4). Los modelos cubren los 10 generos con datos suficientes.

No se inventaron metricas, resultados ni etiquetas. Todos los valores a continuacion se obtuvieron ejecutando el pipeline sobre el conjunto de prueba independiente (42 pistas), nunca usado para entrenar ni ajustar hiperparametros.

## Random Forest (modelo de referencia)

- Pistas de prueba: 42
- Exactitud (accuracy): 0.4286 (42.86%)
- Precision macro: 0.3292
- Recall macro: 0.3948
- F1-score macro: 0.3304
- Archivo: `ai/reports/random_forest_metrics.json`
- Matriz de confusion: `ai/reports/random_forest_metrics.confusion.png`
- Modelo: `ai/artifacts/melodia_random_forest.joblib`

Metricas individuales por genero (precision / recall / F1, soporte):
| Genero | Precision | Recall | F1 | Soporte |
|---|---:|---:|---:|---:|
| bambuco | 0.714 | 1.000 | 0.833 | 5 |
| electronica | 0.667 | 0.182 | 0.286 | 11 |
| hip_hop | 0.286 | 0.667 | 0.400 | 3 |
| jazz | 0.200 | 0.500 | 0.286 | 2 |
| musica_clasica | 0.800 | 0.800 | 0.800 | 5 |
| pop | 0.125 | 0.200 | 0.154 | 5 |
| reggaeton | 0.000 | 0.000 | 0.000 | 1 |
| rnb | 0.000 | 0.000 | 0.000 | 1 |
| rock | 0.500 | 0.600 | 0.545 | 5 |
| salsa | 0.000 | 0.000 | 0.000 | 4 |

Observaciones: el Random Forest es un baseline modesto, fuertemente limitado por el tamaño reducido y el desbalance del conjunto de prueba (varios generos con 1-5 pistas de prueba). Sirve unicamente como modelo de comparacion (RF-25, RN-23).

## CNN (modelo principal)

Estado: entrenamiento en curso sobre CPU. Cuando finalice, se reportaran aqui:
- Exactitud, precision, recall, F1 y macro F1 sobre el conjunto de prueba (42 pistas).
- Matriz de confusion (`ai/reports/cnn_metrics.confusion.png`).
- Metricas individuales por genero.
- Curvas de entrenamiento/validacion (`ai/artifacts/melodia_cnn.training.png`).
- Modelo: `ai/artifacts/melodia_cnn.keras`.

Nota sobre la meta del 80% (RNF-11, CA-28): es un objetivo a evaluar, no un resultado garantizado. Dado el volumen reducido de datos (296 pistas, 10 clases, desbalanceado) y el entrenamiento en CPU, es muy probable que la CNN no alcance el 80% de exactitud sobre el conjunto de prueba. Si no se alcanza, se documentara el incumplimiento real y se revisara el modelo sin usar los datos de prueba para ajustarlo (Plan.md seccion 9, riesgo 6).

## Comparacion de modelos

Se genera con `ai.src.evaluation.compare_models` exigiendo que ambos modelos se evalúen sobre las mismas pistas de prueba y el mismo orden de clases (CA-35, CA-36). Resultado:
- Archivo: `ai/reports/model_comparison.json`

Se rellenara al finalizar el entrenamiento de la CNN.

## Verificacion de integración backend + IA

Se ejecuta `backend/tests/test_integration_real_audio.py`, que comprueba:
- El backend procesa un archivo de audio real y genera un espectrograma log-Mel de dimensiones (128, 1292, 1).
- La CNN devuelve una prediccion valida: genero, confianza y probabilidades que suman ~1 sobre las clases entrenadas.
- El umbral de baja confianza (< 0.50) activa la advertencia correspondiente.
- Los archivos temporales se eliminan despues del procesamiento.

Requisito previo: el archivo `ai/artifacts/melodia_cnn.keras` debe existir (entrenamiento finalizado).

## Reproducibilidad

- Semilla fija: 42.
- Division de datos registrada en `melodia_cnn.partitions.csv` (train/validacion/prueba por track_id).
- Configuracion de preprocesamiento guardada en `melodia_preprocessing_config.json` (idéntica en entrenamiento e inferencia).
- Orden de etiquetas guardado en `melodia_labels.json`.
- Dos tasas de aprendizaje comparadas (1e-3 y 3e-4) sobre identicas particiones; se eligio la de menor perdida de validacion.
- El conjunto de prueba nunca se uso para entrenamiento ni seleccion de pesos.
