# Entrenamiento de modelos - MelodIA IA

La ejecución vigente, sus particiones y la cobertura verificada se documentan en [Resultados](RESULTADOS.md). Las cifras y procedimientos siguientes corresponden al trabajo anterior.


## Modelo principal: CNN (TensorFlow / Keras)

La CNN es el modelo de produccion para clasificacion de generos musicales. Recibe un espectrograma log-Mel y devuelve una distribucion de probabilidades sobre las clases entrenadas mediante softmax.

### Arquitectura definitiva

| Bloque | Capas |
|---|---|
| Entrada | `Input(shape=(128, 1292, 1), name="log_mel_input")` |
| Bloque convolucional 1 | Conv2D(32, 3x3, same, sin sesgo) → BatchNormalization → ReLU → MaxPooling2D(2x2) |
| Bloque convolucional 2 | Conv2D(64, 3x3, same, sin sesgo) → BatchNormalization → ReLU → MaxPooling2D(2x2) |
| Bloque convolucional 3 | Conv2D(128, 3x3, same, sin sesgo) → BatchNormalization → ReLU → MaxPooling2D(2x2) |
| Reduccion | GlobalAveragePooling2D |
| Densa | Dense(128, activacion ReLU, name="dense_features") |
| Regularizacion | Dropout(0.4, name="dropout") |
| Salida | Dense(num_clases, activacion softmax, name="genre_probabilities") |

- Funcion de pérdida: `sparse_categorical_crossentropy`.
- Optimizador: Adam.
- Metrica entrenada: accuracy.
- Capa de salida: neuronas igual al numero de clases entrenadas (10 en este curado, no 20 por el bloqueo de datos documentado en DATASET.md).

### Configuracion de preprocesamiento (idéntica en entrenamiento e inferencia)

Guardada junto al modelo en `melodia_preprocessing_config.json`:

- Frecuencia de muestreo: 22.050 Hz
- Canales: mono
- Minimo de audio original: 10 segundos (validado antes del relleno)
- Fragmento analizado: primeros 30 segundos
- Audios < 30 s: relleno con ceros (el relleno no se usa para el tempo ni las características numéricas)
- Audios > 30 s: recorte a los primeros 30 segundos
- Espectrograma log-Mel: 128 bandas Mel, FFT 2048, hop length 512, center=True
- Dimensiones de entrada esperadas: (128, 1292, 1)
- Conversion a decibelios: `librosa.power_to_db(mel_power, ref=1.0)` sin escalado adicional por ejemplo

Esta configuracion se conserva con el modelo para garantizar que las predicciones usen el mismo procedimiento que el entrenamiento (CA-38, CA-43, CA-47).

## Entrenamiento y optimizacion de hiperparametros

El script `ai/src/training/train.py` ejecuta el entrenamiento y guarda:
- `melodia_cnn.keras` - modelo entrenado (formato Keras).
- `melodia_labels.json` - orden de clases entrenado.
- `melodia_preprocessing_config.json` - configuracion de preprocesamiento.
- `melodia_cnn.partitions.csv` - pistas de train/validacion/prueba (para trazabilidad y deteccion de fuga).
- `melodia_cnn.history.json` - historico de ambos ensayos de aprendizaje.
- `melodia_cnn.training.png` - curvas de entrenamiento y validacion (pérdida y exactitud).

### Optimizacion de hiperparametros realizada

Se compararon dos tasas de aprendizaje sobre las mismas particiones de entrenamiento y validacion, seleccionando la que obtuvo menor perdida de validacion:

| Ensayo | Tasa de aprendizaje (inicial) |
|---|---|
| A | 1e-3 |
| B | 3e-4 |

Ambos ensayos usaron:
- Epocas maximas: 60 (con parada temprana).
- Tamaño de lote: 16.
- Semilla aleatoria fija: 42 (reproduccion).
- Early stopping: monitor `val_loss`, paciencia 7, restaurar mejores pesos.
- Reduccion de ritmo de aprendizaje: factor 0.5, paciencia 3, min_lr 1e-6.

La seleccion del mejor modelo se hizo exclusivamente con perdida de validacion. El conjunto de prueba nunca se uso para ajustar hiperparametros ni seleccionar pesos (RNF-17, RNF-19).

### Division de datos

- 70% entrenamiento / 15% validacion / 15% prueba aproximadamente.
- Division por pista original (track_id), nunca por segmento.
- Estratificada por genero para que cada genero aparezca en las tres particiones.
- Agrupamiento por artista cuando `artist_id` esta disponible (MTG-Jamendo), evitando que un artista este a la vez en entrenamiento y prueba.
- Minimo de 7 pistas originales por genero para poder particionar.

## Modelo de referencia: Random Forest

Entrenado con `ai/src/training/train_random_forest.py` sobre las mismas particiones que la CNN.

- Caracteristicas numericas de audio (excluyendo el relleno artificial de ceros):
  - MFCC (13 coeficientes, media y desviacion)
  - Chroma (media y desviacion)
  - Centroide espectral, ancho de banda espectral, rolloff espectral (media y desviacion)
  - Tasa de cruce por cero (media y desviacion)
  - Energia RMS (media y desviacion)
  - Tempo estimado (media)
- Vector de 61 caracteristicas por grabación.
- Clasificador: `RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)`.
- Guardado en `melodia_random_forest.joblib` con el listado de clases y version de características.
- Usado unicamente como modelo de referencia para comparar con la CNN (RF-25, RN-23).

## Artefactos entregados

Todos los artefactos se guardan localmente en `ai/artifacts/` (ignorado por Git segun la politica de repositorio; no se commitan binarios de modelos salvo aprobacion expresa del equipo):

- `melodia_cnn.keras` - CNN entrenada.
- `melodia_labels.json` - clases entrenadas.
- `melodia_preprocessing_config.json` - configuracion de preprocesamiento.
- `melodia_cnn.partitions.csv` - particionamiento usado (trazabilidad).
- `melodia_cnn.history.json` - historico de entrenamiento.
- `melodia_cnn.training.png` - curvas de entrenamiento/validacion.
- `melodia_random_forest.joblib` - modelo Random Forest.
- `ai/reports/cnn_metrics.json` + `cnn_metrics.confusion.png` - metricas y matriz de confusión de la CNN.
- `ai/reports/random_forest_metrics.json` + `random_forest_metrics.confusion.png` - metricas y matriz de confusión de Random Forest.
- `ai/reports/model_comparison.json` - comparacion directa de ambos modelos sobre las mismas pistas de prueba.

## Limitaciones del entrenamiento

- Entrenamiento realizado solo en CPU (sin GPU), lo que limito la cantidad de epocas y ensayos practicables.
- Dataset pequeno y desbalanceado (296 pistas, 10 clases), con pocas pistas para reggaeton, rnb y salsa.
- No se uso aumento de datos (data augmentation) por estar pendiente de aprobacion del equipo y por aplicar unicamente a entrenamiento.
- La meta de exactitud del 80% (RNF-11, CA-28) es un objetivo a evaluar, no un resultado garantizado; los resultados reales se documentan en RESULTADOS.md.
