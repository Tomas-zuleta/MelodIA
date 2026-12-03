# Evaluación del clasificador de MelodIA

## Resultado del 2 de diciembre de 2026

Con las nueve clases elegibles, la CNN obtuvo 28.95% de F1 macro en validación y el bosque 24.30%. Las dos arquitecturas usaron las mismas 263 grabaciones con licencia, atribución, identificador de artista y SHA-256. La división con semilla 42 contiene 189 pistas de entrenamiento, 37 de validación y 37 de prueba. Ningún identificador de artista, nombre normalizado, pista o SHA-256 cruza particiones. Chromaprint no encontró pares candidatos entre los 263 archivos.

| Modelo | Exactitud de prueba | F1 macro | Recall macro |
|---|---:|---:|---:|
| CNN | 32.43% | 23.10% | 25.37% |
| Random Forest | 27.03% | 20.21% | 24.81% |

| Género | Pistas de prueba | Recall CNN | Recall RF |
|---|---:|---:|---:|
| hip_hop | 4 | 25.0% | 25.0% |
| reggaeton | 1 | 0.0% | 0.0% |
| pop | 5 | 20.0% | 40.0% |
| rock | 5 | 80.0% | 80.0% |
| electronica | 12 | 33.3% | 8.3% |
| jazz | 2 | 50.0% | 50.0% |
| musica_clasica | 5 | 20.0% | 20.0% |
| rnb | 2 | 0.0% | 0.0% |
| salsa | 1 | 0.0% | 0.0% |

Las métricas evalúan la primera ventana con la clase más probable. Un ensayo adicional seleccionó por F1 macro de validación una mezcla de 90% CNN y 10% bosque: validación quedó en 45.95% de exactitud y 29.11% de F1 macro, frente a 45.95% y 28.95% para la CNN. En prueba obtuvo 32.43% de exactitud y 23.10% de F1 macro, sin superar la CNN; no se promovió.

Con umbral de 0.50, la CNN emitió un género en 10 de 37 pruebas y acertó 5. En validación emitió 13 de 37 y acertó 9. El conjunto de prueba contiene una sola pista de reggaeton y una de salsa, ambas mal clasificadas antes del rechazo. La meta del 80% global sigue pendiente. Las matrices de confusión y los resultados completos se incluyen en el paquete. El ensayo previo con ocho clases obtuvo 38.89% de exactitud y 34.07% de F1 macro con otras particiones.

## Cobertura del manifiesto verificado

Pistas independientes según metadata_verified.csv. Para entrenar se exigen siete pistas por clase y representación en tres particiones disjuntas por artista.

- Con modelo: electrónica 83, música clásica 37, pop 36, rock 36, hip hop 25, jazz 19, R&B 10, reggaeton 10 y salsa 7.
- Bambuco tiene 31 grabaciones independientes en 35 segmentos. Falta la identidad del intérprete. El campo compositor no permite verificar la separación por artista. Se verificó la colección suplementaria CC BY 4.0 de Zenodo (10 pistas ACMUS-MIR), que no incluye identidad de intérprete: siete archivos son duplicados exactos del manifiesto y tres no están representados allí. No habilita una división segura por artista.
- Trap tiene 4 pistas, cumbia 2 y currulao 1. Una cumbia y la única grabación de currulao carecen de identificador de artista.
- Sin grabaciones verificadas en el manifiesto: drill, bachata, merengue, vallenato, champeta, porro y música popular colombiana.

Se revisaron ACMUS-MIR, el archivo local de etiquetas de MTG-Jamendo y resultados de Openverse/Jamendo. La búsqueda de títulos por sí sola no verifica el género ni los derechos de un remix. Se incorporaron las grabaciones originales de Kevin MacLeod «No Frills Cumbia» (USUAN1100275) y «No Frills Salsa» (USUAN1100133), de Incompetech, bajo CC BY 4.0. El catálogo del autor identifica expresamente ambos ritmos; las pistas alternativas del mismo tema quedaron fuera. La CNN anterior de nueve géneros queda disponible en ai/artifacts/demo. Su evaluación histórica (31.71% de exactitud y 18.62% de F1 macro) usa clases y pistas distintas.

## Entrenamiento y servicio

La CNN normaliza los decibelios dentro del modelo, reduce la resolución espacial antes de la primera convolución, conserva información por bandas y aplica ruido gaussiano durante el entrenamiento. Compara Adam a 0.001 y 0.0003, con planificación de tasa y parada temprana por pérdida de validación, hasta 40 épocas por candidato. Los pesos inversos a las frecuencias se calculan exclusivamente en entrenamiento. Los espectrogramas se calculan a demanda, se guardan por SHA-256 y se leen por lotes de cuatro con un lote de precarga. El bosque usa 300 árboles con un solo trabajador. Windows registró un máximo de 612.8 MiB de memoria residente para el proceso completo de entrenamiento de la CNN con caché parcialmente precalculada. El consumo total del sistema incluye otros procesos y queda sin medir.

FastAPI analiza hasta tres ventanas de 30 segundos distribuidas sobre la pista, omite ventanas silenciosas y promedia las probabilidades. Devuelve la mediana de los BPM válidos. La entrada de YouTube conserva su límite previo de 30 segundos. Para probabilidades máximas inferiores a 0.50 devuelve género nulo, advertencia, BPM y distribución por clases. Este umbral no garantiza detectar todos los géneros desconocidos.

## Pruebas de integración

La suite Python pasó 96 pruebas. Vite compiló la interfaz de producción. Chrome envió las solicitudes siguientes a una instancia real de FastAPI. Las entradas locales usaron pistas autorizadas convertidas a WAV, con sustitución únicamente de la descarga. Las entradas remotas usaron el servidor original. Las cumbias están fuera de las clases del modelo.

| Entrada esperada | Origen | HTTP | Género devuelto | Confianza |
|---|---|---:|---|---:|
| reggaeton | mtg:1377206 (WAV local) | 200 | Rechazo | 28.03% |
| rock | mtg:1079300 (WAV local) | 200 | rock | 76.72% |
| salsa | mtg:1351477 (WAV local) | 200 | Rechazo | 39.67% |
| cumbia | acmus:Concierto encuentro 2008:restantes concierto encuentro 2008, 07 pista 7.wma (WAV local) | 200 | Rechazo | 16.81% |
| reggaeton | mtg:1377206 (MP3 remoto) | 200 | Rechazo | 23.38% |
| cumbia | isrc:USUAN1100275 (MP3 remoto) | 200 | Rechazo | 21.83% |

La solicitud real de FastAPI a YouTube para «Monkeys Spinning Monkeys» de Kevin MacLeod devolvió HTTP 200. La fuente del artista y el resultado están en youtube.json. La prueba de YouTube comprueba el transporte y el procesamiento.
