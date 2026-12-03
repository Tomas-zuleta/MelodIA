# Dataset de entrenamiento - MelodIA IA

La ejecución vigente, sus particiones y la cobertura verificada se documentan en [Resultados](RESULTADOS.md). Las cifras y procedimientos siguientes corresponden al trabajo anterior.


## Resumen ejecutivo

El dataset utilizado para entrenar y evaluar los modelos de MelodIA se construyo exclusivamente a partir de audios disponibles localmente, con procedencia y licencia verificables fila por fila. No se inventaron grabaciones, etiquetas, licencias ni conteos.

**Resultado del curado:**
- 300 segmentos de audio (296 pistas/grabaciones originales unicas)
- 10 generos con al menos 7 pistas originales cada uno (minimo tecnico para particionar sin fuga)
- Division aproximadamente 70% entrenamiento / 15% validacion / 15% prueba, por pista original
- Todas las fuentes son de uso no comercial

## Archivos generados (locales, no commitados por politica de repositorio)

- `ai/dataset/metadata.csv` - manifiesto curado: una fila por segmento con track_id, file_path, genre, dataset_name, source, license y artist_id.
- `ai/dataset/trainable_labels.json` - 10 clases sobre las que realmente se entrenaron los modelos.
- `data/external/combined-before-acoustic-review.csv` - manifiesto intermedio (306 filas, 13 generos) ya revisado: archivos existentes, checksums SHA-256 verificados y campos de procedencia completos.
- `ai/reports/acoustic-final.json` - auditoria de huellas digitales (Chromaprint/fpcalc) para detectar duplicados cercanos y riesgo de fuga.

## Fuentes de datos verificadas

| Fuente | Segmentos | Pistas unicas | Licencia del audio | Uso |
|---|---:|---:|---|---|
| MTG-Jamendo | 265 | 265 | CC BY 3.0, CC BY-NC 3.0, CC BY-SA 3.0, CC BY-NC-SA 3.0 (valor exacto por pista, revisado) | No comercial / investigacion academica |
| ACMUS-MIR (subconjunto ritmo) | 35 | 35 | CC BY-NC-SA 4.0 | No comercial, compartir bajo iguales condiciones |

Notas de procedencia:
- MTG-Jamendo: los metadatos son CC BY-NC-SA 4.0, pero cada grabación tiene su propia licencia individual documentada por los mantenedores. El conjunto esta restringido expresamente a uso no comercial e investigacion academica; cualquier uso comercial requiere autorizacion escrita previa de Jamendo S.A. Solo se incluyeron pistas cuyo valor exacto de licencia estuvo en la lista permitida revisada.
- ACMUS-MIR: audio y anotaciones bajo CC BY-NC-SA 4.0 (no comercial, compartir-igual). Se uso solo si la distribucion prevista del proyecto cumple esos terminos.
- Ninguna fuente proporciona grabaciones de los generos colombianos merengue, vallenato, champeta, porro ni musica popular colombiana localmente, ni de cumbia/currulao con suficiente representacion.

## Distribucion final por genero (pistas originales unicas)

| Genero | Pistas | Origen principal |
|---|---:|---|
| bambuco | 31 | ACMUS-MIR |
| electronica | 83 | MTG-Jamendo |
| hip_hop | 25 | MTG-Jamendo |
| jazz | 19 | MTG-Jamendo |
| musica_clasica | 37 | MTG-Jamendo |
| pop | 36 | MTG-Jamendo |
| reggaeton | 10 | MTG-Jamendo |
| rnb | 10 | MTG-Jamendo |
| rock | 36 | MTG-Jamendo |
| salsa | 9 | MTG-Jamendo |
| **Total** | **296** | |

## Generos NO incluidos en el entrenamiento (bloqueo real documentado)

El alcance original contempla 20 generos aprobados. Con los datos verificados disponibles localmente, no fue posible incluir los siguientes porque no hay grabaciones autorizadas o estan por debajo del minimo de 7 pistas originales requerido para particionar entrenamiento/validacion/prueba sin fuga (req. RN-26, RN-32, validate_genre_coverage):

- Sin audio disponible (0 pistas): merengue, vallenato, champeta, porro, musica_popular_colombiana.
- Audio insuficiente (< 7 pistas originales): cumbia (1), currulao (1), trap (4).

Esto es un **bloqueo real**: no se inventaron grabaciones ni etiquetas para completar los 20 generos. Los modelos entrenados cubren los 10 generos anteriores. La ampliacion a los 20 generos requiere fuentes adicionales autorizadas (por ejemplo, colecciones colombianas revisadas) y sera documentada como trabajo pendiente.

## Prevencion de fuga de datos y duplicados

1. **Duplicados exactos:** `read_audio_manifest()` calcula el SHA-256 de cada archivo de audio y elimina copias exactas dentro de una misma grabacion. Rechaza archivos con checksum declarado que no coincida y grabaciones con IDs de grabacion conflictivas para el mismo audio.
2. **Duplicados cercanos / riesgo de fuga:** la auditoria de huellas digitales (`ai/reports/acoustic-final.json`, fpcalc/Chromaprint) pareo segmentos muy similares. Los pares de near-duplicados del cluster mtg-clips 1351475-1351478 (similitud 0.91-0.999) no forman parte del manifiesto de entrenamiento curado, por lo que no introdujeron fuga entre particiones.
3. **Division por pista original:** `split_by_track()` particiona por `track_id` (identidad de la grabacion original), nunca por segmento ni archivo. Todos los segmentos de una misma grabacion permanecen en la misma particion.
4. **Separacion por artistas cuando es viable:** cuando `artist_id` esta disponible (pistas MTG-Jamendo), `split_by_track()` usa `StratifiedGroupKFold` agrupando por artista para evitar que un mismo artista aparezca en entrenamiento y prueba. Las pistas ACMUS-MIR no traen `artist_id` y se agrupan por `track_id`.
5. **No hay superposicion:** el codigo valida que no exista interseccion de pistas entre train/validacion/test y que cada genero este representado en las tres particiones.
6. **El conjunto de prueba nunca se usa para ajustar hiperparámetros ni para seleccionar pesos.**

## Criterios de etiquetado

Cada segmento tiene un genero principal unico proveniente de la anotacion de su fuente (etiqueta de genero MTG-Jamendo o anotacion ACMUS-MIR). Se excluyeron ejemplos con genero ambiguo o multi-etiqueta no resuelto. El orden canonico de clases se guarda junto al modelo (`melodia_labels.json`) para que entrenamiento e inferencia usen exactamente las mismas etiquetas (CA-47, CA-48).

## Limitaciones del dataset

- Desbalance entre generos (electronica 83 vs salsa 9).
- Poca representacion de algunos generos (reggaeton, rnb, salsa con 9-10 pistas), lo que limita la fiabilidad de las metricas individuales para esos generos.
- Uso restringido a no comercial / investigacion academica (MTG-Jamendo y ACMUS-MIR).
- Falta de datos para 10 de los 20 generos aprobados (bloqueo documentado arriba).
