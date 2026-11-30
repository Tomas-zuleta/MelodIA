# Arquitectura

La solución se divide en tres módulos desplegables/desarrollables por separado:

1. React + Material UI: presentación e interacción.
2. FastAPI: API, seguridad de URL, descarga temporal, procesamiento de audio e inferencia.
3. IA: datasets, entrenamiento, evaluación y artefactos de modelos.

Flujo: navegador → API FastAPI → validación/descarga temporal → procesamiento de audio → CNN → respuesta JSON → interfaz.

La CNN es el modelo de producción. Random Forest se utiliza para comparación experimental. Los documentos de la raíz definen el alcance aprobado.
