# Frontend — Integrante 1

Interfaz de MelodIA con React y Material UI.

## Responsabilidades

- Campo para URL HTTPS directa de MP3/WAV (sin carga manual).
- Reproductor de audio cuando el enlace permita reproducción desde el navegador.
- Estados de selección, validación, procesamiento, resultados y error.
- Consumo de la API REST del backend.
- Visualización del género, probabilidades, BPM y advertencia de baja confianza.
- Diseño adaptable y accesible.

## Organización

- `src/pages/`: páginas.
- `src/components/`: componentes reutilizables.
- `src/services/`: comunicación HTTP con FastAPI.
- `src/hooks/`: hooks propios.
- `src/styles/`: estilos y tema.
- `src/assets/`: recursos estáticos.

No realizar clasificación musical en el navegador. La validación del frontend mejora la experiencia, pero el backend siempre debe repetir las validaciones de seguridad y contenido.
