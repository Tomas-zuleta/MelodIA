"""Configuracion de pruebas del backend MelodIA.

Inserta la raiz del repositorio en sys.path para que los modulos de
`app.services` puedan importar el paquete `ai` (modulo de inteligencia
artificial) sin requerir variables de entorno manuales.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPOSITORY_ROOT = str(Path(__file__).resolve().parents[2])
if _REPOSITORY_ROOT not in sys.path:
    sys.path.insert(0, _REPOSITORY_ROOT)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
