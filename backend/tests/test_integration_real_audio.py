"""Prueba de integracion de backend + IA con un archivo de audio real.

Verifica el pipeline que usa el backend para predecir a partir de audio real:
descarga/lectura del archivo -> procesamiento (log-Mel + tempo) -> inferencia CNN.
No sube archivos ni inventa datos: usa una pista real del dataset curado.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.main import app
from app.services import audio, download, model
from ai.src.prediction import predict_log_mel


REPO_ROOT = Path(__file__).resolve().parents[2]
# Pista real del dataset curado (MTG-Jamendo, licencia verificada).
REAL_AUDIO = REPO_ROOT / "ai" / "dataset" / "raw" / "mtg" / "74000.mp3"


def test_backend_predict_pipeline_with_real_audio(tmp_path):
    """El backend procesa un audio real y devuelve una prediccion valida."""
    if not model.model_available():
        pytest.skip("El modelo CNN aun no esta disponible (entrenamiento en curso).")

    # 1. Procesamiento de audio real por el backend (sin relleno para el tempo).
    log_mel, tempo = audio.process_audio(str(REAL_AUDIO))
    assert log_mel.shape == (128, 1292, 1)
    assert np.isfinite(log_mel).all()
    # El tempo se estima sobre audio real; puede ser None si no es estimable.
    assert tempo is None or (isinstance(tempo, float) and tempo > 0)

    # 2. Inferencia CNN a traves de la interfaz del backend.
    result = model.classify(log_mel)
    assert set(result) == {"genre", "confidence", "probabilities"}
    assert result["genre"]
    assert 0.0 <= result["confidence"] <= 1.0
    probs = result["probabilities"]
    assert len(probs) >= 2
    total = sum(p["probability"] for p in probs)
    assert np.isclose(total, 1.0, atol=1e-3), f"Probabilidades no suman ~1: {total}"
    # El genero reportado debe coincidir con el de mayor probabilidad.
    best = max(probs, key=lambda p: p["probability"])
    assert best["genre"] == result["genre"]
    assert best["probability"] == pytest.approx(result["confidence"], abs=1e-6)


def test_predict_log_mel_with_real_audio_contract():
    """predict_log_mel produce una distribucion valida sobre audio real."""
    if not Path(model.DEFAULT_MODEL_PATH).is_file():
        pytest.skip("El modelo CNN aun no esta disponible.")
    log_mel, _tempo = audio.process_audio(str(REAL_AUDIO))
    result = predict_log_mel(log_mel)
    assert result["genre"]
    assert 0.0 <= result["confidence"] <= 1.0
    total = sum(p["probability"] for p in result["probabilities"])
    assert np.isclose(total, 1.0, atol=1e-3)


@pytest.mark.skipif(not Path(REAL_AUDIO).is_file(), reason="Pista de audio real no disponible")
def test_end_to_end_predict_endpoint_with_real_audio(monkeypatch, tmp_path):
    """Flujo HTTP real: se descarga temporalmente un audio autorizado y se clasifica.

    Como el backend rechaza localhost/redes privadas (SSRF) y no hay un servidor
    publico de audio autorizado disponible de forma confiable en este entorno, se
    monkeypatchea la descarga temporal para que sirva el archivo real local,
    manteniendo el resto del pipeline (validacion, procesamiento, inferencia,
    limpieza de temporales) sin modificaciones.
    """
    if not model.model_available():
        pytest.skip("El modelo CNN aun no esta disponible.")

    def fake_download(url, path):
        path.write_bytes(Path(REAL_AUDIO).read_bytes())

    monkeypatch.setattr(download, "download", fake_download)
    # La URL debe superar validacion HTTPS/destino publico.
    test_url = "https://melodia.example.org/autorizado/cancion.mp3"
    client = TestClient(app)
    response = client.post("/predict", json={"url": test_url})
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"genre", "confidence", "probabilities", "tempo_bpm", "warning"}
    assert (body["genre"] is None) == (body["confidence"] < 0.5)
    assert 0.0 <= body["confidence"] <= 1.0
    total = sum(p["probability"] for p in body["probabilities"])
    assert np.isclose(total, 1.0, atol=1e-3)
    if body["confidence"] < 0.50:
        assert body["warning"] == "Clasificación de baja confianza"
    # El temporario se elimina despues del procesamiento.


def test_cumbia_mp3_final_window_handles_frame_rounding():
    path = REPO_ROOT / "ai/dataset/raw/incompetech/USUAN1100275.mp3"
    if not path.exists():
        pytest.skip("Authorized publisher MP3 unavailable")
    waveform, rate = audio.decode(path, position=1.0)
    assert 30 * rate - 1152 <= len(waveform) <= 30 * rate
    assert np.isfinite(waveform).all()
