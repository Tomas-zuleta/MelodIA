import socket
from contextlib import contextmanager, nullcontext
from time import monotonic
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile
from fastapi.testclient import TestClient

from app.api import routes
from app.errors import APIError
from app.main import app
from app.services import audio, download, model

client = TestClient(app)


@pytest.mark.parametrize(("payload", "status", "code"), [
    ({}, 400, "INVALID_AUDIO_URL"),
    ({"url": "sin-esquema"}, 400, "INVALID_AUDIO_URL"),
    ({"url": "http://example.org/track.wav"}, 400, "INVALID_AUDIO_URL"),
    ({"url": "https://127.0.0.1/track.wav"}, 400, "INVALID_AUDIO_URL"),
    ({"url": 123}, 422, "INVALID_REQUEST"),
    ({"url": "https://example.org/track.wav", "extra": True}, 422, "INVALID_REQUEST"),
])
def test_invalid_requests(payload, status, code):
    response = client.post("/predict", json=payload)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


def test_missing_model(monkeypatch, tmp_path):
    monkeypatch.setattr(model, "DEFAULT_MODEL_PATH", tmp_path / "missing.keras")
    assert client.get("/health").json() == {"status": "ok", "model_available": False, "classes": []}
    response = client.post("/predict", json={"url": "https://example.org/audio"})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "MODEL_NOT_READY"


def test_rejects_dns_with_non_public_address(monkeypatch):
    records = [
        (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 443)),
        (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("192.168.1.2", 443)),
    ]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_: records)
    with pytest.raises(APIError) as error:
        download.resolve_public("example.org", 443, monotonic() + 2)
    assert error.value.detail["code"] == "INVALID_AUDIO_URL"


@pytest.mark.parametrize("declared_size", [None, 6])
def test_download_enforces_size_limit(monkeypatch, tmp_path, declared_size):
    monkeypatch.setattr(download, "MAX_BYTES", 5)
    response = Mock(status=200, length=declared_size)
    response.getheader.return_value = "identity"
    response.read1.side_effect = [b"1234", b"56", b""]
    with pytest.raises(APIError) as error:
        download.save_response(response, tmp_path / "audio", monotonic() + 2)
    assert error.value.detail["code"] == "AUDIO_TOO_LARGE"


def test_temporary_file_removed_after_failure(monkeypatch):
    paths = []

    def write_file(url, path):
        path.write_bytes(b"audio")
        paths.append(path)
        raise APIError("AUDIO_SOURCE_ERROR")

    monkeypatch.setattr(download, "download", write_file)
    with pytest.raises(APIError):
        with download.temporary_audio("https://example.org/audio"):
            pytest.fail("Download should fail before yielding")
    assert paths and not paths[0].parent.exists()


@pytest.mark.parametrize(("samples", "code"), [
    (np.zeros(22050 * 10), "SILENT_AUDIO"),
    (np.zeros(22050 * 9), "AUDIO_TOO_SHORT"),
])
def test_audio_rejected(tmp_path, samples, code):
    path = tmp_path / "recording"
    soundfile.write(path, samples, 22050, format="WAV")
    with pytest.raises(APIError) as error:
        audio.process_audio(path)
    assert error.value.detail["code"] == code


def test_wrong_container(tmp_path):
    path = tmp_path / "recording.mp3"
    soundfile.write(path, np.zeros(22050 * 10), 22050, format="FLAC")
    with pytest.raises(APIError) as error:
        audio.process_audio(path)
    assert error.value.detail["code"] == "UNSUPPORTED_AUDIO"


@pytest.mark.parametrize("format", ["WAV", "MP3"])
def test_predict_processes_real_audio_with_no_padding_for_tempo(monkeypatch, tmp_path, format):
    rate = 22050
    path = tmp_path / "recording"
    sound = 0.2 * np.sin(2 * np.pi * 440 * np.arange(rate * 12) / rate)
    soundfile.write(path, sound, rate, format=format)

    @contextmanager
    def fixture_audio(url):
        yield path

    def estimate_tempo(waveform):
        assert 11.9 * rate <= len(waveform) <= 12.1 * rate
        return 120.0

    def classify(tensor):
        assert tensor.shape == (128, 1292, 1)
        assert np.isfinite(tensor).all()
        return {
            "genre": "cumbia",
            "confidence": 0.4,
            "probabilities": [
                {"genre": "cumbia", "probability": 0.4},
                {"genre": "salsa", "probability": 0.35},
                {"genre": "vallenato", "probability": 0.25},
            ],
        }

    monkeypatch.setattr(routes, "require_model", lambda: None)
    monkeypatch.setattr(routes, "temporary_audio", fixture_audio)
    monkeypatch.setattr(routes, "classify", classify)
    monkeypatch.setattr(audio, "estimate_tempo", estimate_tempo)
    response = client.post("/predict", json={"url": "https://example.org/audio"})
    assert response.status_code == 200
    assert response.json()["genre"] is None
    assert response.json()["tempo_bpm"] == 120.0
    assert response.json()["warning"] == "Clasificación de baja confianza"


def test_redirect_validates_new_destination_before_connecting(monkeypatch, tmp_path):
    response = Mock(status=302)
    response.getheader.return_value = "https://127.0.0.1/audio"
    connection = Mock()
    connection.getresponse.return_value = nullcontext(response)
    factory = Mock(return_value=connection)
    resolver = Mock(return_value=[(socket.AF_INET, ("93.184.216.34", 443))])
    monkeypatch.setattr(download, "PinnedHTTPSConnection", factory)
    monkeypatch.setattr(download, "resolve_public", resolver)
    url = download.validate_url("https://example.org/audio")

    with pytest.raises(APIError) as error:
        download.download(url, tmp_path / "audio")

    assert error.value.detail["code"] == "INVALID_AUDIO_URL"
    resolver.assert_called_once()
    factory.assert_called_once()
    connection.finish.assert_called_once()


def test_detects_tempo_of_regular_clicks():
    rate = 22050
    signal = np.zeros(rate * 12, dtype=np.float32)
    click = np.hanning(128).astype(np.float32)
    for start in range(0, len(signal) - len(click), rate // 2):
        signal[start:start + len(click)] = click

    assert audio.estimate_tempo(signal) == pytest.approx(120, abs=5)


def test_combines_distant_segments_before_rejecting(monkeypatch, tmp_path):
    rate = 8000
    segment = np.sin(np.arange(30 * rate) * (440 * 2 * np.pi / rate))
    path = tmp_path / "long.wav"
    soundfile.write(path, np.concatenate((segment, -segment)), rate)

    @contextmanager
    def local_audio(url):
        yield path

    positions = []
    def process(path, position):
        positions.append(position)
        return position, 100 + 20 * position

    def classify(position):
        values = (0.7, 0.2, 0.1) if position == 0 else (0.1, 0.6, 0.3)
        return {"probabilities": [{"genre": genre, "probability": p}
                                 for genre, p in zip(("rock", "pop", "jazz"), values)]}

    monkeypatch.setattr(routes, "require_model", lambda: None)
    monkeypatch.setattr(routes, "temporary_audio", local_audio)
    monkeypatch.setattr(routes, "process_audio", process)
    monkeypatch.setattr(routes, "classify", classify)
    response = client.post("/predict", json={"url": "https://example.org/song.wav"})
    assert response.status_code == 200
    body = response.json()
    assert positions == [0, 1]
    assert body["genre"] is None
    assert body["confidence"] == pytest.approx(0.4)
    assert body["tempo_bpm"] == 110
