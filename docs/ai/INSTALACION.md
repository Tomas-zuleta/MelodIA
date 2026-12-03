# Instalación local en Windows

Descomprima MelodIA-Windows.zip en una carpeta nueva. Desde la raíz extraída ejecute en PowerShell con Python 3.11 de 64 bits:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-windows.lock
.\.venv\Scripts\python -m pip check
```

En la primera terminal:

```powershell
$env:MELODIA_MODEL_PATH=(Resolve-Path ai/artifacts/artist_verified_salsa/cnn.keras).Path
$env:TF_NUM_INTRAOP_THREADS='2'
$env:TF_NUM_INTEROP_THREADS='1'
$env:MELODIA_ENABLE_YOUTUBE='1'
.\.venv\Scripts\python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

YouTube utiliza ffmpeg y ffprobe disponibles en PATH. Para MP3 y WAV directos basta la instalación Python. En una segunda terminal abierta en la misma carpeta:

```powershell
.\.venv\Scripts\python -m http.server 5173 --bind 127.0.0.1 --directory frontend/dist
```

Abra http://localhost:5173. En http://localhost:8000/health se pueden verificar las clases. La interfaz compilada está incluida. Para usar el modelo de respaldo, reinicie FastAPI con `$env:MELODIA_MODEL_PATH=(Resolve-Path ai/artifacts/demo/melodia_cnn.keras).Path`.

## Reproducción del experimento en el repositorio

El paquete distribuye modelos y atribuciones para investigación académica no comercial. Las licencias por pista figuran en manifest.csv. Para repetir el entrenamiento se requieren los archivos de audio autorizados en sus rutas originales y espacio para la caché. El manifiesto de nueve clases y la semilla 42 reproducen las particiones. Desde la raíz del repositorio:

```powershell
$d='ai/artifacts/artist_verified_salsa'
$out='ai/artifacts/reproduction'
$env:TF_NUM_INTRAOP_THREADS='2'
$env:TF_NUM_INTEROP_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
.\.venv\Scripts\python -m ai.src.training.train --metadata "$d/manifest.csv" --classes "$d/classes.json" --output "$out/cnn.keras" --batch-size 4 --epochs 40
.\.venv\Scripts\python -m ai.src.training.train_random_forest --metadata "$d/manifest.csv" --classes "$d/classes.json" --model-output "$out/rf.joblib" --report-output "$out/rf.json"
.\.venv\Scripts\python -m ai.src.evaluation.evaluate_cnn --metadata "$d/manifest.csv" --model "$out/cnn.keras" --report "$out/cnn.json"
.\.venv\Scripts\python -m ai.src.evaluation.compare_models --cnn-report "$out/cnn.json" --random-forest-report "$out/rf.json" --output "$out/comparison.json"
```
