# Digital Stethoscope: Heart and Lung Sound Analysis

**A web app that cleans up a heart or lung recording, draws its waveform and spectrogram, and classifies the sound with a neural network.**

> **Educational research prototype.** It is not a medical device and must not be used for diagnosis.

## Features

- Upload a recording (WAV, MP3, FLAC, OGG or M4A, up to 30 MB), **record with a microphone** or choose a sample from the test set.
- **Heart sounds:** murmur absent or murmur present.
- **Lung sounds:** normal, crackles, wheezes, or crackles and wheezes.
- Raw, filtered and normalised **waveforms**, and a log-mel **spectrogram**.
- A result with confidence, plus a **prediction for each segment** of the recording.
- REST API with documentation at `/docs`.
- Three model types to compare: random forest, a small CNN and ResNet-18.
- Tests for data leakage, signal processing, models and the API.

## Results

Measured on patients the models never saw during training. The source files are in [`experiments/`](experiments/).

**Heart: murmur absent or present**

| Model | Accuracy | Balanced accuracy | Macro F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Custom CNN | 85.4% | 77.7% | 0.775 | 0.816 |
| **ResNet-18** | **85.9%** | **83.3%** | **0.800** | **0.896** |

ResNet-18 found 78.9% of the recordings with a murmur and correctly cleared 87.6% of those without.

**Lung: four classes**

| Model | Accuracy | Balanced accuracy | Macro F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Custom CNN | 42.4% | 36.4% | 0.320 | 0.654 |
| **ResNet-18** | **49.0%** | **35.9%** | **0.352** | **0.639** |

The heart model is promising. **The lung model is weak:** random guessing would give a balanced accuracy of 25%, and it misses most wheezes.

Earlier versions of this README and [`reports/project_report.md`](reports/project_report.md) listed much higher scores. The saved results don't support them; use the tables above.

## Data

| | Heart | Lung |
| :--- | :--- | :--- |
| Source | [CirCor DigiScope](https://physionet.org/content/circor-heart-sound/) (PhysioNet) | ICBHI 2017 Respiratory Sound Database |
| Patients used | 874 | 126 |
| Samples used | 3,007 recordings | 6,898 breathing cycles |
| Split by patient (train / validation / test) | 611 / 131 / 132 | 88 / 19 / 19 |

Each patient appears in only one split, so a model can't score well by recognising a person. `tests/test_leakage.py` checks this.

## How it works

```mermaid
flowchart LR
    A[Recording] --> B[Resample to 4 kHz]
    B --> C[Reduce noise and band-pass filter]
    C --> D[Normalise and cut into segments]
    D --> E[64-band log-mel spectrogram]
    E --> F[ResNet-18]
    F --> G[Combine segments] --> H[React dashboard]
```

| Step | Heart | Lung |
| :--- | :---: | :---: |
| Band-pass filter | 25 to 450 Hz | 80 to 1,800 Hz |
| Segment length | 3 s | 4 s |

**Stack:** PyTorch, scikit-learn, librosa, SciPy, FastAPI, React and Vite.

## Run it

You need Python 3.12 or newer and Node.js 18 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
npm --prefix frontend install
python scripts/run_app.py
```

- Dashboard: `http://localhost:5173`
- API documentation: `http://127.0.0.1:8000/docs`

The neural network weights and audio are too large for this repository. Download the data (about 2.4 GB) and train first:

```bash
python scripts/download_real_datasets.py
python -m ml.data.prepare_heart_dataset
python -m ml.data.prepare_lung_dataset
python -m ml.data.create_patient_splits
python -m ml.training.train_heart
python -m ml.training.train_lung
```

## API

| Method | Endpoint | Purpose |
| :---: | :--- | :--- |
| POST | `/api/analyze/heart` | Analyse a heart recording |
| POST | `/api/analyze/lung` | Analyse a lung recording |
| GET | `/api/demo-samples` | List sample recordings |
| GET | `/api/demo-audio/{domain}/{filename}` | Play a sample |

The API has no login and accepts requests from any website, so keep it on your own computer.

## Tests

```bash
pytest
```

## Project structure

```
├── backend/        # FastAPI server
├── frontend/       # React dashboard
├── ml/             # Preprocessing, features, models, training and inference
├── config/         # Audio and training settings
├── data/           # Metadata and patient splits
├── experiments/    # Saved results
├── models/         # Model details and random forests
└── tests/
```

## Next step

A hardware stethoscope: a microphone in a chest piece, read by an ESP32-S3 and sent to the same API.

## License

[MIT](LICENSE)
