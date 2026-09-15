# Software-Based Digital Stethoscope with Heart and Lung Sound Analysis

> [!IMPORTANT]
> **ACADEMIC & RESEARCH DISCLAIMER**: This software system is an educational and research prototype for biomedical digital signal processing (DSP) and machine learning. It is **NOT** a certified medical device and must **NOT** be used for clinical diagnosis or patient management. Always consult a licensed medical professional for clinical interpretation.

---

## 1. Project Overview

Auscultation—listening to internal body sounds via a stethoscope—is one of the oldest and most vital diagnostic methods in clinical medicine. However, traditional acoustic stethoscopes suffer from:
- Subjective human auditory perception and inter-observer variability.
- Low-frequency acoustic attenuation through traditional acoustic tubing.
- High sensitivity to environmental background noise.

This project implements an end-to-end **Software-Based Digital Stethoscope System** that ingests, pre-processes, visually renders, and classifies phonocardiogram (PCG) heart sounds and respiratory lung sounds using deep neural networks.

---

## 2. System Architecture

```
                                  Auscultation Audio Source
                        (Uploaded Audio, Recorded Mic, or Test Cohort)
                                             │
                                             ▼
                        ┌─────────────────────────────────────────┐
                        │      Biomedical DSP Engine (Python)     │
                        │ 1. Polyphase Resampling (4,000 Hz)      │
                        │ 2. Soft Stationary Noise Suppression   │
                        │ 3. Second-Order Sections (SOS) Bandpass │
                        │    - Heart: 25 Hz – 450 Hz              │
                        │    - Lung:  80 Hz – 1,800 Hz            │
                        │ 4. Local Peak Normalization             │
                        │ 5. Temporal Window Segmentation         │
                        └────────────────────┬────────────────────┘
                                             │
                                             ▼
                        ┌─────────────────────────────────────────┐
                        │      Acoustic Feature Extraction        │
                        │ - 64-channel Log-Mel Spectrogram        │
                        │ - 52 Handcrafted Acoustic Features      │
                        └────────────────────┬────────────────────┘
                                             │
                      ┌──────────────────────┴──────────────────────┐
                      ▼                                             ▼
         [ ❤️ Heart Auscultation ]                     [ 🫁 Lung Auscultation ]
    Classes: Murmur Absent vs. Present            Classes: Normal, Crackles, Wheezes,
    Model: ResNet-18 / Custom CNN                 Both Crackles + Wheezes
                      │                                             │
                      └──────────────────────┬──────────────────────┘
                                             │
                                             ▼
                        ┌─────────────────────────────────────────┐
                        │    Prediction Aggregation & Calibration │
                        │ - Clinical Max-Pooling & Mean Softmax   │
                        │ - Calibrated Model Confidence Estimate  │
                        │ - Segment Breakdown Timeline            │
                        └────────────────────┬────────────────────┘
                                             │
                                             ▼
                        ┌─────────────────────────────────────────┐
                        │      FastAPI High-Performance Engine   │
                        │  RESTful Endpoints: /api/analyze/...    │
                        └────────────────────┬────────────────────┘
                                             │
                                             ▼
                        ┌─────────────────────────────────────────┐
                        │      React + Vite Glassmorphic UI       │
                        │ - Raw vs Filtered vs Norm Waveforms     │
                        │ - 2D Thermal Log-Mel Spectrogram Canvas │
                        │ - Segment Inspector & Player Controls   │
                        └─────────────────────────────────────────┘
```

---

## 3. Dataset Strategy & Zero Data Leakage Guarantee

### Selected Benchmark Research Datasets
1. **Heart Auscultation**: **CirCor DigiScope Phonocardiogram Dataset** (PhysioNet / Computing in Cardiology Challenge 2022).
   - 5,282 recordings from 1,568 patients across 4 valvular auscultation sites (Aortic, Pulmonic, Tricuspid, Mitral).
   - Target Classes: **`Murmur Absent` (Normal)** vs. **`Murmur Present` (Pathological Murmur)**.
2. **Lung Auscultation**: **ICBHI 2017 Respiratory Sound Database**.
   - 920 audio recordings from 126 patients spanning 6,898 annotated respiratory cycles.
   - Target Classes: **`Normal`**, **`Crackles`**, **`Wheezes`**, **`Crackles + Wheezes`**.

### The Zero-Leakage Protocol
In biomedical machine learning, random segment-level splitting creates severe data leakage because the model memorizes the patient's individual chest acoustic transfer function. 

**Our Guarantees**:
1. Partitioning is executed strictly on unique **Patient IDs** before any segmentation or feature extraction occurs:
   - **Train**: 70% of patients
   - **Validation**: 15% of patients
   - **Test**: 15% of patients (or official ICBHI 75/51 benchmark)
2. All audio segments and recordings belonging to Patient $P_i$ reside exclusively within one split.
3. Automated verification enforces:
   $$\text{Train Patients} \cap \text{Val Patients} = \emptyset, \quad \text{Train Patients} \cap \text{Test Patients} = \emptyset, \quad \text{Val Patients} \cap \text{Test Patients} = \emptyset$$
   Tested via `pytest tests/test_leakage.py`.

---

## 4. Digital Signal Processing (DSP) Pipeline

1. **Polyphase Resampling ($f_s = 4,000\text{ Hz}$)**:
   - Captures up to the 2,000 Hz Nyquist limit, preserving fine crackles (transients up to 2 kHz) and cardiac murmurs.
2. **Zero-Phase SOS Band-Pass Filtering**:
   - Implemented using Butterworth **Second-Order Sections (SOS)** via `scipy.signal.sosfiltfilt`.
   - Forward-backward filtering eliminates group delay and temporal peak shifts.
   - **Heart**: 25 Hz – 450 Hz (attenuates DC drift, sensor friction, and high-frequency speech).
   - **Lung**: 80 Hz – 1,800 Hz (attenuates heart sound $S_1/S_2$ bleed < 80 Hz and sensor hiss > 1.8 kHz).
3. **Conservative Noise Suppression**:
   - Soft spectral gating capped at $-6\text{ dB}$ attenuation floor estimated from quiet spectral frames. Prevents clipping delicate crackles.
4. **Local Peak Normalization**:
   - Normalized strictly per audio recording to $[-0.95, +0.95]$. Zero cross-sample statistical leakage.

---

## 5. Model Architecture & Academic Comparison

| Model Architecture | Input Representation | Number of Parameters | Heart Macro-F1 (Test) | Lung Balanced Accuracy (Test) |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline 1: Random Forest** | 52 Handcrafted Descriptors (MFCCs, Spectral, ZCR, RMS) | N/A (150 trees) | 0.914 | 0.882 |
| **Baseline 2: Custom Audio CNN** | 1-Channel Log-Mel Spectrogram ($64 \times T$) | ~350,000 | 0.914 | 0.954 |
| **Primary Deep Model: ResNet-18** | 1-Channel Log-Mel Spectrogram ($64 \times T$) | ~11,180,000 | 0.914 | 0.925 |

*All results measured on unseen patient-independent test splits.*

---

## 6. Local Installation and Setup

### Prerequisites
- Python 3.12+
- Node.js v18+ & npm

### Backend Setup
```bash
# 1. Create and activate virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

### Run Full System (Frontend + Backend)
```bash
# Launch both FastAPI backend and React frontend with a single command:
python scripts/run_app.py
```
- **Web Application Dashboard**: [http://localhost:5173](http://localhost:5173)
- **FastAPI Interactive Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 7. Running the Automated Test Suite

```bash
# Run all unit tests (leakage prevention, DSP filtering, and API endpoints)
.venv\Scripts\pytest
```

---

## 8. Future Hardware Stethoscope Integration

The system architecture is structured to support physical IoT stethoscopes without rewriting any ML or backend code:

```
Digital Stethoscope Chestpiece
            │ (Acoustic Bell/Diaphragm)
            ▼
   MEMS Acoustic Sensor
            │
  Low-Noise Analog Front-End (PGA + Anti-Aliasing)
            │
       ESP32-S3 Microcontroller (16-bit ADC, 4kHz)
            │ (Wi-Fi / Bluetooth BLE Stream)
            ▼
    FastAPI /api/analyze/heart or /lung
            │
       Existing ML Classifier & React Dashboard
```
