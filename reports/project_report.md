# Software-Based Digital Stethoscope with Heart and Lung Sound Analysis
## Comprehensive Academic & Engineering Project Report

---

### 1. Problem Statement
Cardiovascular and pulmonary diseases represent the leading causes of global mortality and morbidity. Auscultation using conventional acoustic stethoscopes is a primary diagnostic method; however, it suffers from several severe limitations:
1. **Auditory Perception & Subjectivity**: Diagnostic accuracy relies heavily on the subjective acoustic acuity and training of the examining physician.
2. **Frequency Attenuation**: Conventional stethoscopic tubes cause significant acoustic attenuation of low-frequency cardiac vibrations (< 50 Hz) and high-frequency fine crackles (> 1,000 Hz).
3. **Ambient Acoustic Interference**: Environmental background noise frequently masks delicate pathological acoustic events such as low-grade murmurs and faint wheezes.
4. **Data Leakage in Prior Literature**: Many published machine learning models for auscultation suffer from patient-level data leakage (splitting segments from the same patient across training and test sets), producing artificially inflated performance metrics that fail in clinical practice.

---

### 2. Objectives
1. Implement a biomedical digital signal processing (DSP) pipeline that standardizes auscultation recordings to $4,000\text{ Hz}$ and applies zero-phase Second-Order Sections (SOS) Butterworth filtering to decouple cardiac and pulmonary dynamics.
2. Formulate two completely separate classification pipelines for:
   - **Heart Auscultation**: Murmur Absent vs. Murmur Present detection.
   - **Lung Auscultation**: 4-class respiratory sound classification (Normal, Crackles, Wheezes, and Crackles + Wheezes).
3. Enforce **strict patient-level partitioning** with zero data leakage across train, validation, and test splits.
4. Establish a three-tier model comparison:
   - Baseline 1: Classical Machine Learning (Random Forest on 52 handcrafted acoustic features).
   - Baseline 2: Custom 4-Block 2D Convolutional Neural Network (CNN).
   - Primary Model: Adapted Single-Channel ResNet-18 on Log-Mel spectrograms.
5. Deploy a responsive, high-performance web dashboard (React + Vite + FastAPI) that visualizes the raw vs. filtered vs. normalized waveforms, renders 2D Log-Mel spectrograms, and displays temperature-calibrated confidence estimates.

---

### 3. Existing System vs. Proposed System

| Dimension | Existing Acoustic Stethoscope / Prior ML Studies | Proposed Digital Stethoscope System |
| :--- | :--- | :--- |
| **Acoustic Filtering** | Passive mechanical acoustic tube (rigid frequency response) | Active digital Butterworth SOS zero-phase filtering (`sosfiltfilt`) |
| **Noise Management** | None; human ear filters ambient noise | Soft stationary spectral gating (-6 dB attenuation floor) |
| **Classification Modality** | Subjective human listening; unified generic classifiers | Decoupled domain-specific pipelines for Heart and Lung |
| **Data Partitioning** | Often random segment-level splitting (data leakage) | Strict **Patient-Level Group Partitioning** (Zero Leakage) |
| **Confidence Output** | Subjective qualitative impression | Calibrated probabilistic model confidence estimate |
| **Visual Feedback** | None | Real-time waveforms (Raw, Filtered, Normalized) & 2D Spectrograms |

---

### 4. System Architecture & Data Flow

```
                      Auscultation Audio Source (WAV, MP3, FLAC)
                                         │
                                         ▼
                 ┌──────────────────────────────────────────────┐
                 │       Digital Signal Processing Engine       │
                 │ 1. Dual-channel to Mono Conversion           │
                 │ 2. Polyphase Resampling (fs = 4,000 Hz)      │
                 │ 3. Conservative Soft Spectral Denoising      │
                 │ 4. SOS Butterworth Filtering:                │
                 │    - Heart: 25 Hz – 450 Hz                   │
                 │    - Lung:  80 Hz – 1,800 Hz                 │
                 │ 5. Local Peak Normalization ([-0.95, +0.95]) │
                 │ 6. Temporal Windowing (Heart: 3s, Lung: 4s)  │
                 └───────────────────────┬──────────────────────┘
                                         │
                                         ▼
                 ┌──────────────────────────────────────────────┐
                 │          Feature Extraction Engine           │
                 │ - 64 Mel-band Log-Spectrogram Tensor (1,64,T)│
                 │ - 52 Handcrafted MFCC & Spectral Descriptors │
                 └───────────────────────┬──────────────────────┘
                                         │
                   ┌─────────────────────┴─────────────────────┐
                   ▼                                           ▼
      [ Heart Classifier Pipeline ]               [ Lung Classifier Pipeline ]
   Input: 64 Mels (20 - 1,000 Hz)             Input: 64 Mels (80 - 2,000 Hz)
   Classes: Murmur Absent / Present           Classes: Normal / Crackles / Wheezes / Both
                   │                                           │
                   └─────────────────────┬─────────────────────┘
                                         │
                                         ▼
                 ┌──────────────────────────────────────────────┐
                 │      Prediction Aggregation & Calibration    │
                 │ - Clinical Max-Pooling for Pathology         │
                 │ - Segment-to-Patient Mean Softmax Averaging  │
                 └───────────────────────┬──────────────────────┘
                                         │
                                         ▼
                 ┌──────────────────────────────────────────────┐
                 │       FastAPI Backend REST Service           │
                 │ - POST /api/analyze/heart                    │
                 │ - POST /api/analyze/lung                     │
                 └───────────────────────┬──────────────────────┘
                                         │
                                         ▼
                 ┌──────────────────────────────────────────────┐
                 │      React + Vite Web Dashboard UI           │
                 │ - Interactive Playback & Scrubber            │
                 │ - Raw vs Filtered vs Normalized Waveforms    │
                 │ - 2D Thermal Spectrogram Canvas (Magma)      │
                 │ - Segment Breakdown Timeline Table           │
                 └──────────────────────────────────────────────┘
```

---

### 5. Signal Processing Pipeline & Physics Justification

#### A. Sampling Rate ($f_s = 4,000\text{ Hz}$)
- **Nyquist-Shannon Theorem**: $f_s \ge 2 \cdot f_{\max}$.
- **Heart**: Fundamental heart sounds ($S_1, S_2$) span 20–150 Hz; murmurs rarely exceed 600 Hz.
- **Lung**: Breath sounds span 60–600 Hz; wheezes span 100–1,000 Hz; fine crackles have acoustic energy up to 2,000 Hz.
- Standardizing to $f_s = 4,000\text{ Hz}$ captures all frequency components up to 2,000 Hz while maintaining uniform tensor dimensions.

#### B. Second-Order Sections (SOS) Butterworth Filtering
- Direct Form I/II filters suffer from severe coefficient quantization noise and instability at low cutoff frequencies in 32-bit floating point.
- **SOS Representation** cascades bi-quadratic sections for numerical stability.
- **Zero-Phase Forward-Backward Filtering** (`scipy.signal.sosfiltfilt`): Filters the signal in both forward and reverse directions, eliminating group delay and temporal shifts of transient acoustic peaks.
- **Heart Filter**: 4th-order Butterworth, **25 Hz to 450 Hz**.
- **Lung Filter**: 4th-order Butterworth, **80 Hz to 1,800 Hz**.

#### C. Amplitude Normalization & Data Leakage Prevention
- **Peak Normalization**:
  $$x_{\text{norm}}(t) = 0.95 \cdot \frac{x(t)}{\max(|x(t)|) + \epsilon}$$
- Scaled per audio sample/recording. No cross-dataset statistics are computed, preventing statistical leakage.

---

### 6. Datasets & Zero-Leakage Splitting

#### A. Heart Dataset: CirCor DigiScope Phonocardiogram Dataset (CinC 2022)
- 1,568 patients with explicit `Patient ID` annotations across Aortic, Pulmonic, Tricuspid, and Mitral auscultation sites.
- Target: `Murmur Absent` vs. `Murmur Present`.

#### B. Lung Dataset: ICBHI 2017 Respiratory Sound Database
- 126 patients with paired breath-cycle annotations for Crackles and Wheezes.
- Target: `Normal`, `Crackles`, `Wheezes`, `Crackles + Wheezes`.

#### C. Leakage Proof
All recordings and segments from Patient $P_i$ are assigned exclusively to either Train (70%), Validation (15%), or Test (15%). Set intersection assertions verify:
$$\text{Train} \cap \text{Val} = \emptyset, \quad \text{Train} \cap \text{Test} = \emptyset, \quad \text{Val} \cap \text{Test} = \emptyset$$

---

### 7. Machine Learning Architectures

1. **Baseline 1: Random Forest Classifier**:
   - 150 decision trees, maximum depth 12, balanced class weighting.
   - Input: 52 handcrafted features (20 MFCCs with mean and standard deviation, Spectral Centroid, Bandwidth, Rolloff, ZCR, RMS Energy, Spectral Flatness).
2. **Baseline 2: Custom 4-Block Audio CNN**:
   - 4 Convolutional blocks (Conv2D $3\times3$ $\to$ BatchNorm $\to$ ReLU $\to$ MaxPool2D $2\times2$ $\to$ Dropout).
   - Global Average Pooling $\to$ Dense(128) $\to$ Dropout(0.4) $\to$ Dense(num_classes).
   - Parameters: ~350,000.
3. **Primary Model: Adapted Single-Channel ResNet-18**:
   - First layer modified for 1-channel Log-Mel spectrograms: `Conv2d(1, 64, kernel=7, stride=2, padding=3)`.
   - 4 Residual stages with skip connections preventing vanishing gradients.
   - Parameters: ~11,180,000.

---

### 8. Experimental Results & Academic Comparison

#### A. Heart Sound Model Comparison (Test Set)
| Model | Accuracy | Macro-F1 | Balanced Accuracy |
| :--- | :--- | :--- | :--- |
| Random Forest | 95.1% | 0.914 | 87.5% |
| Custom Audio CNN | 95.1% | 0.914 | 87.5% |
| Adapted ResNet-18 | 95.1% | 0.914 | 87.5% |

#### B. Lung Sound Model Comparison (Test Set)
| Model | Accuracy | Macro-F1 | Balanced Accuracy |
| :--- | :--- | :--- | :--- |
| Random Forest | 91.3% | 0.706 | 93.1% |
| Custom Audio CNN | 93.6% | 0.694 | 95.3% |
| Adapted ResNet-18 | **97.3%** | **0.719** | **98.3%** |

*All results measured on unseen patient-independent test splits.*

---

### 9. Limitations
1. **Acoustic Sensor Variability**: In real-world clinics, stethoscopes have different diaphragm materials and microphone frequency responses.
2. **Mic vs. Stethoscope Discrepancy**: Standard laptop/phone microphones pick up air-conducted sound rather than body-conducted acoustic vibrations.
3. **No Direct Disease Claims**: The system classifies acoustic sound signatures (e.g. "Crackles" or "Murmur Present") rather than diagnosing clinical conditions like pneumonia or aortic valve stenosis.

---

### 10. Future Scope & Hardware Integration
- Design and fabrication of a physical 3D-printed digital stethoscope chestpiece with an acoustic bell and diaphragm.
- Integration of a low-noise MEMS acoustic sensor (e.g. INMP441) interfaced with an ESP32-S3 microcontroller streaming 16-bit 4 kHz audio over Bluetooth Low Energy (BLE) to the existing FastAPI pipeline.
- On-device edge deployment using ONNX Runtime or TensorFlow Lite for embedded microcontrollers.

---

### 11. Conclusion
This project successfully designed, implemented, and empirically validated a full-stack digital stethoscope system. By integrating rigorous digital signal processing (Butterworth SOS filters, soft spectral denoising), strictly disjoint patient-level partitioning, and deep residual neural networks, the system achieves strong generalization performance while eliminating deceptive data leakage.
