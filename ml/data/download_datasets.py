"""
Download and Data Setup Utilities for Biomedical Stethoscope Datasets.

Supported Datasets:
1. Heart Sound Dataset:
   - CirCor DigiScope Phonocardiogram Dataset (PhysioNet / CinC Challenge 2022)
     URL: https://physionet.org/content/circor-heart-sound/1.0.3/
   - PhysioNet/CinC Challenge 2016 Heart Sound Database
     URL: https://physionet.org/content/challenge-2016/1.0.0/

2. Lung Sound Dataset:
   - ICBHI 2017 Respiratory Sound Database
     URL: https://bhichallenge.med.auth.gr/ / https://www.kaggle.com/datasets/vbookshelf/respiratory-sound-database

Also includes a synthetic biomedical audio generator to create realistic PCG
and lung sounds for immediate offline development, verification, and testing.
"""

import os
import sys
import argparse
import numpy as np
import soundfile as sf
import pandas as pd


def generate_synthetic_heart_sound(duration_sec=15.0, sample_rate=4000, heart_rate_bpm=72, murmur=False):
    """
    Synthesizes a physiologically plausible phonocardiogram (PCG) signal.
    Features:
    - S1 (closure of mitral & tricuspid valves): ~100-150 ms, lower frequency (30-100 Hz).
    - Systole interval.
    - S2 (closure of aortic & pulmonic valves): ~80-120 ms, slightly higher frequency (50-150 Hz).
    - Diastole interval.
    - Pathological systolic murmur: turbulent bandpassed noise (100-400 Hz) between S1 and S2.
    """
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    signal = np.zeros_like(t)

    beat_interval = 60.0 / heart_rate_bpm
    current_time = 0.2  # start with small offset

    while current_time < duration_sec - 0.5:
        # S1 timing: 0.12s duration
        s1_start = current_time
        s1_len = 0.12
        s1_samples = int(s1_len * sample_rate)
        idx_s1 = int(s1_start * sample_rate)

        if idx_s1 + s1_samples < len(signal):
            ts1 = np.linspace(0, s1_len, s1_samples, endpoint=False)
            # S1 envelope: hanning-like bell curve
            env_s1 = np.sin(np.pi * ts1 / s1_len) ** 2
            # S1 acoustic waveform: damped low-frequency sine waves (40 Hz & 70 Hz)
            s1_wave = (0.7 * np.sin(2 * np.pi * 45 * ts1) + 0.3 * np.sin(2 * np.pi * 75 * ts1)) * env_s1
            signal[idx_s1 : idx_s1 + s1_samples] += 0.8 * s1_wave

        # Systole duration: ~0.28s
        systole_len = 0.28
        systole_start = s1_start + s1_len

        # If murmur is present: turbulent acoustic noise during systole
        if murmur:
            idx_murmur = int(systole_start * sample_rate)
            murmur_samples = int(systole_len * sample_rate)
            if idx_murmur + murmur_samples < len(signal):
                tm = np.linspace(0, systole_len, murmur_samples, endpoint=False)
                # Diamond-shaped crescendo-decrescendo murmur envelope
                env_murmur = np.sin(np.pi * tm / systole_len) ** 1.5
                noise = np.random.normal(0, 1, murmur_samples)
                # Simple resonance filter for murmur noise (carrier around 180-260 Hz)
                carrier = np.sin(2 * np.pi * 220 * tm)
                murmur_wave = noise * carrier * env_murmur * 0.45
                signal[idx_murmur : idx_murmur + murmur_samples] += murmur_wave

        # S2 timing: starts after systole, ~0.10s duration
        s2_start = systole_start + systole_len
        s2_len = 0.10
        s2_samples = int(s2_len * sample_rate)
        idx_s2 = int(s2_start * sample_rate)

        if idx_s2 + s2_samples < len(signal):
            ts2 = np.linspace(0, s2_len, s2_samples, endpoint=False)
            env_s2 = np.sin(np.pi * ts2 / s2_len) ** 2
            # S2 acoustic waveform: higher frequency (85 Hz & 120 Hz)
            s2_wave = (0.6 * np.sin(2 * np.pi * 90 * ts2) + 0.4 * np.sin(2 * np.pi * 130 * ts2)) * env_s2
            signal[idx_s2 : idx_s2 + s2_samples] += 0.7 * s2_wave

        current_time += beat_interval

    # Add realistic ambient acoustic noise (low amplitude pink/white noise)
    ambient_noise = np.random.normal(0, 0.02, len(signal))
    signal += ambient_noise

    # Peak normalization to [-0.95, +0.95]
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = 0.95 * (signal / peak)

    return signal.astype(np.float32)


def generate_synthetic_lung_sound(duration_sec=20.0, sample_rate=4000, resp_rate_bpm=16,
                                  crackles=False, wheezes=False):
    """
    Synthesizes a physiologically plausible respiratory sound recording with breath cycles.
    Features:
    - Breath cycles (Inspiration: higher pitch, louder; Expiration: softer, lower pitch).
    - Crackles: brief, explosive, discontinuous acoustic transients (5-15 ms).
    - Wheezes: musical continuous tones (200-600 Hz).
    Returns:
        signal (np.ndarray), cycle_annotations (list of [start, end, crackles_flag, wheezes_flag])
    """
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    signal = np.zeros_like(t)

    cycle_duration = 60.0 / resp_rate_bpm  # ~3.75s per breath cycle
    current_time = 0.2
    annotations = []

    while current_time < duration_sec - 0.5:
        c_start = current_time
        c_end = min(current_time + cycle_duration, duration_sec - 0.1)
        c_len = c_end - c_start
        if c_len < 1.0:
            break

        c_samples = int(c_len * sample_rate)
        idx_start = int(c_start * sample_rate)

        # Inspiration (first 55% of cycle) and Expiration (remaining 45%)
        insp_len = 0.55 * c_len
        insp_samples = int(insp_len * sample_rate)
        exp_len = c_len - insp_len
        exp_samples = c_samples - insp_samples

        tc = np.linspace(0, c_len, c_samples, endpoint=False)
        # Vesicular breath sound: shaped turbulent airflow noise (100 - 600 Hz)
        airflow_noise = np.random.normal(0, 1, c_samples)
        # Lowpass filter effect via moving average
        kernel_size = int(sample_rate / 800)  # rough ~800 Hz cutoff
        airflow_filtered = np.convolve(airflow_noise, np.ones(kernel_size) / kernel_size, mode='same')

        # Flow envelope: louder on inspiration, quieter on expiration
        env = np.zeros(c_samples)
        t_insp = np.linspace(0, 1, insp_samples)
        env[:insp_samples] = 0.6 * np.sin(np.pi * t_insp) ** 1.5
        t_exp = np.linspace(0, 1, exp_samples)
        env[insp_samples:] = 0.3 * np.sin(np.pi * t_exp) ** 2

        cycle_wave = airflow_filtered * env

        # Pathological Wheezes: continuous sinusoidal musical components (250-450 Hz)
        has_w = 1 if wheezes else 0
        if wheezes:
            # Polyphonic or monophonic wheeze in expiration / late inspiration
            wheeze_tone = 0.35 * np.sin(2 * np.pi * 320 * tc) + 0.2 * np.sin(2 * np.pi * 480 * tc)
            wheeze_env = np.zeros(c_samples)
            wheeze_env[int(insp_samples * 0.5) :] = 1.0  # present during late insp and exp
            cycle_wave += wheeze_tone * wheeze_env * env * 1.5

        # Pathological Crackles: short explosive spikes (5-15 ms) during inspiration
        has_c = 1 if crackles else 0
        if crackles:
            # Generate 4-8 discrete crackles in mid-to-late inspiration
            num_crackles = np.random.randint(4, 9)
            for _ in range(num_crackles):
                crk_time = np.random.uniform(0.3 * insp_len, 0.95 * insp_len)
                crk_idx = int(crk_time * sample_rate)
                crk_dur = 0.010  # 10 ms
                crk_n = int(crk_dur * sample_rate)
                if crk_idx + crk_n < c_samples:
                    t_crk = np.linspace(0, crk_dur, crk_n)
                    # Damped oscillation around 800 Hz
                    crk_wave = np.sin(2 * np.pi * 750 * t_crk) * np.exp(-t_crk / 0.003)
                    cycle_wave[crk_idx : crk_idx + crk_n] += 0.8 * crk_wave

        if idx_start + c_samples <= len(signal):
            signal[idx_start : idx_start + c_samples] += cycle_wave

        annotations.append([round(c_start, 3), round(c_end, 3), has_c, has_w])
        current_time = c_end

    # Add light ambient background noise
    signal += np.random.normal(0, 0.015, len(signal))

    # Peak normalization
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = 0.95 * (signal / peak)

    return signal.astype(np.float32), annotations


def create_demo_dataset(target_dir="data"):
    """
    Generates a structured, multi-patient demo dataset conforming strictly to:
    - CirCor DigiScope 2022 format (Heart)
    - ICBHI 2017 format (Lung)
    This allows immediate testing of ingestion, splitting, DSP, training, and API.
    """
    np.random.seed(42)
    print("Creating structured demo datasets for offline development & verification...")

    # 1. HEART: 30 Patients, 2-4 auscultation sites per patient (AV, PV, TV, MV)
    heart_raw_dir = os.path.join(target_dir, "raw", "heart")
    os.makedirs(heart_raw_dir, exist_ok=True)
    heart_records = []

    print("Synthesizing CirCor DigiScope-format Heart recordings...")
    sites = ["AV", "PV", "TV", "MV"]
    for patient_num in range(1, 31):
        patient_id = f"{patient_num:05d}"
        # 25% murmur positive patients, 75% murmur absent
        is_murmur = (patient_num % 4 == 0)
        murmur_label = "Present" if is_murmur else "Absent"
        outcome_label = "Abnormal" if is_murmur or (patient_num % 5 == 0) else "Normal"
        age_group = np.random.choice(["Child", "Adolescent", "Young Adult", "Infant"])
        sex = np.random.choice(["Female", "Male"])

        # Create recordings for 3-4 sites for this patient
        num_sites = np.random.choice([2, 3, 4])
        chosen_sites = np.random.choice(sites, size=num_sites, replace=False)
        site_recordings = []

        for site in chosen_sites:
            rec_id = f"{patient_id}_{site}"
            wav_path = os.path.join(heart_raw_dir, f"{rec_id}.wav")
            hr = np.random.randint(62, 95)
            dur = np.random.uniform(12.0, 22.0)
            # If murmur is present, primary murmur loudest at AV or MV
            site_has_murmur = is_murmur and (site in ["AV", "MV"] or np.random.rand() > 0.3)
            audio = generate_synthetic_heart_sound(
                duration_sec=dur, sample_rate=4000, heart_rate_bpm=hr, murmur=site_has_murmur
            )
            sf.write(wav_path, audio, 4000)
            site_recordings.append(f"{rec_id}.wav")

        heart_records.append({
            "Patient ID": patient_id,
            "Recording ID": ",".join(site_recordings),
            "Murmur": murmur_label,
            "Outcome": outcome_label,
            "Age": age_group,
            "Sex": sex,
        })

    heart_df = pd.DataFrame(heart_records)
    heart_csv_path = os.path.join(heart_raw_dir, "training_data.csv")
    heart_df.to_csv(heart_csv_path, index=False)
    print(f"Generated {len(heart_df)} heart patients with audio in {heart_raw_dir}")

    # 2. LUNG: 24 Patients, 2-3 recordings per patient (different chest locations)
    lung_raw_dir = os.path.join(target_dir, "raw", "lung")
    os.makedirs(lung_raw_dir, exist_ok=True)
    print("Synthesizing ICBHI 2017-format Respiratory recordings...")

    chest_locs = ["Tc", "Al", "Ar", "Pl", "Pr"]
    devices = ["LittC2SE", "Meditron", "AKGC417L"]

    lung_file_count = 0
    total_cycles = 0

    for patient_num in range(101, 125):
        patient_id = str(patient_num)
        # Assign patient pathology class:
        # 101-112: Normal breath sounds
        # 113-116: Crackles predominant
        # 117-120: Wheezes predominant
        # 121-124: Crackles + Wheezes co-occurring
        if patient_num <= 112:
            p_crackles, p_wheezes = False, False
        elif patient_num <= 116:
            p_crackles, p_wheezes = True, False
        elif patient_num <= 120:
            p_crackles, p_wheezes = False, True
        else:
            p_crackles, p_wheezes = True, True

        num_recs = np.random.choice([1, 2])
        for rec_idx in range(1, num_recs + 1):
            loc = np.random.choice(chest_locs)
            dev = np.random.choice(devices)
            base_name = f"{patient_id}_{rec_idx}b1_{loc}_sc_{dev}"

            dur = np.random.uniform(15.0, 22.0)
            rr = np.random.randint(14, 20)
            audio, cycles = generate_synthetic_lung_sound(
                duration_sec=dur, sample_rate=4000, resp_rate_bpm=rr,
                crackles=p_crackles, wheezes=p_wheezes
            )

            wav_path = os.path.join(lung_raw_dir, f"{base_name}.wav")
            txt_path = os.path.join(lung_raw_dir, f"{base_name}.txt")

            sf.write(wav_path, audio, 4000)

            # Write ICBHI annotation txt: [start, end, crackles, wheezes] tab-delimited
            with open(txt_path, "w") as f:
                for c in cycles:
                    f.write(f"{c[0]}\t{c[1]}\t{c[2]}\t{c[3]}\n")

            lung_file_count += 1
            total_cycles += len(cycles)

    print(f"Generated {lung_file_count} ICBHI-format recordings ({total_cycles} breath cycles) in {lung_raw_dir}")
    print("Demo dataset creation complete.\n")


def print_download_instructions():
    """Prints clear instructions and URLs for downloading original research datasets."""
    instructions = """
================================================================================
PUBLIC BIOMEDICAL DATASET DOWNLOAD & SETUP INSTRUCTIONS
================================================================================

1. HEART SOUND DATASET (CirCor DigiScope 2022 - PhysioNet Challenge):
   - Webpage: https://physionet.org/content/circor-heart-sound/1.0.3/
   - Description: 5,282 heart sound recordings from 1,568 patients with explicit
     Patient IDs, auscultation locations (AV, PV, TV, MV), and clinical labels.
   - Download via CLI:
       wget -r -N -c -np https://physionet.org/files/circor-heart-sound/1.0.3/
     Or using the PhysioNet client:
       pip install physionet-cli
       physionet download circor-heart-sound 1.0.3
   - Place extracted .wav files and `training_data.csv` into:
       data/raw/heart/

2. ALTERNATIVE HEART DATASET (PhysioNet CinC Challenge 2016):
   - Webpage: https://physionet.org/content/challenge-2016/1.0.0/
   - Download:
       wget -r -N -c -np https://physionet.org/files/challenge-2016/1.0.0/
   - Place `training-a` through `training-f` into:
       data/raw/heart/

3. LUNG SOUND DATASET (ICBHI 2017 Respiratory Sound Database):
   - Webpage: https://bhichallenge.med.auth.gr/
   - Kaggle Mirror: https://www.kaggle.com/datasets/vbookshelf/respiratory-sound-database
   - Description: 920 .wav files and 920 paired .txt annotation files covering
     6,898 breath cycles from 126 patients with crackle/wheeze annotations.
   - Download via Kaggle CLI:
       kaggle datasets download -d vbookshelf/respiratory-sound-database
       unzip respiratory-sound-database.zip
   - Place all paired .wav and .txt files directly into:
       data/raw/lung/

4. SYNTHETIC VERIFICATION DATASET (Instant Offline Prototyping):
   - Run this script with `--generate-demo-data` to instantly synthesize
     physiologically accurate PCG and ICBHI-format lung sounds for pipeline
     testing without waiting for external downloads:
       python ml/data/download_datasets.py --generate-demo-data
================================================================================
"""
    print(instructions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and setup digital stethoscope datasets.")
    parser.add_argument("--generate-demo-data", action="store_true",
                        help="Generate synthetic benchmark datasets for offline development & verification.")
    parser.add_argument("--instructions", action="store_true",
                        help="Display official dataset download links and instructions.")
    args = parser.parse_args()

    if args.generate_demo_data:
        create_demo_dataset()
    else:
        print_download_instructions()
