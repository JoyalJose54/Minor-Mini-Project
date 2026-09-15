"""
Heart Dataset Ingestion and Metadata Preparation.

Processes raw heart phonocardiogram (PCG) datasets:
1. CirCor DigiScope Phonocardiogram Dataset (PhysioNet CinC 2022) [Primary]
2. PhysioNet CinC Challenge 2016 [Secondary]

Validates audio integrity, extracts patient IDs, standardizes metadata schema,
and writes structured manifests to `data/metadata/heart/metadata.csv`.
"""

import os
import glob
import logging
import soundfile as sf
import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path="config/audio_config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def prepare_circor_heart_dataset(raw_dir="data/raw/heart", output_dir="data/metadata/heart"):
    """
    Parses CirCor DigiScope (CinC 2022) format:
    - Reads training_data.csv (Patient ID, Recording ID, Murmur, Outcome, Age, Sex, etc.)
    - Identifies individual .wav recordings for each patient
    - Validates audio readability, channels, sample rate, duration
    - Standardizes labels:
        Murmur: 'Absent' -> 'Murmur Absent' (0), 'Present' -> 'Murmur Present' (1)
    """
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(raw_dir, "training_data.csv")

    if not os.path.exists(csv_path):
        logger.warning(f"CirCor training_data.csv not found at {csv_path}. Searching for wav files directly...")
        return prepare_generic_heart_dataset(raw_dir, output_dir)

    df_raw = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df_raw)} patient rows from {csv_path}")

    records = []
    skipped_count = 0

    for _, row in df_raw.iterrows():
        patient_id = str(row["Patient ID"]).strip()
        murmur_raw = str(row.get("Murmur", "Absent")).strip()
        outcome_raw = str(row.get("Outcome", "Normal")).strip()

        # Handle Murmur labels: ignore 'Unknown' for supervised training or flag as unclassified
        if murmur_raw == "Present":
            label = "Murmur Present"
            label_idx = 1
        elif murmur_raw == "Absent":
            label = "Murmur Absent"
            label_idx = 0
        else:
            # Skip indeterminate/unknown murmur records to prevent noisy supervision
            skipped_count += 1
            continue

        # Look for recordings for this patient
        matching_wavs = []
        # Option 1: check Recording ID column
        if "Recording ID" in row and pd.notna(row["Recording ID"]):
            rec_names = [r.strip() for r in str(row["Recording ID"]).split(",")]
            for rname in rec_names:
                wpath = os.path.join(raw_dir, rname)
                if os.path.exists(wpath):
                    matching_wavs.append(wpath)

        # Option 2: glob by patient_id with zero padding or raw string
        if not matching_wavs:
            patterns = [
                os.path.join(raw_dir, f"{patient_id}*.wav"),
            ]
            if patient_id.isdigit():
                patterns.append(os.path.join(raw_dir, f"{int(patient_id):05d}*.wav"))
            for p in patterns:
                matching_wavs.extend(glob.glob(p))
            matching_wavs = list(set(matching_wavs))

        for wav_path in matching_wavs:
            basename = os.path.basename(wav_path)
            rec_id = os.path.splitext(basename)[0]

            # Determine auscultation site from filename suffix (e.g. 00001_AV -> AV)
            parts = rec_id.split("_")
            site = parts[-1] if len(parts) > 1 and parts[-1] in ["AV", "PV", "TV", "MV", "Phc"] else "General"

            # Validate audio readability
            try:
                info = sf.info(wav_path)
                duration = info.duration
                sr = info.samplerate
                channels = info.channels

                if duration < 1.0:
                    logger.warning(f"Skipping audio too short ({duration:.2f}s): {wav_path}")
                    skipped_count += 1
                    continue

                records.append({
                    "recording_id": rec_id,
                    "patient_id": patient_id,
                    "original_path": os.path.normpath(wav_path),
                    "auscultation_site": site,
                    "label": label,
                    "label_idx": label_idx,
                    "outcome": outcome_raw,
                    "duration_sec": round(duration, 3),
                    "sample_rate": sr,
                    "channels": channels
                })
            except Exception as e:
                logger.error(f"Corrupt or unreadable audio file {wav_path}: {e}")
                skipped_count += 1

    metadata_df = pd.DataFrame(records)
    out_csv = os.path.join(output_dir, "metadata.csv")
    metadata_df.to_csv(out_csv, index=False)

    logger.info("==================================================")
    logger.info(f"Heart Metadata Preparation Complete:")
    logger.info(f"Total Valid Recordings: {len(metadata_df)}")
    logger.info(f"Total Unique Patients:  {metadata_df['patient_id'].nunique()}")
    logger.info(f"Class Counts:\n{metadata_df['label'].value_counts()}")
    logger.info(f"Skipped/Corrupted:      {skipped_count}")
    logger.info(f"Manifest written to:    {out_csv}")
    logger.info("==================================================")

    return metadata_df


def prepare_generic_heart_dataset(raw_dir="data/raw/heart", output_dir="data/metadata/heart"):
    """
    Fallback parser for PhysioNet CinC 2016 or generic directory of heart wav files.
    Extracts patient ID from prefix (e.g. a0001.wav -> patient a0001).
    """
    wav_files = glob.glob(os.path.join(raw_dir, "**", "*.wav"), recursive=True)
    records = []

    # Check for PhysioNet 2016 REFERENCE.csv (-1 for normal, 1 for abnormal)
    ref_files = glob.glob(os.path.join(raw_dir, "**", "REFERENCE*.csv"), recursive=True)
    labels_dict = {}
    if ref_files:
        for rf in ref_files:
            try:
                ref_df = pd.read_csv(rf, header=None, names=["record", "label"])
                for _, r in ref_df.iterrows():
                    rec_key = str(r["record"]).strip()
                    val = int(r["label"])
                    labels_dict[rec_key] = "Murmur Present" if val == 1 else "Murmur Absent"
            except Exception as e:
                logger.warning(f"Error reading reference CSV {rf}: {e}")

    for wav_path in wav_files:
        basename = os.path.basename(wav_path)
        rec_id = os.path.splitext(basename)[0]
        # Infer patient ID: first segment before underscore or letter prefix
        patient_id = rec_id.split("_")[0]

        label = labels_dict.get(rec_id, "Murmur Absent")
        label_idx = 1 if label == "Murmur Present" else 0

        try:
            info = sf.info(wav_path)
            if info.duration < 1.0:
                continue
            records.append({
                "recording_id": rec_id,
                "patient_id": patient_id,
                "original_path": os.path.normpath(wav_path),
                "auscultation_site": "General",
                "label": label,
                "label_idx": label_idx,
                "outcome": "Abnormal" if label_idx == 1 else "Normal",
                "duration_sec": round(info.duration, 3),
                "sample_rate": info.samplerate,
                "channels": info.channels
            })
        except Exception as e:
            logger.warning(f"Could not read {wav_path}: {e}")

    metadata_df = pd.DataFrame(records)
    out_csv = os.path.join(output_dir, "metadata.csv")
    metadata_df.to_csv(out_csv, index=False)
    logger.info(f"Generic parser prepared {len(metadata_df)} records saved to {out_csv}")
    return metadata_df


if __name__ == "__main__":
    prepare_circor_heart_dataset()
