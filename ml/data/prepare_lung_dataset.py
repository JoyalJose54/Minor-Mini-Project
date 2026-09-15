"""
Lung Dataset Ingestion and Metadata Preparation.

Processes raw respiratory sound datasets conforming to the ICBHI 2017 Challenge:
- Parses filename metadata: {Patient_ID}_{Index}_{Chest_Location}_{Mode}_{Equipment}.wav
- Parses paired .txt files containing cycle annotations: [start_sec, end_sec, crackles, wheezes]
- Extracts patient IDs, validates audio files, and standardizes cycle-level & recording-level metadata.
"""

import os
import glob
import logging
import soundfile as sf
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def map_respiratory_label(has_crackles: int, has_wheezes: int):
    """
    Standard ICBHI 4-class mapping:
    0: Normal
    1: Crackles
    2: Wheezes
    3: Crackles + Wheezes
    """
    if has_crackles == 1 and has_wheezes == 1:
        return "Crackles + Wheezes", 3
    elif has_crackles == 1 and has_wheezes == 0:
        return "Crackles", 1
    elif has_crackles == 0 and has_wheezes == 1:
        return "Wheezes", 2
    else:
        return "Normal", 0


def prepare_icbhi_lung_dataset(raw_dir="data/raw/lung", output_dir="data/metadata/lung"):
    """
    Scans raw_dir for ICBHI 2017 audio files and paired annotation txt files.
    Writes:
      - cycles_metadata.csv (per-respiratory cycle annotations)
      - recordings_metadata.csv (per-audio file metadata)
    """
    os.makedirs(output_dir, exist_ok=True)
    wav_files = glob.glob(os.path.join(raw_dir, "*.wav"))
    logger.info(f"Found {len(wav_files)} .wav files in {raw_dir}")

    cycle_records = []
    recording_records = []
    corrupted_count = 0

    for wav_path in wav_files:
        basename = os.path.basename(wav_path)
        rec_id = os.path.splitext(basename)[0]

        # ICBHI filename structure:
        # {Patient_ID}_{Recording_Index}_{Chest_Location}_{Acquisition_Mode}_{Equipment}.wav
        # Example: 101_1b1_Al_sc_Meditron.wav
        parts = rec_id.split("_")
        if len(parts) >= 5:
            patient_id = parts[0]
            rec_idx = parts[1]
            chest_loc = parts[2]
            acq_mode = parts[3]
            equipment = parts[4]
        else:
            patient_id = parts[0]
            rec_idx = "1"
            chest_loc = "General"
            acq_mode = "sc"
            equipment = "Standard"

        # Check audio validity
        try:
            info = sf.info(wav_path)
            duration = info.duration
            sr = info.samplerate
            channels = info.channels
            if duration < 1.0:
                logger.warning(f"Audio too short ({duration:.2f}s), skipping: {wav_path}")
                corrupted_count += 1
                continue
        except Exception as e:
            logger.error(f"Unreadable audio file {wav_path}: {e}")
            corrupted_count += 1
            continue

        # Look for paired .txt annotation file
        txt_path = os.path.join(raw_dir, f"{rec_id}.txt")
        file_cycles = []

        if os.path.exists(txt_path):
            try:
                # ICBHI format: [start_sec, end_sec, crackles_flag, wheezes_flag]
                # Can be tab or space separated
                with open(txt_path, "r") as f:
                    for line_idx, line in enumerate(f):
                        line = line.strip()
                        if not line:
                            continue
                        tokens = line.replace(",", " ").replace("\t", " ").split()
                        if len(tokens) >= 4:
                            c_start = float(tokens[0])
                            c_end = float(tokens[1])
                            c_crackles = int(round(float(tokens[2])))
                            c_wheezes = int(round(float(tokens[3])))

                            c_label, c_label_idx = map_respiratory_label(c_crackles, c_wheezes)
                            c_dur = round(c_end - c_start, 3)

                            cycle_id = f"{rec_id}_c{line_idx:03d}"
                            file_cycles.append({
                                "cycle_id": cycle_id,
                                "recording_id": rec_id,
                                "patient_id": patient_id,
                                "chest_location": chest_loc,
                                "acquisition_mode": acq_mode,
                                "equipment": equipment,
                                "cycle_index": line_idx,
                                "start_sec": c_start,
                                "end_sec": c_end,
                                "duration_sec": c_dur,
                                "crackles": c_crackles,
                                "wheezes": c_wheezes,
                                "label": c_label,
                                "label_idx": c_label_idx,
                                "audio_path": os.path.normpath(wav_path)
                            })
            except Exception as e:
                logger.warning(f"Error parsing annotation file {txt_path}: {e}")

        # If no cycles were found or no txt file existed, create full-recording record
        if not file_cycles:
            # Default to unannotated cycle spanning full audio
            cycle_records.append({
                "cycle_id": f"{rec_id}_c000",
                "recording_id": rec_id,
                "patient_id": patient_id,
                "chest_location": chest_loc,
                "acquisition_mode": acq_mode,
                "equipment": equipment,
                "cycle_index": 0,
                "start_sec": 0.0,
                "end_sec": round(duration, 3),
                "duration_sec": round(duration, 3),
                "crackles": 0,
                "wheezes": 0,
                "label": "Normal",
                "label_idx": 0,
                "audio_path": os.path.normpath(wav_path)
            })
            n_crackles = 0
            n_wheezes = 0
            dominant_label = "Normal"
        else:
            cycle_records.extend(file_cycles)
            n_crackles = sum(c["crackles"] for c in file_cycles)
            n_wheezes = sum(c["wheezes"] for c in file_cycles)
            if n_crackles > 0 and n_wheezes > 0:
                dominant_label = "Crackles + Wheezes"
            elif n_crackles > 0:
                dominant_label = "Crackles"
            elif n_wheezes > 0:
                dominant_label = "Wheezes"
            else:
                dominant_label = "Normal"

        recording_records.append({
            "recording_id": rec_id,
            "patient_id": patient_id,
            "chest_location": chest_loc,
            "acquisition_mode": acq_mode,
            "equipment": equipment,
            "duration_sec": round(duration, 3),
            "sample_rate": sr,
            "channels": channels,
            "num_cycles": len(file_cycles),
            "num_crackles": n_crackles,
            "num_wheezes": n_wheezes,
            "dominant_label": dominant_label,
            "audio_path": os.path.normpath(wav_path)
        })

    cycles_df = pd.DataFrame(cycle_records)
    recs_df = pd.DataFrame(recording_records)

    cycles_csv = os.path.join(output_dir, "cycles_metadata.csv")
    recs_csv = os.path.join(output_dir, "recordings_metadata.csv")

    cycles_df.to_csv(cycles_csv, index=False)
    recs_df.to_csv(recs_csv, index=False)

    logger.info("==================================================")
    logger.info(f"Lung Metadata Preparation Complete:")
    logger.info(f"Total Audio Files:        {len(recs_df)}")
    logger.info(f"Total Unique Patients:   {recs_df['patient_id'].nunique()}")
    logger.info(f"Total Annotated Cycles:  {len(cycles_df)}")
    logger.info(f"Cycle Class Counts:\n{cycles_df['label'].value_counts()}")
    logger.info(f"Recordings Class Counts:\n{recs_df['dominant_label'].value_counts()}")
    logger.info(f"Corrupted/Skipped:       {corrupted_count}")
    logger.info(f"Cycles CSV written to:   {cycles_csv}")
    logger.info(f"Recs CSV written to:     {recs_csv}")
    logger.info("==================================================")

    return cycles_df, recs_df


if __name__ == "__main__":
    prepare_icbhi_lung_dataset()
