"""
Organizes test dataset audio files into dedicated 'test' directories with clean,
intuitive category subfolders for demonstrations and viva presentations.

Categories:
Heart:
- data/raw/heart/test/Murmur_Absent/ (Normal heart sounds)
- data/raw/heart/test/Murmur_Present/ (Pathological murmurs)

Lung:
- data/raw/lung/test/Normal/ (Clear vesicular breath sounds)
- data/raw/lung/test/Crackles/ (Discontinuous explosive transients)
- data/raw/lung/test/Wheezes/ (Continuous musical pitch tones)
- data/raw/lung/test/Crackles_Plus_Wheezes/ (Co-occurring adventitious sounds)

Updates data/splits/heart/test.csv and data/splits/lung/test.csv paths accordingly.
"""

import os
import shutil
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def organize_heart_test():
    heart_test_csv = os.path.join(BASE_DIR, "data", "splits", "heart", "test.csv")
    if not os.path.exists(heart_test_csv):
        print("Heart test.csv not found.")
        return

    df = pd.read_csv(heart_test_csv)
    raw_heart_dir = os.path.join(BASE_DIR, "data", "raw", "heart")
    test_base_dir = os.path.join(raw_heart_dir, "test")

    dest_dirs = {
        "Murmur Absent": os.path.join(test_base_dir, "Murmur_Absent"),
        "Murmur Present": os.path.join(test_base_dir, "Murmur_Present"),
    }

    for d in dest_dirs.values():
        os.makedirs(d, exist_ok=True)

    updated_paths = []
    moved_count = 0

    for idx, row in df.iterrows():
        orig_path = row["original_path"]
        label = row["label"]
        dest_dir = dest_dirs.get(label, os.path.join(test_base_dir, "Other"))
        os.makedirs(dest_dir, exist_ok=True)

        filename = os.path.basename(orig_path)
        base_name, _ = os.path.splitext(filename)
        dest_file_path = os.path.join(dest_dir, filename)

        # Check if already moved or needs moving
        current_loc = os.path.join(BASE_DIR, orig_path) if not os.path.isabs(orig_path) else orig_path
        if not os.path.exists(current_loc):
            # Check in raw_heart_dir
            candidate = os.path.join(raw_heart_dir, filename)
            if os.path.exists(candidate):
                current_loc = candidate

        if os.path.exists(current_loc) and current_loc != dest_file_path:
            shutil.move(current_loc, dest_file_path)
            moved_count += 1

            # Also move auxiliary files (.hea, .tsv)
            for ext in [".hea", ".tsv"]:
                aux = os.path.join(os.path.dirname(current_loc), f"{base_name}{ext}")
                if os.path.exists(aux):
                    shutil.move(aux, os.path.join(dest_dir, f"{base_name}{ext}"))

        # Relpath relative to BASE_DIR
        rel_dest = os.path.relpath(dest_file_path, BASE_DIR)
        updated_paths.append(rel_dest)

    df["original_path"] = updated_paths
    df.to_csv(heart_test_csv, index=False)
    print(f"[Heart] Moved {moved_count} test files into {test_base_dir} and updated test.csv.")


def organize_lung_test():
    lung_test_csv = os.path.join(BASE_DIR, "data", "splits", "lung", "test.csv")
    if not os.path.exists(lung_test_csv):
        print("Lung test.csv not found.")
        return

    df = pd.read_csv(lung_test_csv)
    raw_lung_dir = os.path.join(BASE_DIR, "data", "raw", "lung")
    test_base_dir = os.path.join(raw_lung_dir, "test")

    # Map each recording_id to a category
    rec_categories = {}
    for rec_id, grp in df.groupby("recording_id"):
        has_c = (grp["crackles"].sum() > 0)
        has_w = (grp["wheezes"].sum() > 0)
        if has_c and has_w:
            cat = "Crackles_Plus_Wheezes"
        elif has_w:
            cat = "Wheezes"
        elif has_c:
            cat = "Crackles"
        else:
            cat = "Normal"
        rec_categories[rec_id] = cat

    for cat in ["Normal", "Crackles", "Wheezes", "Crackles_Plus_Wheezes"]:
        os.makedirs(os.path.join(test_base_dir, cat), exist_ok=True)

    updated_paths = []
    moved_count = 0
    already_moved = set()

    for idx, row in df.iterrows():
        orig_path = row["audio_path"]
        rec_id = row["recording_id"]
        cat = rec_categories.get(rec_id, "Normal")
        dest_dir = os.path.join(test_base_dir, cat)

        filename = os.path.basename(orig_path)
        base_name, _ = os.path.splitext(filename)
        dest_file_path = os.path.join(dest_dir, filename)

        if filename not in already_moved:
            current_loc = os.path.join(BASE_DIR, orig_path) if not os.path.isabs(orig_path) else orig_path
            if not os.path.exists(current_loc):
                candidate = os.path.join(raw_lung_dir, filename)
                if os.path.exists(candidate):
                    current_loc = candidate

            if os.path.exists(current_loc) and current_loc != dest_file_path:
                shutil.move(current_loc, dest_file_path)
                moved_count += 1

                # Move associated annotation txt
                aux = os.path.join(os.path.dirname(current_loc), f"{base_name}.txt")
                if os.path.exists(aux):
                    shutil.move(aux, os.path.join(dest_dir, f"{base_name}.txt"))

            already_moved.add(filename)

        rel_dest = os.path.relpath(dest_file_path, BASE_DIR)
        updated_paths.append(rel_dest)

    df["audio_path"] = updated_paths
    df.to_csv(lung_test_csv, index=False)
    print(f"[Lung] Moved {moved_count} test files into {test_base_dir} and updated test.csv.")


def create_demo_cheatsheets():
    heart_guide = os.path.join(BASE_DIR, "data", "raw", "heart", "test", "GUIDE_DEMO_CHEATSHEET.txt")
    with open(heart_guide, "w") as f:
        f.write("""================================================================================
DIGITAL STETHOSCOPE - HEART TEST SOUNDS (CirCor DigiScope Test Set)
================================================================================
Organized into 2 simple folders for your presentation:

1. Murmur_Absent/ (Normal Physiological Heart Sounds)
   - Best showcase file: 49568_AV.wav (Aortic Valve)
   - Expected Model Output: Murmur Absent (98.8% confidence)
   - What to tell the guide: Clean S1 (lub) and S2 (dub) valve closures with quiet systolic interval.

2. Murmur_Present/ (Pathological Valve Turbulence)
   - Best showcase file: 9979_TV.wav (Tricuspid Valve) or 9979_MV.wav (Mitral Valve)
   - Expected Model Output: Murmur Present (>99.7% confidence)
   - What to tell the guide: Turbulent regurgitation / stenotic jet noise visible in the 150-450 Hz frequency band.
================================================================================
""")

    lung_guide = os.path.join(BASE_DIR, "data", "raw", "lung", "test", "GUIDE_DEMO_CHEATSHEET.txt")
    with open(lung_guide, "w") as f:
        f.write("""================================================================================
DIGITAL STETHOSCOPE - LUNG TEST SOUNDS (ICBHI 2017 Challenge Test Set)
================================================================================
Organized into 4 intuitive folders for your presentation:

1. Normal/
   - Best showcase file: 105_1b1_Tc_sc_Meditron.wav
   - Expected Model Output: Normal (87.7% confidence)
   - What to tell the guide: Laminar airway flow with smooth low-frequency acoustic energy.

2. Wheezes/
   - Best showcase file: 112_1b1_Lr_sc_Meditron.wav
   - Expected Model Output: Wheezes (55.2% confidence)
   - What to tell the guide: Continuous musical pitch tones (200-600 Hz harmonic bands).

3. Crackles/
   - Best showcase file: 110_1b1_Pr_sc_Meditron.wav
   - Expected Model Output: Crackles / Adventitious
   - What to tell the guide: Explosive acoustic micro-bursts (<20 ms) caused by sudden airway reopening.

4. Crackles_Plus_Wheezes/
   - Best showcase file: 110_1p1_Al_sc_Meditron.wav
   - Expected Model Output: Crackles + Wheezes (64.8% confidence)
   - What to tell the guide: Co-occurring continuous and discontinuous adventitious sounds.
================================================================================
""")
    print("[Cheatsheets] Created GUIDE_DEMO_CHEATSHEET.txt in both heart/test and lung/test.")


if __name__ == "__main__":
    organize_heart_test()
    organize_lung_test()
    create_demo_cheatsheets()
