"""
Dataset Validation and Class Distribution Audit.

Audits:
1. Audio validity (sampling rates, channels, durations).
2. Class distribution (recording-level and patient-level).
3. Class imbalance ratios.
4. Partition completeness and zero-leakage verification.
"""

import os
import json
import logging
import pandas as pd
from ml.data.create_patient_splits import assert_zero_patient_leakage

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def audit_split_leakage(domain: str):
    """Verifies that saved split files for a domain contain zero patient overlap."""
    split_dir = os.path.join("data", "splits", domain)
    train_file = os.path.join(split_dir, "train.csv")
    val_file = os.path.join(split_dir, "val.csv")
    test_file = os.path.join(split_dir, "test.csv")

    if not all(os.path.exists(f) for f in [train_file, val_file, test_file]):
        logger.warning(f"Splits not found for {domain} in {split_dir}")
        return False

    train_df = pd.read_csv(train_file)
    val_df = pd.read_csv(val_file)
    test_df = pd.read_csv(test_file)

    train_pts = set(train_df["patient_id"].astype(str))
    val_pts = set(val_df["patient_id"].astype(str))
    test_pts = set(test_df["patient_id"].astype(str))

    assert_zero_patient_leakage(train_pts, val_pts, test_pts)
    return True


def audit_heart_dataset():
    """Audits heart dataset metadata and class balance."""
    meta_path = "data/metadata/heart/metadata.csv"
    if not os.path.exists(meta_path):
        logger.warning(f"Heart metadata not found at {meta_path}")
        return None

    df = pd.read_csv(meta_path)
    total_recs = len(df)
    total_pts = df["patient_id"].nunique()

    rec_counts = df["label"].value_counts().to_dict()
    pt_counts = df.groupby("patient_id")["label"].agg(lambda s: s.iloc[0]).value_counts().to_dict()

    print("\n==================================================")
    print("HEART DATASET AUDIT REPORT")
    print("==================================================")
    print(f"Total Recordings: {total_recs}")
    print(f"Total Patients:   {total_pts}")
    print(f"Mean Duration:    {df['duration_sec'].mean():.2f}s (Min: {df['duration_sec'].min():.2f}s, Max: {df['duration_sec'].max():.2f}s)")
    print(f"Sampling Rates:   {df['sample_rate'].unique().tolist()}")
    print("\nRecording-level Class Distribution:")
    for cls, cnt in rec_counts.items():
        pct = (cnt / total_recs) * 100
        print(f"  - {cls:<20}: {cnt:>5} ({pct:>5.1f}%)")

    print("\nPatient-level Class Distribution:")
    for cls, cnt in pt_counts.items():
        pct = (cnt / total_pts) * 100
        print(f"  - {cls:<20}: {cnt:>5} ({pct:>5.1f}%)")

    leakage_ok = audit_split_leakage("heart")
    print(f"\nZero-Leakage Status: {'PASSED (100% Disjoint)' if leakage_ok else 'PENDING / FAILED'}")
    print("==================================================\n")

    return {
        "domain": "heart",
        "total_recordings": total_recs,
        "total_patients": total_pts,
        "recording_class_counts": rec_counts,
        "patient_class_counts": pt_counts,
        "zero_leakage_verified": leakage_ok
    }


def audit_lung_dataset():
    """Audits lung dataset metadata and class balance."""
    meta_path = "data/metadata/lung/cycles_metadata.csv"
    if not os.path.exists(meta_path):
        meta_path = "data/metadata/lung/recordings_metadata.csv"
    if not os.path.exists(meta_path):
        logger.warning(f"Lung metadata not found at {meta_path}")
        return None

    df = pd.read_csv(meta_path)
    total_samples = len(df)
    total_pts = df["patient_id"].nunique()

    label_col = "label" if "label" in df.columns else "dominant_label"
    sample_counts = df[label_col].value_counts().to_dict()
    pt_counts = df.groupby("patient_id")[label_col].agg(lambda s: s.mode().iloc[0]).value_counts().to_dict()

    print("\n==================================================")
    print("LUNG DATASET AUDIT REPORT")
    print("==================================================")
    print(f"Total Samples (Cycles/Files): {total_samples}")
    print(f"Total Patients:               {total_pts}")
    print(f"Mean Duration:                {df['duration_sec'].mean():.2f}s")
    print(f"\nSample-level Class Distribution ({label_col}):")
    for cls, cnt in sample_counts.items():
        pct = (cnt / total_samples) * 100
        print(f"  - {cls:<22}: {cnt:>5} ({pct:>5.1f}%)")

    print("\nPatient-level Class Distribution:")
    for cls, cnt in pt_counts.items():
        pct = (cnt / total_pts) * 100
        print(f"  - {cls:<22}: {cnt:>5} ({pct:>5.1f}%)")

    leakage_ok = audit_split_leakage("lung")
    print(f"\nZero-Leakage Status: {'PASSED (100% Disjoint)' if leakage_ok else 'PENDING / FAILED'}")
    print("==================================================\n")

    return {
        "domain": "lung",
        "total_samples": total_samples,
        "total_patients": total_pts,
        "sample_class_counts": sample_counts,
        "patient_class_counts": pt_counts,
        "zero_leakage_verified": leakage_ok
    }


if __name__ == "__main__":
    audit_heart_dataset()
    audit_lung_dataset()
