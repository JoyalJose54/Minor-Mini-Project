"""
Patient-Level Dataset Splitting and Leakage Prevention.

CRITICAL REQUIREMENT:
All recordings and segments originating from the same patient/subject
MUST stay strictly within the same split (Train, Val, or Test).
No patient ID can appear in more than one partition.

Automated leakage detection raises `DataLeakageError` immediately if any
overlap is detected.
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SEED = 42


class DataLeakageError(Exception):
    """Raised when patient identifiers leak across train, validation, or test partitions."""
    pass


def assert_zero_patient_leakage(train_patients: set, val_patients: set, test_patients: set):
    """
    Validates that patient ID sets are strictly mutually disjoint.
    Raises DataLeakageError if any intersection is non-empty.
    """
    train_val_overlap = train_patients.intersection(val_patients)
    train_test_overlap = train_patients.intersection(test_patients)
    val_test_overlap = val_patients.intersection(test_patients)

    has_leakage = False
    error_msg = ["CRITICAL DATA LEAKAGE DETECTED!"]

    if train_val_overlap:
        has_leakage = True
        error_msg.append(f"Train/Val overlap ({len(train_val_overlap)} patients): {sorted(list(train_val_overlap))[:5]}")
    if train_test_overlap:
        has_leakage = True
        error_msg.append(f"Train/Test overlap ({len(train_test_overlap)} patients): {sorted(list(train_test_overlap))[:5]}")
    if val_test_overlap:
        has_leakage = True
        error_msg.append(f"Val/Test overlap ({len(val_test_overlap)} patients): {sorted(list(val_test_overlap))[:5]}")

    if has_leakage:
        full_error = "\n".join(error_msg)
        logger.critical(full_error)
        raise DataLeakageError(full_error)

    logger.info("Zero patient leakage verified: Train, Validation, and Test patient sets are 100% disjoint.")


def create_patient_splits(metadata_df: pd.DataFrame, target_col="label",
                          train_ratio=0.70, val_ratio=0.15, test_ratio=0.15,
                          random_state=SEED):
    """
    Performs patient-level stratified train/val/test splitting.
    
    1. Aggregates each patient's dominant class label.
    2. Splits patient IDs using stratified random sampling.
    3. Maps all individual recordings/cycles of each patient into their respective split.
    4. Executes rigorous zero-leakage check.
    """
    if "patient_id" not in metadata_df.columns:
        raise ValueError("metadata_df must contain 'patient_id' column")

    # Find patient dominant label for stratification
    patient_labels = (
        metadata_df.groupby("patient_id")[target_col]
        .agg(lambda s: s.mode().iloc[0] if not s.empty else s.iloc[0])
        .reset_index()
    )

    patients = patient_labels["patient_id"].values
    labels = patient_labels[target_col].values

    # Step 1: Split into Train (70%) and Temp (30%)
    temp_ratio = val_ratio + test_ratio
    train_pts, temp_pts, train_y, temp_y = train_test_split(
        patients, labels,
        test_size=temp_ratio,
        stratify=labels if len(np.unique(labels)) > 1 and min(pd.Series(labels).value_counts()) >= 2 else None,
        random_state=random_state
    )

    # Step 2: Split Temp (30%) equally into Val (15%) and Test (15%)
    val_relative_ratio = val_ratio / temp_ratio
    val_pts, test_pts, _, _ = train_test_split(
        temp_pts, temp_y,
        test_size=(1.0 - val_relative_ratio),
        stratify=temp_y if len(np.unique(temp_y)) > 1 and min(pd.Series(temp_y).value_counts()) >= 2 else None,
        random_state=random_state
    )

    train_set = set(train_pts)
    val_set = set(val_pts)
    test_set = set(test_pts)

    # Verify zero leakage
    assert_zero_patient_leakage(train_set, val_set, test_set)

    # Map full metadata rows to splits
    train_df = metadata_df[metadata_df["patient_id"].isin(train_set)].copy()
    val_df = metadata_df[metadata_df["patient_id"].isin(val_set)].copy()
    test_df = metadata_df[metadata_df["patient_id"].isin(test_set)].copy()

    return train_df, val_df, test_df


def save_splits(train_df, val_df, test_df, output_dir, domain_name):
    """Saves split CSVs and partition metadata report."""
    os.makedirs(output_dir, exist_ok=True)

    train_csv = os.path.join(output_dir, "train.csv")
    val_csv = os.path.join(output_dir, "val.csv")
    test_csv = os.path.join(output_dir, "test.csv")
    summary_json = os.path.join(output_dir, "split_summary.json")

    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    summary = {
        "domain": domain_name,
        "random_seed": SEED,
        "patients": {
            "train": int(train_df["patient_id"].nunique()),
            "val": int(val_df["patient_id"].nunique()),
            "test": int(test_df["patient_id"].nunique()),
            "total": int(train_df["patient_id"].nunique() + val_df["patient_id"].nunique() + test_df["patient_id"].nunique())
        },
        "samples": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
            "total": len(train_df) + len(val_df) + len(test_df)
        },
        "train_class_distribution": train_df["label"].value_counts().to_dict(),
        "val_class_distribution": val_df["label"].value_counts().to_dict(),
        "test_class_distribution": test_df["label"].value_counts().to_dict(),
    }

    with open(summary_json, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"[{domain_name.upper()}] Patient Splits Successfully Generated:")
    logger.info(f"Train Patients: {summary['patients']['train']} ({summary['samples']['train']} rows)")
    logger.info(f"Val Patients:   {summary['patients']['val']} ({summary['samples']['val']} rows)")
    logger.info(f"Test Patients:  {summary['patients']['test']} ({summary['samples']['test']} rows)")
    logger.info(f"Saved to: {output_dir}")


def run_heart_splits():
    meta_path = "data/metadata/heart/metadata.csv"
    if not os.path.exists(meta_path):
        logger.warning(f"Heart metadata not found at {meta_path}. Skipping.")
        return
    df = pd.read_csv(meta_path)
    train_df, val_df, test_df = create_patient_splits(df, target_col="label")
    save_splits(train_df, val_df, test_df, "data/splits/heart", "heart")


def run_lung_splits():
    meta_path = "data/metadata/lung/cycles_metadata.csv"
    if not os.path.exists(meta_path):
        meta_path = "data/metadata/lung/recordings_metadata.csv"
    if not os.path.exists(meta_path):
        logger.warning(f"Lung metadata not found at {meta_path}. Skipping.")
        return
    df = pd.read_csv(meta_path)
    target_col = "label" if "label" in df.columns else "dominant_label"
    train_df, val_df, test_df = create_patient_splits(df, target_col=target_col)
    save_splits(train_df, val_df, test_df, "data/splits/lung", "lung")


if __name__ == "__main__":
    logger.info("Generating patient-level train/val/test splits...")
    run_heart_splits()
    run_lung_splits()
