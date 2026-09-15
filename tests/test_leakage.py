"""
Unit tests for zero patient data leakage verification.

CRITICAL TEST:
Ensures that the pipeline detects and forbids any patient overlap
between Train, Validation, and Test splits.
"""

import pytest
import pandas as pd
import numpy as np
from ml.data.create_patient_splits import (
    assert_zero_patient_leakage,
    create_patient_splits,
    DataLeakageError
)


def test_disjoint_patients_pass():
    """Verify that completely disjoint patient sets pass without error."""
    train_patients = {"P001", "P002", "P003", "P004"}
    val_patients = {"P005", "P006"}
    test_patients = {"P007", "P008"}

    # Should not raise
    assert_zero_patient_leakage(train_patients, val_patients, test_patients)


def test_train_val_overlap_raises_leakage_error():
    """Verify that an overlap between Train and Val raises DataLeakageError."""
    train_patients = {"P001", "P002", "P003"}
    val_patients = {"P003", "P004"}  # P003 is leaking!
    test_patients = {"P005", "P006"}

    with pytest.raises(DataLeakageError, match="CRITICAL DATA LEAKAGE DETECTED"):
        assert_zero_patient_leakage(train_patients, val_patients, test_patients)


def test_train_test_overlap_raises_leakage_error():
    """Verify that an overlap between Train and Test raises DataLeakageError."""
    train_patients = {"P001", "P002", "P003"}
    val_patients = {"P004", "P005"}
    test_patients = {"P001", "P006"}  # P001 is leaking!

    with pytest.raises(DataLeakageError, match="CRITICAL DATA LEAKAGE DETECTED"):
        assert_zero_patient_leakage(train_patients, val_patients, test_patients)


def test_val_test_overlap_raises_leakage_error():
    """Verify that an overlap between Val and Test raises DataLeakageError."""
    train_patients = {"P001", "P002"}
    val_patients = {"P003", "P004"}
    test_patients = {"P004", "P005"}  # P004 is leaking!

    with pytest.raises(DataLeakageError, match="CRITICAL DATA LEAKAGE DETECTED"):
        assert_zero_patient_leakage(train_patients, val_patients, test_patients)


def test_create_patient_splits_zero_leakage():
    """
    Simulates a dataset with multiple recordings per patient.
    Verifies that create_patient_splits() maintains strict patient independence.
    """
    rows = []
    # 20 patients, 4 recordings each (80 recordings total)
    for p_idx in range(1, 21):
        p_id = f"PATIENT_{p_idx:03d}"
        label = "Murmur Present" if p_idx % 4 == 0 else "Murmur Absent"
        for rec_idx in range(1, 5):
            rows.append({
                "recording_id": f"{p_id}_rec{rec_idx}",
                "patient_id": p_id,
                "label": label,
                "duration_sec": 15.0
            })

    df = pd.DataFrame(rows)

    train_df, val_df, test_df = create_patient_splits(
        df, target_col="label", train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_state=42
    )

    train_pts = set(train_df["patient_id"])
    val_pts = set(val_df["patient_id"])
    test_pts = set(test_df["patient_id"])

    # 1. Zero leakage check
    assert len(train_pts.intersection(val_pts)) == 0, "Train and Val share patient IDs!"
    assert len(train_pts.intersection(test_pts)) == 0, "Train and Test share patient IDs!"
    assert len(val_pts.intersection(test_pts)) == 0, "Val and Test share patient IDs!"

    # 2. Completeness check
    all_pts = set(df["patient_id"])
    assert train_pts.union(val_pts).union(test_pts) == all_pts, "Some patients were lost in splitting!"

    # 3. All recordings of each patient belong exclusively to one split
    for p_id in all_pts:
        in_train = p_id in train_pts
        in_val = p_id in val_pts
        in_test = p_id in test_pts
        # Exactly one partition must be True
        assert (in_train + in_val + in_test) == 1
