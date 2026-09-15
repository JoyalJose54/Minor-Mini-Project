"""
Lung Model Training Pipeline (Baseline ML, Custom CNN, and ResNet18).

Trains 4-class respiratory sound classifiers on patient-split ICBHI datasets:
- Classes: ["Normal", "Crackles", "Wheezes", "Crackles + Wheezes"]
- Baseline 1: Random Forest on 52 handcrafted features
- Baseline 2: Custom Audio CNN on Log-Mel Spectrograms
- Baseline 3: Adapted ResNet-18 on Log-Mel Spectrograms

Enforces:
- Zero patient leakage
- Training-only data augmentation
- Class-weighted Cross-Entropy loss for imbalanced classes
- Early stopping based on validation Macro-F1
- Saves best checkpoints to `models/lung/` with metadata
"""

import os
import json
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.data.dataset import AuscultationDataset
from ml.models.baseline_ml import ClassicalBaselineModel
from ml.models.lung_model import LungSoundClassifier
from ml.training.train_utils import compute_class_weights, calculate_metrics, EarlyStopping
from ml.features.acoustic_descriptors import extract_acoustic_features
from ml.preprocessing.pipeline import PreprocessingPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


def train_classical_baseline(train_df, val_df, test_df):
    """Extracts handcrafted features and trains Random Forest for 4-class lung sounds."""
    logger.info("--- Training Classical ML Baseline (Random Forest) for Lung Sounds ---")
    pipe = PreprocessingPipeline(mode="lung")

    def extract_set(df, max_samples=500):
        X, y, pt_ids = [], [], []
        path_col = "audio_path" if "audio_path" in df.columns else "original_path"
        label_col = "label_idx" if "label_idx" in df.columns else "dominant_label"
        sample_df = df.sample(min(len(df), max_samples), random_state=42) if len(df) > max_samples else df
        for _, row in sample_df.iterrows():
            p_path = row[path_col]
            label = int(row[label_col]) if str(row[label_col]).isdigit() else 0
            pt_id = str(row["patient_id"])
            if not os.path.exists(p_path):
                continue
            try:
                proc = pipe.process(p_path, inference=False)
                if proc["segments"]:
                    seg = proc["segments"][0]
                    feats, _ = extract_acoustic_features(seg["audio"], sr=pipe.target_sr)
                    X.append(feats)
                    y.append(label)
                    pt_ids.append(pt_id)
            except Exception:
                continue
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64), pt_ids

    X_train, y_train, _ = extract_set(train_df, max_samples=600)
    X_val, y_val, _ = extract_set(val_df, max_samples=150)
    X_test, y_test, _ = extract_set(test_df, max_samples=150)

    rf_model = ClassicalBaselineModel(model_type="random_forest", num_classes=4, class_names=LungSoundClassifier.CLASSES)
    rf_model.fit(X_train, y_train)

    y_test_pred = rf_model.predict(X_test)
    y_test_probs = rf_model.predict_proba(X_test)
    test_metrics = calculate_metrics(y_test, y_test_pred, y_test_probs, num_classes=4)

    logger.info(f"Random Forest Test Accuracy: {test_metrics['accuracy']:.4f}, Macro-F1: {test_metrics['macro_f1']:.4f}")
    rf_model.save("models/lung/lung_random_forest.pkl")
    return test_metrics


def train_neural_model(architecture: str, train_ds, val_ds, test_ds, epochs=12, batch_size=32, lr=1e-3):
    import time
    logger.info(f"==================================================")
    logger.info(f"Training Neural Architecture for Lung: {architecture.upper()} (CPU Optimized)")
    logger.info(f"Train cycles: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    logger.info(f"==================================================")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    all_train_labels = np.array([item["label_idx"] for item in train_ds.items])
    class_weights = compute_class_weights(all_train_labels, num_classes=4).to(device)

    model = LungSoundClassifier(architecture=architecture, pretrained=False).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    early_stopping = EarlyStopping(patience=4, mode="max")

    best_val_f1 = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        t_epoch = time.time()
        model.train()
        train_loss = 0.0

        for b_idx, (tensors, labels, _) in enumerate(train_loader):
            tensors, labels = tensors.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(tensors)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(labels)

            if (b_idx + 1) % 25 == 0 or (b_idx + 1) == len(train_loader):
                print(f"  --> [{architecture.upper()}] Epoch [{epoch:02d}/{epochs}] | Batch [{b_idx+1:03d}/{len(train_loader):03d}] | Loss: {loss.item():.4f}", flush=True)

        train_loss /= len(train_ds)
        scheduler.step()

        # Validation loop
        model.eval()
        val_preds, val_targets, val_probs = [], [], []
        with torch.no_grad():
            for tensors, labels, _ in val_loader:
                tensors = tensors.to(device)
                logits = model(tensors)
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(probs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(labels.numpy())
                val_probs.extend(probs.cpu().numpy())

        val_metrics = calculate_metrics(
            np.array(val_targets), np.array(val_preds), np.array(val_probs), num_classes=4
        )
        val_f1 = val_metrics["macro_f1"]
        elapsed = time.time() - t_epoch

        logger.info(f"Epoch [{epoch:02d}/{epochs}] ({elapsed:.1f}s) | Train Loss: {train_loss:.4f} | Val Bal-Acc: {val_metrics['balanced_accuracy']*100:.1f}% | Val Macro-F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = model.state_dict().copy()

        if early_stopping(val_f1, epoch):
            best_state = model.state_dict().copy()

        if early_stopping.early_stop:
            logger.info(f"Early stopping triggered at epoch {epoch}. Best epoch was {early_stopping.best_epoch}")
            break

    # Load best checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)

    # Test evaluation
    model.eval()
    test_preds, test_targets, test_probs = [], [], []
    with torch.no_grad():
        for tensors, labels, _ in test_loader:
            tensors = tensors.to(device)
            logits = model(tensors)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            test_preds.extend(preds.cpu().numpy())
            test_targets.extend(labels.numpy())
            test_probs.extend(probs.cpu().numpy())

    test_metrics = calculate_metrics(
        np.array(test_targets), np.array(test_preds), np.array(test_probs), num_classes=4
    )

    logger.info(f"[{architecture.upper()}] LUNG TEST RESULTS: Accuracy: {test_metrics['accuracy']*100:.2f}%, Macro-F1: {test_metrics['macro_f1']:.4f}, Bal-Acc: {test_metrics['balanced_accuracy']*100:.2f}%")

    # Save model and report
    save_dir = "models/lung"
    model.save_model(save_dir=save_dir, version="v1", metrics=test_metrics)

    exp_dir = "experiments/lung"
    os.makedirs(exp_dir, exist_ok=True)
    with open(os.path.join(exp_dir, f"{architecture}_metrics.json"), "w") as f:
        json.dump(test_metrics, f, indent=2)

    return test_metrics


def run_lung_training():
    split_dir = "data/splits/lung"
    train_csv = os.path.join(split_dir, "train.csv")
    val_csv = os.path.join(split_dir, "val.csv")
    test_csv = os.path.join(split_dir, "test.csv")

    if not all(os.path.exists(f) for f in [train_csv, val_csv, test_csv]):
        logger.error(f"Lung splits not found in {split_dir}. Please run create_patient_splits.py first.")
        return

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)

    results = {}
    
    # 1. Classical ML Baseline
    results["random_forest"] = train_classical_baseline(train_df, val_df, test_df)

    # 2. Pre-instantiate datasets once for all neural models
    logger.info("Pre-loading Lung datasets into memory with spectrogram cache...")
    train_ds = AuscultationDataset(train_df, mode="lung", augment=True)
    val_ds = AuscultationDataset(val_df, mode="lung", augment=False)
    test_ds = AuscultationDataset(test_df, mode="lung", augment=False)

    # 3. Train Neural Models
    results["custom_cnn"] = train_neural_model("custom_cnn", train_ds, val_ds, test_ds, epochs=12, batch_size=32)
    results["resnet18"] = train_neural_model("resnet18", train_ds, val_ds, test_ds, epochs=12, batch_size=32)

    # Print summary comparison
    print("\n==================================================")
    print("LUNG MODEL COMPARISON SUMMARY (Academic Benchmark)")
    print("==================================================")
    print(f"{'Model':<18} | {'Accuracy':<10} | {'Macro-F1':<10} | {'Bal-Acc':<10}")
    print("-" * 55)
    for model_name, m in results.items():
        acc = f"{m.get('accuracy', 0)*100:.1f}%"
        f1 = f"{m.get('macro_f1', 0):.3f}"
        bacc = f"{m.get('balanced_accuracy', 0)*100:.1f}%"
        print(f"{model_name:<18} | {acc:<10} | {f1:<10} | {bacc:<10}")
    print("==================================================\n")


if __name__ == "__main__":
    run_lung_training()
