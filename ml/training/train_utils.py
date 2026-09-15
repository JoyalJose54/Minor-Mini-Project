"""
Training Utilities, Loss Functions, Balanced Samplers, and Clinical Evaluation Metrics.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score
)


def compute_class_weights(labels: np.ndarray, num_classes: int):
    """
    Computes inverse frequency class weights:
    w_c = N / (C * N_c)
    """
    classes, counts = np.unique(labels, return_counts=True)
    total_samples = len(labels)
    weights = np.ones(num_classes, dtype=np.float32)

    for c, cnt in zip(classes, counts):
        if c < num_classes:
            weights[c] = total_samples / (num_classes * cnt)

    # Normalize weights so mean is 1.0
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_probs: np.ndarray = None, num_classes: int = 2):
    """
    Calculates comprehensive clinical and statistical metrics:
    - Accuracy, Balanced Accuracy
    - Macro Precision, Recall (Sensitivity), F1-Score
    - Specificity per class
    - Confusion Matrix
    - ROC-AUC (where computable)
    """
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), zero_division=0
    )
    macro_f1 = np.mean(f1)
    macro_precision = np.mean(precision)
    macro_recall = np.mean(recall)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    # Compute Specificity per class: TN / (TN + FP)
    specificity = []
    for c in range(num_classes):
        tp = cm[c, c]
        fn = np.sum(cm[c, :]) - tp
        fp = np.sum(cm[:, c]) - tp
        tn = np.sum(cm) - (tp + fn + fp)
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        specificity.append(float(spec))

    metrics = {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "macro_f1": float(macro_f1),
        "macro_precision": float(macro_precision),
        "macro_recall_sensitivity": float(macro_recall),
        "per_class_sensitivity": [float(r) for r in recall],
        "per_class_specificity": specificity,
        "per_class_f1": [float(f) for f in f1],
        "confusion_matrix": cm.tolist()
    }

    # Optional ROC-AUC
    if y_probs is not None:
        try:
            if num_classes == 2:
                # Binary ROC-AUC
                auc = roc_auc_score(y_true, y_probs[:, 1])
                metrics["roc_auc"] = float(auc)
            else:
                # Multiclass One-vs-Rest ROC-AUC
                auc = roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro")
                metrics["roc_auc"] = float(auc)
        except Exception:
            metrics["roc_auc"] = None

    return metrics


class EarlyStopping:
    """Early stops training when validation metric stops improving."""
    def __init__(self, patience: int = 7, mode: str = "max", delta: float = 0.001):
        self.patience = patience
        self.mode = mode
        self.delta = delta
        self.counter = 0
        self.best_score = -np.inf if mode == "max" else np.inf
        self.early_stop = False
        self.best_epoch = 0

    def __call__(self, current_score: float, epoch: int):
        if self.mode == "max":
            improved = current_score > (self.best_score + self.delta)
        else:
            improved = current_score < (self.best_score - self.delta)

        if improved:
            self.best_score = current_score
            self.best_epoch = epoch
            self.counter = 0
            return True  # Model should be saved as best
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False
