"""
Baseline Classical Machine Learning Classifiers.

Implements:
1. Random Forest Classifier with balanced class weighting.
2. Support Vector Machine (SVM, RBF kernel with Platt calibration) with balanced class weighting.

Trained on 52 handcrafted acoustic features with strictly independent feature standardization.
"""

import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler


class ClassicalBaselineModel:
    def __init__(self, model_type="random_forest", num_classes=2, class_names=None):
        self.model_type = model_type
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        self.scaler = StandardScaler()

        if model_type == "random_forest":
            self.clf = RandomForestClassifier(
                n_estimators=150,
                max_depth=12,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        elif model_type == "svm":
            self.clf = SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                probability=True,
                class_weight="balanced",
                random_state=42
            )
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        self.is_fitted = False

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """Fits scaler and classifier strictly on training set."""
        X_scaled = self.scaler.fit_transform(X_train)
        self.clf.fit(X_scaled, y_train)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray):
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting.")
        X_scaled = self.scaler.transform(X)
        return self.clf.predict(X_scaled)

    def predict_proba(self, X: np.ndarray):
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting.")
        X_scaled = self.scaler.transform(X)
        return self.clf.predict_proba(X_scaled)

    def save(self, filepath: str):
        with open(filepath, "wb") as f:
            pickle.dump({
                "model_type": self.model_type,
                "num_classes": self.num_classes,
                "class_names": self.class_names,
                "scaler": self.scaler,
                "clf": self.clf
            }, f)

    @classmethod
    def load(cls, filepath: str):
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        obj = cls(model_type=data["model_type"], num_classes=data["num_classes"], class_names=data["class_names"])
        obj.scaler = data["scaler"]
        obj.clf = data["clf"]
        obj.is_fitted = True
        return obj
