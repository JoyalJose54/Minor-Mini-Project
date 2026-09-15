"""
Heart Sound Classification Model Wrapper.

Wraps either the CustomAudioCNN or AudioResNet18 specifically for PCG auscultation:
- Input: 1-channel Log-Mel Spectrogram (64 Mels, Fmin=20Hz, Fmax=1000Hz)
- Output: 2 classes: ["Murmur Absent", "Murmur Present"]
- Stores metadata: model architecture, weights, training dataset, and versioning.
"""

import os
import json
import torch
import torch.nn as nn
from ml.models.custom_cnn import CustomAudioCNN
from ml.models.resnet18 import AudioResNet18


class HeartSoundClassifier(nn.Module):
    CLASSES = ["Murmur Absent", "Murmur Present"]

    def __init__(self, architecture="resnet18", pretrained=False):
        super().__init__()
        self.architecture = architecture
        self.num_classes = len(self.CLASSES)

        if architecture == "resnet18":
            self.backbone = AudioResNet18(num_classes=self.num_classes, in_channels=1, pretrained=pretrained)
        elif architecture == "custom_cnn":
            self.backbone = CustomAudioCNN(num_classes=self.num_classes, in_channels=1)
        else:
            raise ValueError(f"Unknown architecture: {architecture}")

    def forward(self, x):
        return self.backbone(x)

    def predict_probabilities(self, x):
        """Returns softmax probabilities for a batch of spectrograms."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=1)
        return probs

    def save_model(self, save_dir: str, version: str = "v1", metrics: dict = None):
        """Saves model weights (.pt) and full metadata.json for traceability."""
        os.makedirs(save_dir, exist_ok=True)
        pt_path = os.path.join(save_dir, f"heart_{self.architecture}_{version}.pt")
        meta_path = os.path.join(save_dir, "metadata.json")

        torch.save(self.state_dict(), pt_path)

        metadata = {
            "model_type": "heart_auscultation",
            "architecture": self.architecture,
            "version": version,
            "classes": self.CLASSES,
            "weights_file": os.path.basename(pt_path),
            "input_shape": [1, 64, "time_steps"],
            "f_min_hz": 20.0,
            "f_max_hz": 1000.0,
            "sample_rate_hz": 4000,
            "metrics": metrics or {},
            "disclaimer": "Educational/research model. Not for clinical diagnosis."
        }

        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        return pt_path, meta_path

    @classmethod
    def load_model(cls, model_dir: str, architecture="resnet18", version="v1", device="cpu"):
        """Loads model weights and metadata from storage directory."""
        pt_path = os.path.join(model_dir, f"heart_{architecture}_{version}.pt")
        model = cls(architecture=architecture)
        if os.path.exists(pt_path):
            state = torch.load(pt_path, map_location=device)
            model.load_state_dict(state)
        model.to(device)
        model.eval()
        return model
