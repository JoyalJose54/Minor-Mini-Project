"""
ResNet-18 Adapted for Single-Channel Log-Mel Spectrograms.

Modifications:
- First convolution adapted to 1 input channel (Log-Mel Spectrogram).
- Transfer learning weight adaptation: averages 3-channel ImageNet filters across channel dimension.
- Custom classification head with Dropout (0.3) for regularization.
"""

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class AudioResNet18(nn.Module):
    def __init__(self, num_classes: int = 2, in_channels: int = 1, pretrained: bool = False):
        super().__init__()
        self.num_classes = num_classes

        # Instantiate base ResNet18
        if pretrained:
            weights = ResNet18_Weights.DEFAULT
            base_model = resnet18(weights=weights)
        else:
            base_model = resnet18(weights=None)

        # Modify first conv layer to accept in_channels (1 instead of 3)
        orig_conv = base_model.conv1
        self.conv1 = nn.Conv2d(
            in_channels,
            orig_conv.out_channels,
            kernel_size=orig_conv.kernel_size,
            stride=orig_conv.stride,
            padding=orig_conv.padding,
            bias=orig_conv.bias is not None
        )

        if pretrained:
            # Average original RGB weights across the 3 channels to initialize 1-channel filter
            with torch.no_grad():
                self.conv1.weight.copy_(orig_conv.weight.mean(dim=1, keepdim=True))

        self.bn1 = base_model.bn1
        self.relu = base_model.relu
        self.maxpool = base_model.maxpool

        # Residual stages
        self.layer1 = base_model.layer1
        self.layer2 = base_model.layer2
        self.layer3 = base_model.layer3
        self.layer4 = base_model.layer4

        # Adaptive average pooling
        self.avgpool = base_model.avgpool

        # Custom classifier head with Dropout
        in_features = base_model.fc.in_features
        self.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        # x shape: (batch_size, 1, n_mels, time_steps)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        logits = self.fc(x)
        return logits
