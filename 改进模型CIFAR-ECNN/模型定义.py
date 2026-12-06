"""Improved CIFAR-10 CNN definition and checkpoint loader."""
from pathlib import Path
import torch
from torch import nn

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.12),
        )
    def forward(self, x):
        return self.layers(x)

class ImprovedNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 10))
    def forward(self, x):
        return self.classifier(self.features(x))

def load_model(checkpoint=None, device='cpu'):
    if checkpoint is None:
        checkpoint = Path(__file__).with_name('cifar10_improved.pt')
    try:
        weights = torch.load(checkpoint, map_location=device, weights_only=True)
    except TypeError:
        weights = torch.load(checkpoint, map_location=device)
    model = ImprovedNet()
    model.load_state_dict(weights)
    return model.to(device).eval()
