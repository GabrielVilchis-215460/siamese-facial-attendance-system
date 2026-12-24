from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class EncoderCNN(nn.Module):
    def __init__(self, dim: int = 128):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128),
                                      block(128, 256), block(256, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, dim))

    def forward(self, x):
        return self.fc(self.pool(self.features(x)).flatten(1))

class EncoderResNet18(nn.Module):
    def __init__(self, dim: int = 128):
        super().__init__()
        from torchvision import models  # import diferido: solo si el checkpoint es ResNet18

        self.m = models.resnet18(weights=None)  # los pesos vienen del checkpoint
        self.m.fc = nn.Linear(512, dim)
        self.register_buffer("mu", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x * 0.5 + 0.5 - self.mu) / self.std  # de [-1, 1] a la normalización de ImageNet
        return self.m(x)

class SiameseNet(nn.Module):
    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    def embed(self, x):
        return F.normalize(self.encoder(x).float(), dim=1)

    def forward(self, a, b):
        ea, eb = self.embed(a), self.embed(b)
        return (ea - eb).pow(2).sum(1).add(1e-8).sqrt()  # distancia euclidiana

def construir_red(encoder: str, estado: dict) -> SiameseNet:
    """Crea la red del tipo indicado en cfg["encoder"], con la dimensión que traiga el checkpoint."""
    if encoder == "resnet18":
        enc = EncoderResNet18(dim=estado["encoder.m.fc.weight"].shape[0])
    elif encoder == "cnn":
        enc = EncoderCNN(dim=estado["encoder.fc.1.weight"].shape[0])
    else:
        raise ValueError(f"Encoder desconocido en el checkpoint: {encoder!r} (se esperaba 'cnn' o 'resnet18')")
    return SiameseNet(enc)