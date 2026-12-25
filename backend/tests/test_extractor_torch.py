"""Carga del checkpoint con PyTorch real. Se omite si PyTorch/torchvision no están instalados."""
import numpy as np
import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
import torch.nn as nn  
import torch.nn.functional as F  
from torchvision import models  
from app.ml.extractor import ModeloNoDisponible, cargar_checkpoint, cargar_torchscript  

class NbEncoderCNN(nn.Module):
    def __init__(self, dim=128):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256), block(256, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, dim))

    def forward(self, x):
        return self.fc(self.pool(self.features(x)).flatten(1))

class NbEncoderResNet18(nn.Module):
    def __init__(self, dim=128, pretrained=True):
        super().__init__()
        self.m = models.resnet18(weights=None)
        self.m.fc = nn.Linear(512, dim)
        self.register_buffer("mu", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x * 0.5 + 0.5 - self.mu) / self.std
        return self.m(x)

class NbSiameseNet(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def embed(self, x):
        return F.normalize(self.encoder(x).float(), dim=1)

def _guardar(red, cfg, ruta):
    torch.save({"state": red.state_dict(), "cfg": cfg, "epoch": 7, "f1_val": 0.9}, ruta)


@pytest.mark.parametrize("encoder,clase", [("resnet18", NbEncoderResNet18), ("cnn", NbEncoderCNN)])
def test_checkpoint_del_notebook_da_los_mismos_embeddings(tmp_path, encoder, clase):
    torch.manual_seed(0)
    red = NbSiameseNet(clase(dim=128))
    # que BatchNorm tenga estadísticas no triviales, como un modelo entrenado
    red.train()
    red.embed(torch.randn(8, 3, 160, 160))
    red.eval()
    ruta = tmp_path / "modelo_siamesa-v1.pt"
    _guardar(red, {"name": "x", "encoder": encoder, "aug": True}, str(ruta))

    extractor = cargar_checkpoint(torch, str(ruta))
    assert extractor is not None
    lote = np.random.default_rng(1).standard_normal((5, 3, 160, 160)).astype(np.float32)
    ours = extractor.embeddings(lote)
    with torch.no_grad():
        ref = red.embed(torch.from_numpy(lote)).numpy()
    assert ours.shape == (5, 128)
    assert np.allclose(ours, ref, atol=1e-5)
    assert np.allclose(np.linalg.norm(ours, axis=1), 1.0, atol=1e-5)  # L2-normalizado

def test_archivo_que_no_es_checkpoint_devuelve_none_y_error_claro(tmp_path):
    ruta = tmp_path / "otro.pt"
    torch.save({"pesos": torch.zeros(2)}, ruta)
    assert cargar_checkpoint(torch, str(ruta)) is None
    if not hasattr(torch.jit, "load"):  # PyTorch >= 2.16
        with pytest.raises(ModeloNoDisponible, match="checkpoint"):
            cargar_torchscript(torch, str(ruta))
