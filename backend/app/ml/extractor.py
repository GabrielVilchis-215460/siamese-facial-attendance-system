from __future__ import annotations
import logging, os
from functools import lru_cache
from typing import Protocol
import numpy as np
from app.config.ajustes import get_ajustes

log = logging.getLogger(__name__)

class ModeloNoDisponible(RuntimeError):
    pass

class Extractor(Protocol):
    def embeddings(self, lote: np.ndarray) -> np.ndarray:
        """(N, 3, H, W) float32 -> (N, D) float32, normalizado L2."""

class _ExtractorTorch:
    """Base: ejecuta un módulo de PyTorch que recibe imágenes y devuelve embeddings."""

    def __init__(self, torch, modelo) -> None:
        self._torch = torch
        self._modelo = modelo

    def embeddings(self, lote: np.ndarray) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            salida = self._modelo(torch.from_numpy(lote))
        if isinstance(salida, (tuple, list)):
            salida = salida[0]
        return salida.reshape(salida.shape[0], -1).float().cpu().numpy()

def cargar_checkpoint(torch, ruta: str) -> _ExtractorTorch | None:
    """Devuelve el extractor si `ruta` es un checkpoint del notebook; None si no lo es."""
    try:
        ck = torch.load(ruta, map_location="cpu", weights_only=True)
    except Exception as e:  # p. ej. un archivo TorchScript no es un checkpoint
        log.warning("%s no se pudo leer como checkpoint (%s: %s); se intentará como TorchScript",
                    ruta, type(e).__name__, str(e)[:200])
        return None
    if not isinstance(ck, dict) or "state" not in ck or "cfg" not in ck:
        return None
    from app.ml.arquitectura import construir_red

    red = construir_red(ck["cfg"]["encoder"], ck["state"])
    red.load_state_dict(ck["state"])
    red.eval()
    return _ExtractorTorch(torch, red.embed)

def cargar_torchscript(torch, ruta: str) -> _ExtractorTorch:
    if not hasattr(torch.jit, "load"):
        raise ModeloNoDisponible(
            f"{ruta} no es un checkpoint del notebook y PyTorch {torch.__version__} ya no incluye "
            "TorchScript (se eliminó en 2.16). Usa el checkpoint (modelo_final.pt)."
        )
    modelo = torch.jit.load(ruta, map_location="cpu")
    modelo.eval()
    return _ExtractorTorch(torch, modelo)

@lru_cache
def get_extractor() -> Extractor:
    ruta = get_ajustes().modelo_path
    if not os.path.isfile(ruta):
        raise ModeloNoDisponible(f"No se encontró el modelo en {ruta} (variable MODELO_PATH)")
    try:
        import torch
    except ModuleNotFoundError as e:
        raise ModeloNoDisponible("PyTorch no está instalado en la imagen (construye con WITH_TORCH=true)") from e
    try:
        return cargar_checkpoint(torch, ruta) or cargar_torchscript(torch, ruta)
    except ModuleNotFoundError as e:  # p. ej. torchvision para un checkpoint ResNet18
        raise ModeloNoDisponible(f"Falta una dependencia para cargar el modelo: {e.name}") from e