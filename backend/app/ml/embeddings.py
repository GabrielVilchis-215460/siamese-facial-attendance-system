from __future__ import annotations
import numpy as np

def normalizar_l2(v: np.ndarray) -> np.ndarray:
    norma = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(norma == 0):
        raise ValueError("embedding con norma cero")
    return v / norma

def promediar(vectores: np.ndarray, normalizar: bool = True) -> np.ndarray:
    """Embedding promedio de N capturas (N, D) -> (D,). Re-normaliza si `normalizar`."""
    media = vectores.mean(axis=0)
    return normalizar_l2(media) if normalizar else media

def distancias_euclidianas(vectores: np.ndarray, referencia: np.ndarray) -> np.ndarray:
    return np.linalg.norm(vectores - referencia, axis=1)