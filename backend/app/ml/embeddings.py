from __future__ import annotations
import numpy as np

def filas_invalidas(v: np.ndarray) -> np.ndarray:
    """Una captura sin dirección o con valores no finitos no sirve para comparar."""
    return ~np.isfinite(v).all(axis=1) | ~np.any(v != 0, axis=1)

def normalizar_l2(v: np.ndarray) -> np.ndarray:
    norma = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.isfinite(norma).all() or np.any(norma == 0):
        raise ValueError("embedding con norma no finita o cero")
    return v / norma

def promediar(vectores: np.ndarray, normalizar: bool = True) -> np.ndarray:
    """Embedding promedio de N capturas (N, D) -> (D,). Re-normaliza si `normalizar`."""
    media = vectores.mean(axis=0)
    return normalizar_l2(media) if normalizar else media

def distancias_euclidianas(vectores: np.ndarray, referencia: np.ndarray) -> np.ndarray:
    return np.linalg.norm(vectores - referencia, axis=1)