from __future__ import annotations
import cv2
import numpy as np
from app.config.ajustes import Ajustes

from app.ml.detector import ImagenInvalida, localizar

def decodificar(datos: bytes, aj: Ajustes) -> np.ndarray:
    """Bytes (JPEG/PNG) -> arreglo RGB uint8 (alto, ancho, 3), con la orientación EXIF aplicada."""
    if not datos:
        raise ImagenInvalida("la imagen está vacía")
    if len(datos) > aj.max_imagen_bytes:
        raise ImagenInvalida(f"supera {aj.max_imagen_bytes // (1024 * 1024)} MB")
    bgr = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ImagenInvalida("no es una imagen válida (usa JPEG o PNG)")
    if min(bgr.shape[:2]) < aj.min_lado_imagen:
        raise ImagenInvalida(f"es muy pequeña (mínimo {aj.min_lado_imagen} px por lado)")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

def _central(img: np.ndarray, aj: Ajustes) -> dict:
    """Recorta el cuadrado que enmarca el óvalo de la captura guiada."""
    h, w = img.shape[:2]
    lado = round(aj.recorte_lado * min(h, w))
    top = min(max(round(aj.recorte_cy * h - lado / 2), 0), h - lado)
    left = min(max(round(aj.recorte_cx * w - lado / 2), 0), w - lado)
    return dict(x=left, y=top, lado=lado)

def _region(img: np.ndarray, caja: dict) -> np.ndarray:
    x, y, lado = caja["x"], caja["y"], caja["lado"]
    return img[y:y+lado, x:x+lado]

def recortar_region_fija(img: np.ndarray, aj: Ajustes) -> np.ndarray:
    return _region(img, _central(img, aj))

def preparar_rgb(original: np.ndarray, aj: Ajustes):
    """Comparte la geometría y el tensor entre diagnóstico, alta y asistencia."""
    caja = (localizar(original, aj.yunet_margen) if aj.preprocesamiento == "yunet"
            else _central(original, aj))
    recorte = _region(original, caja)
    return caja, recorte, _tensor(recorte, aj)

def preparar_imagen(datos: bytes, aj: Ajustes) -> np.ndarray:
    """Bytes de imagen -> arreglo float32 (3, alto, ancho) listo para la red."""
    return preparar_rgb(decodificar(datos, aj), aj)[2]

def _tensor(img: np.ndarray, aj: Ajustes) -> np.ndarray:
    img = cv2.resize(img, (aj.entrada_tamano, aj.entrada_tamano), interpolation=cv2.INTER_AREA)
    x = img.astype(np.float32) / 255.0
    x = (x - aj.entrada_media) / aj.entrada_desv
    return np.ascontiguousarray(x.transpose(2, 0, 1))