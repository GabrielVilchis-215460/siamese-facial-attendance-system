"""YuNet en CPU. Solo localiza el rostro. No modifica los pesos de la siamesa."""
from __future__ import annotations
import hashlib, cv2
from functools import lru_cache
from pathlib import Path
from threading import Lock
import numpy as np

RUTA = Path(__file__).resolve().parents[2] / "ai/face_detection_yunet_2026may.onnx"
SHA256 = "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0"
TAMANO = 320
CONFIANZA = 0.80
_SUPRESION = 0.30
_candado = Lock()

# Errores
class DetectorNoDisponible(RuntimeError):
    """Fallo del detector, separado de los problemas de una captura."""

class ImagenInvalida(ValueError):
    """La captura no se puede usar."""

class RostrosInvalidos(ImagenInvalida):
    def __init__(self, cantidad: int):
        self.cantidad = cantidad
        super().__init__("No se detectó ningún rostro" if cantidad == 0 else
                         f"Se detectaron {cantidad} rostros. Debe aparecer solo uno.")

@lru_cache(maxsize=1)
def _cargar():
    try:
        if hashlib.sha256(RUTA.read_bytes()).hexdigest() != SHA256:
            raise DetectorNoDisponible("El ONNX de YuNet no coincide con la versión de V2.")
        return cv2.FaceDetectorYN.create(str(RUTA), "", (TAMANO, TAMANO),
                                         CONFIANZA, _SUPRESION, 5000)
    except (OSError, cv2.error, AttributeError) as exc:
        raise DetectorNoDisponible(f"Revisa ai/{RUTA.name} y la instalación de OpenCV.") from exc

def _detectar(bgr: np.ndarray):
    # OpenCV conserva estado entre inferencias. No compartirlo de manera concurrente.
    with _candado:
        try:
            _, caras = _cargar().detect(bgr)
        except cv2.error as exc:
            raise DetectorNoDisponible("Falló la inferencia de YuNet.") from exc
        return [] if caras is None else caras.copy()

def localizar(rgb: np.ndarray, margen: float) -> dict:
    """Detecta en un lienzo sin deformar y recorta un cuadrado sobre la imagen original."""
    h, w = rgb.shape[:2]
    escala = TAMANO / max(w, h)
    ancho, alto = max(1, round(w*escala)), max(1, round(h*escala))
    ix, iy = (TAMANO-ancho)//2, (TAMANO-alto)//2
    lienzo = np.zeros((TAMANO, TAMANO, 3), dtype=np.uint8)
    reducida = cv2.resize(rgb, (ancho, alto), interpolation=cv2.INTER_AREA if escala < 1 else cv2.INTER_LINEAR)
    lienzo[iy:iy+alto, ix:ix+ancho] = cv2.cvtColor(reducida, cv2.COLOR_RGB2BGR)
    caras = _detectar(lienzo)
    if len(caras) != 1:
        raise RostrosInvalidos(len(caras))
    cara = caras[0]
    if not np.isfinite(cara).all():
        raise ImagenInvalida("YuNet devolvió coordenadas inválidas.")
    x, y, a, b = map(float, cara[:4])
    x0, x1 = max(0, (x-ix)*w/ancho), min(w, (x+a-ix)*w/ancho)
    y0, y1 = max(0, (y-iy)*h/alto), min(h, (y+b-iy)*h/alto)
    if x1-x0 < 1 or y1-y0 < 1:
        raise ImagenInvalida("El rostro está fuera del encuadre.")
    mayor = max(x1-x0, y1-y0)
    if mayor > min(h,w):
        raise ImagenInvalida("El rostro no cabe en el recorte cuadrado. Aléjate de la cámara.")
    lado = min(h, w, int(np.ceil(mayor*(1+2*margen))))
    izquierda = min(max(round((x0+x1-lado)/2), 0), w-lado)
    arriba = min(max(round((y0+y1-lado)/2), 0), h-lado)
    return dict(x=izquierda, y=arriba, lado=lado, confianza=float(cara[-1]), rostros=1)