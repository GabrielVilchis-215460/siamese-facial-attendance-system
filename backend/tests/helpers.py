import cv2
import numpy as np

class ExtractorFalso:
    """Embedding = color medio de la captura, sin normalizar (3 dimensiones)."""

    def embeddings(self, lote: np.ndarray) -> np.ndarray:
        # lote: (N, 3, H, W) en [0, 1]; se usa el color medio como "rostro"
        v = lote.mean(axis=(2, 3))
        return v.astype(np.float32)

def png(color: tuple[int, int, int], lado: int = 300) -> bytes:
    img = np.full((lado, lado, 3), color[::-1], np.uint8)  # color dado en RGB; OpenCV guarda BGR
    return cv2.imencode(".png", img)[1].tobytes()

def capturas(n: int = 10, base=(200, 120, 90), extra=()):
    """n capturas de la 'misma persona' (variaciones pequeñas) + capturas extra."""
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        c = tuple(int(np.clip(b + rng.integers(-6, 7), 0, 255)) for b in base)
        out.append(png(c))
    out.extend(extra)
    return out

def alta(client, imagenes, **campos):
    datos = {"numero_empleado": "E001", "nombre": "Ana", "apellido": "Pérez", "correo": "ana@uni.mx"}
    datos.update(campos)
    return client.post("/api/v1/docentes", data=datos,
                       files=[("imagenes", (f"{i}.png", b, "image/png")) for i, b in enumerate(imagenes)])
