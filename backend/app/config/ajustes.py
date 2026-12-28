from __future__ import annotations
import json, os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

def _bool(nombre: str, defecto: bool) -> bool:
    return os.environ.get(nombre, str(defecto)).strip().lower() in {"1", "true", "yes", "si", "sí"}

@dataclass(frozen=True)
class Ajustes:
    # Modelo
    modelo_path: str = "/app/ai/modelo_siamesa-v1.pt"
    modelo_version: str = "siamesa-v1"  # se guarda en embeddings.modelo_version (máx. 40 car.)
    # Entrada de la red
    entrada_tamano: int = 160  # lado del cuadrado de entrada, en píxeles
    entrada_media: float = 0.5  # tras escalar a [0, 1]: (x - media) / desv  (notebook: 0.5 / 0.5)
    entrada_desv: float = 0.5
    # Captura guiada: región fija (fracciones del fotograma) que el óvalo de la UI enmarca
    recorte_lado: float = 0.8  # lado del cuadrado como fracción de min(ancho, alto)
    recorte_cx: float = 0.5
    recorte_cy: float = 0.5
    # Embeddings
    normalizar_embeddings: bool = True  # el promedio se re-normaliza a norma 1 (o L2)
    umbral_distancia: float = 0.8  # distancia máxima de una captura al promedio (UMBRAL_PATH o UMBRAL_DISTANCIA)
    # Alta de docentes (AR-08)
    imagenes_registro: int = 10
    max_imagen_bytes: int = 5 * 1024 * 1024
    min_lado_imagen: int = 200  # así el recorte (80 %) es >= 160 px y siempre se reduce, como en el entrenamiento
    # Registro de asistencia
    zona_horaria: str = "America/Ciudad_Juarez"
    ventana_entrada_antes_min: int = 30  # la entrada de un bloque abre estos minutos antes de hora_inicio
    ventana_salida_min: int = 30  # la salida abre/cierra estos minutos antes/después de hora_fin
    antirebote_segundos: int = 60  # mínimo entre dos registros del mismo docente (0 = desactivado)

_CLAVES_UMBRAL = ("umbral_distancia", "umbral", "threshold", "distance_threshold")

def leer_umbral(ruta: str) -> float:
    """Lee el umbral calibrado de un archivo: un número solo, o un JSON con una clave conocida."""
    texto = Path(ruta).read_text(encoding="utf-8").strip()
    try:
        return float(texto)
    except ValueError:
        pass
    datos = json.loads(texto)
    if isinstance(datos, (int, float)):
        return float(datos)
    if isinstance(datos, dict):
        for clave in _CLAVES_UMBRAL:
            if clave in datos:
                return float(datos[clave])
    raise ValueError(f"{ruta}: no se encontró el umbral (claves aceptadas: {', '.join(_CLAVES_UMBRAL)})")

@lru_cache
def get_ajustes() -> Ajustes:
    d = Ajustes()
    e = os.environ.get
    modelo_path = e("MODELO_PATH", d.modelo_path)
    # El umbral sale del archivo de calibración si hay UMBRAL_PATH; si no, de UMBRAL_DISTANCIA.
    umbral_path = e("UMBRAL_PATH")
    umbral = leer_umbral(umbral_path) if umbral_path else float(e("UMBRAL_DISTANCIA", d.umbral_distancia))
    return Ajustes(
        modelo_path=modelo_path,
        # Por defecto la versión es el nombre del archivo del modelo (p. ej. modelo_siamesa-v1)
        modelo_version=e("MODELO_VERSION", Path(modelo_path).stem[:40]),
        entrada_tamano=int(e("ENTRADA_TAMANO", d.entrada_tamano)),
        entrada_media=float(e("ENTRADA_MEDIA", d.entrada_media)),
        entrada_desv=float(e("ENTRADA_DESV", d.entrada_desv)),
        recorte_lado=float(e("RECORTE_LADO", d.recorte_lado)),
        recorte_cx=float(e("RECORTE_CX", d.recorte_cx)),
        recorte_cy=float(e("RECORTE_CY", d.recorte_cy)),
        normalizar_embeddings=_bool("NORMALIZAR_EMBEDDINGS", d.normalizar_embeddings),
        umbral_distancia=umbral,
        imagenes_registro=int(e("IMAGENES_REGISTRO", d.imagenes_registro)),
        zona_horaria=e("ZONA_HORARIA", d.zona_horaria),
        ventana_entrada_antes_min=int(e("VENTANA_ENTRADA_ANTES_MIN", d.ventana_entrada_antes_min)),
        ventana_salida_min=int(e("VENTANA_SALIDA_MIN", d.ventana_salida_min)),
        antirebote_segundos=int(e("ANTIREBOTE_SEGUNDOS", d.antirebote_segundos)),
    )