"""Revisa capturas con el modelo REAL, sin tocar la base de datos.
Uso (desde backend/, o /app dentro del contenedor):

    python -m app.scripts.probar_capturas pruebas/yo pruebas/otra_persona

Muestra la distancia de cada foto al embedding promedio de la carpeta (debe quedar por debajo
del umbral) y, si das una segunda carpeta, la distancia de esas fotos a tu promedio (debe quedar
por encima). Usa MODELO_PATH, UMBRAL_PATH y ENTRADA_* igual que la aplicación.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from app.config.ajustes import get_ajustes
from app.ml.embeddings import distancias_euclidianas, normalizar_l2, promediar
from app.ml.extractor import get_extractor
from app.ml.preprocesamiento import ImagenInvalida, preparar_imagen

EXT = {".jpg", ".jpeg", ".png"}

def embeddings_de(carpeta: Path, extractor, aj) -> tuple[list[str], np.ndarray]:
    nombres, tensores = [], []
    for ruta in sorted(p for p in carpeta.iterdir() if p.suffix.lower() in EXT):
        try:
            tensores.append(preparar_imagen(ruta.read_bytes(), aj))
            nombres.append(ruta.name)
        except ImagenInvalida as e:
            print(f"  ! {ruta.name}: {e}")
    if not tensores:
        raise SystemExit(f"No hay imágenes utilizables en {carpeta}")
    return nombres, normalizar_l2(np.asarray(extractor.embeddings(np.stack(tensores)), dtype=np.float32))

def main() -> None:
    if not 2 <= len(sys.argv) <= 3:
        raise SystemExit(__doc__)
    aj, extractor = get_ajustes(), get_extractor()
    print(f"Modelo: {aj.version_embedding} | umbral: {aj.umbral_distancia:.4f}\n")

    nombres, emb = embeddings_de(Path(sys.argv[1]), extractor, aj)
    promedio = promediar(emb, aj.normalizar_embeddings)
    d = distancias_euclidianas(emb, promedio)
    print(f"{sys.argv[1]}: {len(nombres)} imágenes, embedding de {emb.shape[1]} valores")
    for n, x in zip(nombres, d):
        print(f"  {n:<32} {x:.4f}  {'OK' if x <= aj.umbral_distancia else 'LEJOS (se rechazaría)'}")
    print(f"  -> máxima: {d.max():.4f} | media: {d.mean():.4f}")

    if len(sys.argv) == 3:
        nombres2, emb2 = embeddings_de(Path(sys.argv[2]), extractor, aj)
        d2 = distancias_euclidianas(emb2, promedio)
        print(f"\n{sys.argv[2]} contra el promedio de {sys.argv[1]}:")
        for n, x in zip(nombres2, d2):
            print(f"  {n:<32} {x:.4f}  {'se rechazaría (bien)' if x > aj.umbral_distancia else 'ACEPTADA (falso positivo)'}")
        print(f"  -> mínima: {d2.min():.4f} | misma persona (máx.): {d.max():.4f} | umbral: {aj.umbral_distancia:.4f}")

if __name__ == "__main__":
    main()
