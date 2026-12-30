"""Desde backend, con el contenedor pruebas activo, ejecuta python -m app.scripts.comparar_consultas

Lee pruebas/consulta y compara cada foto contra el registro en SQLite.
No crea archivos, no marca asistencia y no imprime el embedding.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys

# Se ejecuta dentro del servicio de desarrollo, con su modelo y su configuración.
CONSULTA = r'''
import base64
from contextlib import closing
import json
import sqlite3
import sys
import numpy as np
from app.config.ajustes import get_ajustes
from app.ml.embeddings import distancias_euclidianas, normalizar_l2, filas_invalidas
from app.ml.extractor import get_extractor, ModeloNoDisponible
from app.ml.preprocesamiento import preparar_imagen

aj = get_ajustes()
docente = int(sys.argv[1])
try:
    with closing(sqlite3.connect("file:/app/.local/pruebas.sqlite3?mode=ro", uri=True)) as db:
        fila = db.execute("""
            SELECT e.id, e.vector FROM embeddings AS e
            JOIN docentes AS d ON d.id = e.docente_id
            WHERE d.id = ? AND d.activo = 1 AND e.modelo_version = ?
            ORDER BY e.creado_en DESC, e.id DESC LIMIT 1
        """, (docente, aj.version_embedding)).fetchone()
except sqlite3.Error as exc:
    raise SystemExit(f"No se pudo consultar SQLite de desarrollo: {exc}")
if fila is None:
    raise SystemExit(f"Sin registro activo para docente {docente} y modelo {aj.version_embedding}.")
ref = np.asarray(json.loads(fila[1]), dtype=np.float32)
if ref.ndim != 1 or filas_invalidas(ref[None, :]).any():
    raise SystemExit("El vector guardado no es válido.")
try:
    extractor = get_extractor()
except ModeloNoDisponible as exc:
    raise SystemExit(str(exc))
print(f"Docente {docente} | embedding {fila[0]} | {aj.version_embedding} | {ref.size} dimensiones")
print(f"Umbral de distancia: {aj.umbral_distancia:.7f} (se acepta si d <= umbral)")
valores = []
invalidas = 0
for linea in sys.stdin.buffer:
    nombre, datos = json.loads(linea)
    try:
        x = preparar_imagen(base64.b64decode(datos, validate=True), aj)
        v = np.asarray(extractor.embeddings(x[None, ...]), dtype=np.float32)
        if v.shape != (1, ref.size):
            raise SystemExit(f"Dimensiones incompatibles: {v.shape} frente a {ref.shape}.")
        if filas_invalidas(v).any():
            raise ValueError("embedding inválido")
        if aj.normalizar_embeddings:
            v = normalizar_l2(v)
        d = float(distancias_euclidianas(ref[None, :], v[0])[0])
        if not np.isfinite(d):
            raise ValueError("distancia no finita")
    except ValueError as exc:
        print(f"{nombre}: INVÁLIDA ({exc})")
        invalidas += 1
        continue
    valores.append(d)
    estado = "ACEPTADA" if d <= aj.umbral_distancia else "RECHAZADA"
    print(f"{nombre}: {d:.6f}  {estado}")
if not valores:
    raise SystemExit("Sin consultas válidas.")
aceptadas = sum(d <= aj.umbral_distancia for d in valores)
print(f"Aceptadas: {aceptadas}/{len(valores)} | Rechazadas: {len(valores)-aceptadas} | Inválidas: {invalidas}")
print(f"Distancia mínima: {min(valores):.6f} | Media: {np.mean(valores):.6f} | Máxima: {max(valores):.6f}")
'''


def fotos(carpeta):
    if not carpeta.is_dir():
        return []
    return sorted(p for p in carpeta.iterdir()
                  if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docente", type=int, default=1)
    parser.add_argument("--carpeta", type=Path, default=Path("pruebas/consulta"))
    args = parser.parse_args()
    backend = Path(__file__).resolve().parents[2]
    compose = backend.parent / "docker-compose.dev.yml"
    if not compose.is_file():
        parser.error("No se encontró docker-compose.dev.yml en la raíz del proyecto.")
    imagenes = fotos(backend / args.carpeta)
    if not imagenes:
        parser.error(f"Guarda capturas nuevas JPG, JPEG o PNG en {backend / args.carpeta}.")
    # Evita contar dos veces archivos idénticos o reutilizar las fotos locales de alta.
    vistas = {}
    limite = 5 * 1024 * 1024
    registro = fotos(backend / "pruebas/registro")
    if not registro:
        print("Aviso: sin fotos locales en pruebas/registro para comprobar duplicados del alta.")
    for p in registro:
        if p.stat().st_size <= limite:
            vistas[hashlib.sha256(p.read_bytes()).digest()] = "registro"
    consultas = []
    for p in imagenes:
        if p.stat().st_size > limite:
            print(f"{p.name}: omitida por superar 5 MiB")
            continue
        firma = hashlib.sha256(p.read_bytes()).digest()
        if firma in vistas:
            print(f"{p.name}: omitida por ser copia exacta de una foto de {vistas[firma]}")
            continue
        vistas[firma] = "consulta"
        consultas.append(p)
    if not consultas:
        parser.error("No quedan consultas nuevas para comparar.")
    # Las fotos se envían en memoria por stdin al contenedor, sin nuevos volúmenes.
    cmd = ["docker", "compose", "-f", str(compose), "exec", "-T", "pruebas",
           "python", "-u", "-c", CONSULTA, str(args.docente)]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proceso:
            try:
                for p in consultas:
                    datos = base64.b64encode(p.read_bytes()).decode("ascii")
                    proceso.stdin.write((json.dumps([p.name, datos]) + "\n").encode("ascii"))
                proceso.stdin.close()
            except BrokenPipeError:
                pass
            return proceso.wait()
    except FileNotFoundError as exc:
        raise SystemExit(f"No se encontró {exc.filename}. Comprueba Docker y las rutas.") from exc


if __name__ == "__main__":
    sys.exit(main())
