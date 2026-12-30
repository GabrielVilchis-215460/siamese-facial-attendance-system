"""Diagnóstico V1 de consultas contra un docente de SQLite, desde el equipo local.

Desde backend ejecuta python -m app.scripts.visualizar_preprocesamiento --abrir
El HTML contiene vistas de las fotos. El CSV contiene métricas, sin imágenes ni vectores.
"""
from __future__ import annotations

import argparse
import base64
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import webbrowser
from contextlib import closing

BACKEND = Path(__file__).resolve().parents[2]
MODULO = "app.scripts.visualizar_preprocesamiento"
PLANTILLA = Path(__file__).with_name("diagnostico_v1.html")
CAMPOS = ("grupo", "archivo", "estado", "distancia", "margen", "motivo",
          "ancho", "alto", "x", "y", "lado")
META = ("fecha", "docente", "embedding", "modelo", "dimension", "umbral",
        "tamano", "media", "desv", "fraccion", "cx", "cy", "normalizar")


def referencia(ruta, docente, version):
    """Solo lectura. Mismo criterio de vigencia que en Registro_docentes.service."""
    import numpy as np
    from app.ml.embeddings import filas_invalidas

    with closing(sqlite3.connect(ruta.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        fila = db.execute("""
            SELECT e.id, e.vector FROM embeddings e JOIN docentes d ON e.docente_id=d.id
            WHERE d.activo=1 AND d.id=? AND e.modelo_version=?
            ORDER BY e.creado_en DESC, e.id DESC LIMIT 1
        """, (docente, version)).fetchone()
    if fila is None:
        raise ValueError(f"Sin registro activo del docente {docente} para {version}.")
    vector = np.asarray(json.loads(fila[1]), dtype=np.float32)
    if vector.ndim != 1 or filas_invalidas(vector[None, :]).any():
        raise ValueError("Vector de referencia inválido.")
    return fila[0], vector


def vista(rgb, limite=640, png=False):
    import cv2
    if max(rgb.shape[:2]) > limite:
        escala = limite / max(rgb.shape[:2])
        h, w = rgb.shape[:2]
        rgb = cv2.resize(rgb, (max(1, round(w*escala)), max(1, round(h*escala))),
                         interpolation=cv2.INTER_AREA)
    formato = "png" if png else "jpeg"
    ok, img = cv2.imencode("." + formato, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("No se pudo generar la vista previa.")
    return f"data:image/{formato};base64," + base64.b64encode(img).decode("ascii")


def analizar(datos, aj, extractor, ref):
    """Usa el tensor real de la API. Las vistas JPEG nunca intervienen en el cálculo."""
    import numpy as np
    from app.ml.embeddings import distancias_euclidianas, filas_invalidas, normalizar_l2
    from app.ml.preprocesamiento import decodificar, preparar_imagen, recortar_region_fija

    original = decodificar(datos, aj)
    h, w = original.shape[:2]
    recorte = recortar_region_fija(original, aj)
    # Encontrar el origen del recorte con la propia función V1, sin duplicar su redondeo.
    x = int(recortar_region_fija(np.broadcast_to(np.arange(w), (h, w)), aj)[0, 0])
    y = int(recortar_region_fija(np.broadcast_to(np.arange(h)[:, None], (h, w)), aj)[0, 0])
    tensor = preparar_imagen(datos, aj)
    v = np.asarray(extractor.embeddings(tensor[None, ...]), dtype=np.float32)
    if v.shape != (1, ref.size):
        raise RuntimeError(f"Dimensiones incompatibles entre red {v.shape} y registro {ref.shape}.")
    if filas_invalidas(v).any():
        raise ValueError("Embedding de consulta inválido.")
    if aj.normalizar_embeddings:
        v = normalizar_l2(v)
    distancia = float(distancias_euclidianas(ref[None, :], v[0])[0])
    if not np.isfinite(distancia):
        raise ValueError("Distancia no finita.")
    # Invertir la normalización solo para visualizar la entrada en RGB.
    rgb = (tensor.transpose(1, 2, 0) * aj.entrada_desv + aj.entrada_media) * 255
    rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    return dict(estado="Aceptada" if distancia <= aj.umbral_distancia else "Rechazada",
                distancia=distancia, margen=aj.umbral_distancia-distancia,
                ancho=w, alto=h, x=x, y=y, lado=recorte.shape[0],
                original=vista(original), recorte=vista(recorte, 480),
                entrada=vista(rgb, aj.entrada_tamano, png=True))


def procesar(docente):
    """Protocolo de una línea JSON por imagen. Solo se ejecuta en el contenedor."""
    import cv2
    from app.config.ajustes import get_ajustes
    from app.ml.extractor import get_extractor

    from dataclasses import replace
    aj = replace(get_ajustes(), preprocesamiento="central")
    eid, ref = referencia(BACKEND / ".local/pruebas.sqlite3", docente, aj.modelo_version)
    extractor = get_extractor()
    print(json.dumps(dict(docente=docente, embedding=eid, modelo=aj.modelo_version,
                          dimension=ref.size, umbral=aj.umbral_distancia,
                          tamano=aj.entrada_tamano, media=aj.entrada_media,
                          desv=aj.entrada_desv, fraccion=aj.recorte_lado,
                          cx=aj.recorte_cx, cy=aj.recorte_cy, normalizar=aj.normalizar_embeddings,
                          limite=aj.max_imagen_bytes)), flush=True)
    for linea in sys.stdin.buffer:
        try:
            salida = analizar(base64.b64decode(linea.strip(), validate=True), aj, extractor, ref)
        except (ValueError, cv2.error) as exc:
            salida = dict(estado="Inválida", motivo=str(exc).splitlines()[0])
        print(json.dumps(salida, allow_nan=False), flush=True)


def fotos(carpeta):
    if not carpeta.is_dir():
        return []
    return sorted((p for p in carpeta.iterdir() if p.is_file() and
                   p.suffix.lower() in {".jpg", ".jpeg", ".png"}), key=lambda p:p.name.casefold())


def recibir(proc):
    linea = proc.stdout.readline()
    if not linea:
        raise RuntimeError("El proceso terminó sin responder. Verifica el servicio pruebas y el modelo.")
    return json.loads(linea)


def consultar(grupos, docente, registro, comando):
    filas, vistas = [], {}
    with subprocess.Popen(comando + [str(docente)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        try:
            meta = recibir(proc)
            meta["fecha"] = datetime.now().astimezone().isoformat(timespec="seconds")
            limite = meta["limite"]
            altas = fotos(registro)
            meta["altas"] = len(altas)
            for p in altas:
                if p.stat().st_size <= limite:
                    vistas[hashlib.sha256(p.read_bytes()).digest()] = "registro/" + p.name
            for grupo, archivos in grupos:
                for p in archivos:
                    fila = dict(grupo=grupo, archivo=p.name)
                    if p.stat().st_size > limite:
                        fila.update(estado="Inválida", motivo=f"Supera {limite} bytes.")
                    else:
                        datos = p.read_bytes()
                        firma = hashlib.sha256(datos).digest()
                        if firma in vistas:
                            fila.update(estado="Duplicada", motivo="Copia exacta de " + vistas[firma])
                        else:
                            vistas[firma] = grupo + "/" + p.name
                            proc.stdin.write(base64.b64encode(datos) + b"\n")
                            proc.stdin.flush()
                            fila.update(recibir(proc))
                    filas.append(fila)
                    valor = f"{fila['distancia']:.6f}" if "distancia" in fila else fila["motivo"]
                    print(f"{grupo}/{p.name}  {fila['estado']}  {valor}", flush=True)
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Falló el análisis dentro de Docker.")
    return meta, filas


def celda(v):
    if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + v
    return v


def guardar(destino, meta, filas):
    contenido = json.dumps(dict(meta=meta, filas=filas), ensure_ascii=True,
                           allow_nan=False).replace("<", r"\u003c")
    html = PLANTILLA.read_text(encoding="utf-8").replace("__DATOS_V1__", contenido)
    destino.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (destino / "distancias.csv").open("x", encoding="utf-8-sig", newline="") as archivo:
        writer = csv.writer(archivo)
        writer.writerow(CAMPOS + META)
        for fila in filas:
            writer.writerow([celda(fila.get(c, "")) for c in CAMPOS] + [celda(meta[c]) for c in META])
    informe = destino / "diagnostico.html"
    informe.write_text(html, encoding="utf-8")
    return informe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparar", action="store_true", help="Recalcular V1 y V2 con las mismas fotos de registro.")
    parser.add_argument("--registro", type=Path, default=Path("pruebas/registro"))
    parser.add_argument("--docente", type=int, default=1)
    parser.add_argument("--carpeta", type=Path, action="append",
                        help="Relativa a backend. Se puede repetir. Por defecto, pruebas/consulta, yo y otra.")
    parser.add_argument("--abrir", action="store_true", help="Abrir el informe en el navegador local.")
    parser.add_argument("--salida", type=Path, help="Directorio donde crear una subcarpeta por ejecución.")
    parser.add_argument("--procesar", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.procesar:
        return procesar(args.docente)
    rutas = args.carpeta or [Path("pruebas") / n for n in ("consulta", "yo", "otra")]
    grupos = []
    for ruta in rutas:
        archivos = fotos(BACKEND / ruta)
        if archivos:
            grupos.append((ruta.name, archivos))
        else:
            print(f"Sin imágenes en {ruta}.")
    if not grupos:
        parser.error("No hay capturas JPG, JPEG o PNG para revisar.")
    compose = BACKEND.parent / "docker-compose.dev.yml"
    if not compose.is_file():
        parser.error(f"No se encontró {compose}")
    comando = ["docker", "compose", "-f", str(compose), "exec", "-T", "pruebas",
               "python", "-u", "-m"]
    if args.comparar:
        from app.scripts import comparar_preprocesamientos as comparador
        modo = "V1-V2"
        meta, filas = comparador.consultar(grupos, args.docente, BACKEND / args.registro,
                                          comando + [comparador.MODULO])
        escribir = comparador.guardar
    else:
        modo = "V1"
        meta, filas = consultar(grupos, args.docente, BACKEND / args.registro,
                                comando + [MODULO, "--procesar", "--docente"])
        escribir = guardar
    base = args.salida or Path(os.getenv("LOCALAPPDATA") or Path.home() / ".local/share") / "AsistenciaDocente"
    destino = base.resolve() / f"{modo}-docente-{args.docente}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    informe = escribir(destino, meta, filas)
    print(f"\nHTML privado con vistas de fotos: {informe}\nCSV sin fotos: {destino / 'distancias.csv'}")
    if args.abrir:
        webbrowser.open(informe.as_uri())


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        raise SystemExit(f"Error de diagnóstico: {exc}") from exc
