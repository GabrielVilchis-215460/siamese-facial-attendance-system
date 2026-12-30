"""Comparación pareada V1 y V2 sin modificar el alta ni marcar asistencias."""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from app.scripts import visualizar_preprocesamiento as vis

MODULO = "app.scripts.comparar_preprocesamientos"
CAMPOS = ("estado", "distancia", "margen", "motivo", "x", "y", "lado", "rostros", "confianza")


def calcular_referencia(imagenes, aj, extractor):
    """Usa el mismo cálculo y las mismas validaciones del alta, sin abrir una sesión."""
    import numpy as np
    from app.api.v1.Registro_docentes.service import (
        CapturasInconsistentes, ImagenesInvalidas, extraer_embedding_promedio,
    )

    if len(imagenes) != aj.imagenes_registro:
        raise ValueError(f"Se necesitan {aj.imagenes_registro} fotos de registro.")
    try:
        resultado = extraer_embedding_promedio([b for _, b in imagenes], extractor, aj)
    except ImagenesInvalidas as exc:
        fallas = [f"{imagenes[i-1][0]} ({error})" for i, error in exc.problemas.items()]
        return None, "Faltan capturas de alta válidas: " + ", ".join(fallas)
    except CapturasInconsistentes as exc:
        return None, "Alta inconsistente: " + ", ".join(imagenes[i-1][0] for i in exc.indices)
    return np.asarray(resultado.vector, dtype=np.float32), ""


def comparar_foto(datos, versiones, extractor):
    import numpy as np
    from app.ml.detector import ImagenInvalida, RostrosInvalidos
    from app.ml.embeddings import distancias_euclidianas, filas_invalidas, normalizar_l2
    from app.ml.preprocesamiento import decodificar, preparar_rgb

    try:
        original = decodificar(datos, versiones["v1"][0])
    except ImagenInvalida as exc:
        return omitida("Inválida", str(exc))
    h, w = original.shape[:2]
    fila = dict(ancho=w, alto=h, original=vis.vista(original))
    for clave, (aj, ref) in versiones.items():
        try:
            caja, recorte, tensor = preparar_rgb(original, aj)
            rgb = (tensor.transpose(1, 2, 0) * aj.entrada_desv + aj.entrada_media) * 255
            entrada = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
            parte = dict(**caja, entrada=vis.vista(entrada, aj.entrada_tamano, png=True),
                         recorte=vis.vista(recorte, 480))
            if ref is None:
                fila[clave] = dict(**parte, estado="Sin referencia", motivo="Revisa las imágenes del alta.")
                continue
            v = np.asarray(extractor.embeddings(tensor[None, ...]), dtype=np.float32)
            if v.shape != (1, ref.size):
                raise RuntimeError("La dimensión de la red es incompatible con la referencia.")
            if filas_invalidas(v).any():
                raise ImagenInvalida("Embedding no válido.")
            if aj.normalizar_embeddings:
                v = normalizar_l2(v)
            d = float(distancias_euclidianas(ref[None, :], v[0])[0])
            if not np.isfinite(d):
                raise ImagenInvalida("Distancia no finita.")
            fila[clave] = dict(**parte, distancia=d, margen=aj.umbral_distancia-d,
                               estado="Aceptada" if d <= aj.umbral_distancia else "Rechazada")
        except RostrosInvalidos as exc:
            fila[clave] = dict(estado="Sin rostro" if exc.cantidad == 0 else "Varios rostros",
                               motivo=str(exc), rostros=exc.cantidad)
        except ImagenInvalida as exc:
            fila[clave] = dict(estado="Inválida", motivo=str(exc))
    if all("distancia" in fila[c] for c in ("v1", "v2")):
        fila["delta"] = fila["v2"]["distancia"] - fila["v1"]["distancia"]
    return fila


def omitida(estado, motivo):
    return {c: dict(estado=estado, motivo=motivo) for c in ("v1", "v2")}


def emitir(obj):
    print(json.dumps(obj, allow_nan=False), flush=True)


def ejecutar_motor(docente):
    import numpy as np
    from app.config.ajustes import get_ajustes
    from app.ml.detector import CONFIANZA, TAMANO
    from app.ml.extractor import get_extractor

    aj = get_ajustes()
    v1, v2 = (replace(aj, preprocesamiento=modo) for modo in ("central", "yunet"))
    id_ref, sqlite = vis.referencia(vis.BACKEND / ".local/pruebas.sqlite3", docente, v1.version_embedding)
    emitir(dict(limite=aj.max_imagen_bytes, n=aj.imagenes_registro))
    imagenes = []
    for _ in range(aj.imagenes_registro):
        linea = sys.stdin.buffer.readline()
        if not linea:
            return
        nombre, b64 = json.loads(linea)
        imagenes.append((nombre, base64.b64decode(b64, validate=True)))
    extractor = get_extractor()
    r1, falla1 = calcular_referencia(imagenes, v1, extractor)
    r2, falla2 = calcular_referencia(imagenes, v2, extractor)
    avisos = [f"{k} · {mensaje}" for k, mensaje in [("V1", falla1), ("V2", falla2)] if mensaje]
    if r1 is not None and (r1.shape != sqlite.shape or not np.allclose(r1, sqlite, atol=1e-5)):
        avisos.append("La referencia central recalculada difiere de SQLite. Verifica docente, fotos y pesos antes de comparar con tus pruebas anteriores.")
    emitir(dict(docente=docente, embedding_control=id_ref, modelo=aj.modelo_version,
                version_v2=v2.version_embedding, umbral=aj.umbral_distancia, n=len(imagenes),
                fraccion=aj.recorte_lado, margen_yunet=aj.yunet_margen, tamano=aj.entrada_tamano,
                confianza_minima=CONFIANZA, detector_px=TAMANO, avisos=avisos))
    versiones = {"v1": (v1, r1), "v2": (v2, r2)}
    for linea in sys.stdin.buffer:
        emitir(comparar_foto(base64.b64decode(linea.strip(), validate=True), versiones, extractor))


def enviar(proc, datos):
    proc.stdin.write(datos + b"\n")
    proc.stdin.flush()


def consultar(grupos, docente, registro, comando):
    filas, vistas = [], {}
    with subprocess.Popen(comando + [str(docente)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        try:
            info = vis.recibir(proc)
            altas = vis.fotos(registro)
            if len(altas) != info["n"]:
                raise ValueError(f"Se necesitan {info['n']} fotos originales distintas en {registro}. Hay {len(altas)}.")
            for p in altas:
                if p.stat().st_size > info["limite"]:
                    raise ValueError(f"{p.name} excede el límite de bytes del alta.")
                datos = p.read_bytes()
                firma = hashlib.sha256(datos).digest()
                if firma in vistas:
                    raise ValueError(f"Foto repetida en el alta: {p.name}. Usa las originales.")
                vistas[firma] = "registro/" + p.name
                enviar(proc, json.dumps([p.name, base64.b64encode(datos).decode("ascii")]).encode("ascii"))
            meta = vis.recibir(proc)
            meta["fecha"] = datetime.now().astimezone().isoformat(timespec="seconds")
            for aviso in meta["avisos"]:
                print("AVISO:", aviso)
            for grupo, archivos in grupos:
                for p in archivos:
                    if p.stat().st_size > info["limite"]:
                        fila = omitida("Inválida", f"Supera {info['limite']} bytes.")
                    else:
                        datos = p.read_bytes()
                        firma = hashlib.sha256(datos).digest()
                        if firma in vistas:
                            fila = omitida("Duplicada", "Copia exacta de " + vistas[firma])
                        else:
                            vistas[firma] = grupo + "/" + p.name
                            enviar(proc, base64.b64encode(datos))
                            fila = vis.recibir(proc)
                    fila.update(grupo=grupo, archivo=p.name)
                    filas.append(fila)
                    print(f"{grupo}/{p.name}", *(f"{c.upper()} {resumen(fila[c])}" for c in ("v1","v2")), sep=" | ")
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("No se pudo completar el diagnóstico.")
    return meta, filas


def resumen(parte):
    valor = f"{parte['distancia']:.6f} " if "distancia" in parte else ""
    return valor + parte["estado"]


def guardar(destino, meta, filas):
    datos = json.dumps(dict(meta=meta, filas=filas), ensure_ascii=True,
                       allow_nan=False).replace("<", r"\u003c")
    html = Path(__file__).with_name("diagnostico_v2.html").read_text(encoding="utf-8")
    destino.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (destino / "distancias.csv").open("x", encoding="utf-8-sig", newline="") as archivo:
        writer = csv.writer(archivo)
        principales = ["grupo", "archivo", "ancho", "alto", "delta"]
        pares = [(k, c) for k in ("v1", "v2") for c in CAMPOS]
        writer.writerow(principales + [f"{k}_{c}" for k,c in pares] + list(meta))
        for f in filas:
            valores = [f.get(c, "") for c in principales] + [f[k].get(c, "") for k,c in pares]
            writer.writerow([vis.celda(v) for v in valores + list(meta.values())])
    informe = destino / "diagnostico.html"
    informe.write_text(html.replace("__DATOS_V2__", datos), encoding="utf-8")
    return informe


if __name__ == "__main__":
    # Cerrar el canal también cuando el usuario cancela antes de enviar todas las fotos.
    try:
        ejecutar_motor(int(sys.argv[1]))
    except (RuntimeError, OSError, ValueError, vis.sqlite3.Error) as exc:
        raise SystemExit(f"Comparación interrumpida: {exc}") from exc
