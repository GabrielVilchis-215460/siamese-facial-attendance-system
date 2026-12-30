"""Diagnóstico V1 con datos sintéticos, sin fotos privadas ni pesos entrenados."""
import base64
import csv
import sqlite3

import cv2
import numpy as np
import pytest

from app.config.ajustes import Ajustes
from app.ml.preprocesamiento import ImagenInvalida, preparar_imagen
from app.scripts import visualizar_preprocesamiento as vis
from .helpers import ExtractorFalso, png


def test_recorte_y_tensor_coinciden_con_la_api():
    aj = Ajustes()
    img = np.random.default_rng(42).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    datos = cv2.imencode(".png", img)[1].tobytes()
    fila = vis.analizar(datos, aj, ExtractorFalso(), np.array([1, 0, 0], np.float32))
    assert (fila["x"], fila["y"], fila["lado"]) == (128, 48, 384)
    entrada = base64.b64decode(fila["entrada"].split(",")[1])
    bgr = cv2.imdecode(np.frombuffer(entrada, np.uint8), cv2.IMREAD_COLOR)
    x = preparar_imagen(datos, aj)
    rgb = np.rint((x.transpose(1, 2, 0) * 0.5 + 0.5) * 255).astype(np.uint8)
    assert np.array_equal(bgr[:, :, ::-1], rgb)


def test_acepta_en_igualdad_y_rechaza_fuera_del_umbral(ajustes):
    ref = np.array([1, 0, 0], np.float32)
    igualdad = Ajustes(entrada_media=0, entrada_desv=1, umbral_distancia=0)
    exacta = vis.analizar(png((255, 0, 0)), igualdad, ExtractorFalso(), ref)
    assert exacta["margen"] == 0 and exacta["estado"] == "Aceptada"
    fuera = vis.analizar(png((0, 255, 0)), ajustes, ExtractorFalso(), ref)
    assert fuera["estado"] == "Rechazada" and fuera["margen"] < 0
    with pytest.raises(ImagenInvalida):
        vis.analizar(png((200, 50, 50), 80), ajustes, ExtractorFalso(), ref)


def test_lectura_respeta_version_actividad_y_orden(tmp_path):
    ruta = tmp_path / "base de prueba.sqlite3"
    with pytest.raises(sqlite3.OperationalError):
        vis.referencia(ruta, 1, "v1")
    assert not ruta.exists()
    db = sqlite3.connect(ruta)
    db.executescript("""
        CREATE TABLE docentes(id INTEGER, activo INTEGER);
        INSERT INTO docentes VALUES (1,1), (2,0);
        CREATE TABLE embeddings(id INTEGER, docente_id INTEGER, modelo_version TEXT,
                                creado_en INTEGER, vector TEXT);
        INSERT INTO embeddings VALUES (1,1,'v1',1,'[1,0]'),(2,1,'v1',1,'[0,1]'),
                                     (3,1,'v2',2,'[1,0]'),(4,2,'v1',2,'[1,0]');
    """)
    db.close()
    antes = ruta.read_bytes()
    eid, vector = vis.referencia(ruta, 1, "v1")
    assert eid == 2 and vector.tolist() == [0, 1]
    with pytest.raises(ValueError, match="Sin registro"):
        vis.referencia(ruta, 2, "v1")
    assert ruta.read_bytes() == antes


def test_csv_omite_imagenes_y_html_escapa_nombres(tmp_path):
    meta = dict.fromkeys(vis.META, 1)
    fila = dict(archivo="=2+2</script>.jpg", grupo="yo", estado="Inválida", original="datos_de_prueba")
    pagina = vis.guardar(tmp_path / "salida", meta, [fila])
    assert fila["archivo"] not in pagina.read_text(encoding="utf-8")
    with pagina.with_name("distancias.csv").open(encoding="utf-8-sig") as f:
        dato = next(csv.DictReader(f))
    assert dato["archivo"].startswith("'=") and "original" not in dato
