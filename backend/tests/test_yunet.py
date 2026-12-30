"""Regresión del recorte V1, aislamiento de V2 y diagnóstico sin escrituras."""
from dataclasses import replace
import numpy as np
import pytest
from app.api.v1.Registro_docentes.service import embeddings_vigentes
from app.config.ajustes import get_ajustes
from app.ml import detector
from app.models import Docente, Embedding, Asistencia
from app.scripts.comparar_preprocesamientos import calcular_referencia, comparar_foto, guardar
from .helpers import ExtractorFalso, alta, capturas, png

def cara():
    return np.array([100, 100, 80, 100] + [0]*10 + [0.91])

@pytest.fixture
def v2(ajustes, client):
    config = replace(ajustes, preprocesamiento="yunet")
    client.app.dependency_overrides[get_ajustes] = lambda: config
    return config

@pytest.mark.parametrize("cambio", [dict(preprocesamiento="otro"), dict(yunet_margen=-.1),
                                     dict(yunet_margen=float("nan")), dict(yunet_margen=1.1)])
def test_config_invalida(ajustes, cambio):
    with pytest.raises(ValueError):
        replace(ajustes, **cambio)

def test_separar_versiones(ajustes, v2, client):
    assert ajustes.version_embedding == ajustes.modelo_version
    assert len(v2.version_embedding) <= 40
    assert len({ajustes.version_embedding, v2.version_embedding,
                replace(v2, yunet_margen=.1).version_embedding,
                replace(v2, modelo_version="otra").version_embedding}) == 4
    assert client.get("/api/entorno").json()["version_embedding"] == v2.version_embedding

def test_detector_real_sin_rostro():
    with pytest.raises(detector.RostrosInvalidos) as error:
        detector.localizar(np.zeros((512, 400, 3), np.uint8), .2)
    assert error.value.cantidad == 0

def test_geometria_y_color(monkeypatch):
    def detectar(img):
        assert img.shape == (320, 320, 3)
        assert not img[39].any()
        assert img[40, 1].tolist() == [30, 20, 10]
        return [cara()]
    monkeypatch.setattr(detector, "_detectar", detectar)
    caja = detector.localizar(np.full((480, 640, 3), (10, 20, 30), np.uint8), .2)
    assert (caja["x"], caja["y"], caja["lado"]) == (140, 80, 280)

@pytest.mark.parametrize("n", [0, 2])
def test_rechazar_capturas_sin_escrituras(client, db, v2, monkeypatch, n):
    monkeypatch.setattr(detector, "_detectar", lambda img: [cara()]*n)
    r = alta(client, capturas())
    assert r.status_code == 422
    assert db.query(Docente).count() == db.query(Embedding).count() == 0
    r = client.post("/api/v1/asistencias", files={"imagen": ("c.png", capturas(1)[0])})
    assert r.status_code == 422 and r.json()["detail"]["codigo"] == "imagen_invalida"
    assert db.query(Asistencia).count() == 0

def test_error_onnx(client, v2, monkeypatch, tmp_path):
    detector._cargar.cache_clear()
    monkeypatch.setattr(detector, "RUTA", tmp_path / "ausente.onnx")
    assert alta(client, capturas()).status_code == 503
    detector.RUTA.write_bytes(b"incorrecto")
    assert alta(client, capturas()).status_code == 503

def test_recaptura_aislada(client, db, ajustes, monkeypatch):
    fotos = capturas()
    assert alta(client, fotos).status_code == 201
    previo = embeddings_vigentes(db, ajustes)
    v2 = replace(ajustes, preprocesamiento="yunet")
    client.app.dependency_overrides[get_ajustes] = lambda: v2
    assert not embeddings_vigentes(db, v2)
    assert not client.get("/api/v1/docentes/1").json()["rostro_registrado"]
    monkeypatch.setattr(detector, "_detectar", lambda img: [cara()])
    r = client.put("/api/v1/docentes/1/rostro",
                   files=[("imagenes", (f"{i}.png", b)) for i, b in enumerate(fotos)])
    assert r.status_code == 200 and embeddings_vigentes(db, v2)
    assert db.query(Embedding).count() == 2 and embeddings_vigentes(db, ajustes) == previo

def test_diagnostico_aislado(ajustes, v2, db, monkeypatch, tmp_path):
    imagenes = [(str(i), datos) for i, datos in enumerate(capturas())]
    red = ExtractorFalso()
    monkeypatch.setattr(detector, "_detectar", lambda img: [cara()])
    referencias = {}
    for k, config in (("v1", ajustes), ("v2", v2)):
        ref, error = calcular_referencia(imagenes, config, red)
        assert not error and ref is not None
        referencias[k] = (config, ref)
    fila = comparar_foto(png((200,120,90)), referencias, red)
    assert fila["delta"] == pytest.approx(0, abs=1e-5)
    fila.update(grupo="consulta", archivo="=2+2</script>.png")
    destino = tmp_path / "reporte"
    html = guardar(destino, {"docente":1}, [fila]).read_text()
    assert "__DATOS_V2__" not in html and fila["archivo"] not in html
    csv = (destino / "distancias.csv").read_text(encoding="utf-8-sig")
    assert "data:image" not in csv and "'=2+2" in csv
    assert db.query(Embedding).count() == 0

def test_diagnostico_alta_fallida(ajustes, v2, monkeypatch):
    imagenes = [(str(i), datos) for i, datos in enumerate(capturas())]
    red = ExtractorFalso()
    monkeypatch.setattr(detector, "_detectar", lambda img: [])
    ref, error = calcular_referencia(imagenes, v2, red)
    assert ref is None and "ningún rostro" in error
    r1, _ = calcular_referencia(imagenes, ajustes, red)
    versiones = {"v1": (ajustes,r1), "v2": (v2,ref)}
    assert comparar_foto(imagenes[0][1], versiones, red)["v2"]["estado"] == "Sin rostro"
    monkeypatch.setattr(detector, "_detectar", lambda img: [cara()])
    fila = comparar_foto(imagenes[0][1], versiones, red)
    assert "delta" not in fila and "distancia" in fila["v1"]
    assert fila["v2"]["estado"] == "Sin referencia"