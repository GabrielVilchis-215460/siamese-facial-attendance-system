import numpy as np
from sqlalchemy import func, select
from app.models import Docente, Embedding
from app.api.v1.Registro_docentes.service import embedding_vigente, embeddings_vigentes
from .helpers import alta, capturas, png

def test_alta_guarda_docente_y_embedding_promedio_normalizado(client, db, ajustes):
    r = alta(client, capturas())
    assert r.status_code == 201, r.text
    cuerpo = r.json()
    assert cuerpo["rostro_registrado"] is True and cuerpo["activo"] is True
    emb = embedding_vigente(db, cuerpo["id"], ajustes)
    assert emb.modelo_version == "siamesa-v1" and len(emb.vector) == 3
    assert abs(np.linalg.norm(emb.vector) - 1.0) < 1e-5  # L2-normalizado
    # El promedio apunta al color base (200, 120, 90), normalizado
    base = np.array([200, 120, 90], float)
    assert np.allclose(emb.vector, base / np.linalg.norm(base), atol=0.02)

def test_cantidad_incorrecta_de_imagenes(client, db):
    r = alta(client, capturas(9))
    assert r.status_code == 422 and "exactamente 10" in r.json()["detail"]
    assert db.scalar(select(func.count()).select_from(Docente)) == 0

def test_imagen_corrupta_indica_cual(client, db):
    r = alta(client, capturas(9, extra=[b"esto no es una imagen"]))
    assert r.status_code == 422
    assert r.json()["detail"]["imagenes"] == {"10": "no es una imagen válida (usa JPEG o PNG)"}
    assert db.scalar(select(func.count()).select_from(Docente)) == 0  # nada a medias

def test_capturas_de_otra_persona_se_rechazan_y_no_se_guarda_nada(client, db):
    r = alta(client, capturas(9, extra=[png((20, 40, 230))]))  # color muy distinto
    assert r.status_code == 422
    assert 10 in r.json()["detail"]["imagenes"]
    assert db.scalar(select(func.count()).select_from(Docente)) == 0
    assert db.scalar(select(func.count()).select_from(Embedding)) == 0

def test_duplicados_409_sin_tocar_la_base(client, db):
    assert alta(client, capturas()).status_code == 201
    r = alta(client, capturas(), nombre="Otra")
    assert r.status_code == 409 and "número de empleado" in r.json()["detail"] and "correo" in r.json()["detail"]
    r = alta(client, capturas(), numero_empleado="E002")
    assert r.status_code == 409 and r.json()["detail"].endswith("correo")
    assert db.scalar(select(func.count()).select_from(Docente)) == 1

def test_correo_invalido(client):
    assert alta(client, capturas(), correo="no-es-correo").status_code == 422

def test_imagen_demasiado_pequena(client):
    r = alta(client, capturas(9, extra=[png((200, 120, 90), lado=50)]))
    assert r.status_code == 422 and "muy pequeña" in r.json()["detail"]["imagenes"]["10"]

def test_listado_y_detalle(client):
    alta(client, capturas())
    assert len(client.get("/api/v1/docentes").json()) == 1
    assert client.get("/api/v1/docentes?activo=false").json() == []
    assert client.get("/api/v1/docentes/1").json()["numero_empleado"] == "E001"
    assert client.get("/api/v1/docentes/99").status_code == 404

def test_recaptura_agrega_embedding_nuevo_y_ese_es_el_vigente(client, db, ajustes):
    alta(client, capturas())
    viejo = embedding_vigente(db, 1, ajustes).vector
    r = client.put("/api/v1/docentes/1/rostro", files=[
        ("imagenes", (f"{i}.png", b, "image/png")) for i, b in enumerate(capturas(base=(60, 180, 120)))])
    assert r.status_code == 200 and r.json()["dimension"] == 3
    assert db.scalar(select(func.count()).select_from(Embedding)) == 2  # historial conservado
    nuevo = embedding_vigente(db, 1, ajustes).vector
    assert not np.allclose(viejo, nuevo, atol=0.05)

def test_recaptura_docente_deshabilitado_o_inexistente(client, db):
    alta(client, capturas())
    d = db.get(Docente, 1)
    from datetime import datetime, timezone
    d.deshabilitar(datetime.now(timezone.utc)); db.commit()
    files = [("imagenes", (f"{i}.png", b, "image/png")) for i, b in enumerate(capturas())]
    assert client.put("/api/v1/docentes/1/rostro", files=files).status_code == 409
    assert client.put("/api/v1/docentes/77/rostro", files=files).status_code == 404

def test_embeddings_vigentes_solo_de_docentes_activos(client, db, ajustes):
    alta(client, capturas())
    alta(client, capturas(base=(60, 180, 120)), numero_empleado="E002", correo="b@uni.mx")
    assert set(embeddings_vigentes(db, ajustes)) == {1, 2}
    from datetime import datetime, timezone
    db.get(Docente, 2).deshabilitar(datetime.now(timezone.utc)); db.commit()
    assert set(embeddings_vigentes(db, ajustes)) == {1}

def test_umbral_desde_archivo_y_version_desde_nombre_del_modelo(tmp_path, monkeypatch):
    from app.config.ajustes import get_ajustes, leer_umbral

    (tmp_path / "a.txt").write_text("0.6123\n")
    (tmp_path / "b.json").write_text('{"threshold": 0.55, "otro": 1}')
    (tmp_path / "c.json").write_text("0.7")
    (tmp_path / "d.json").write_text('{"x": 1}')
    assert leer_umbral(str(tmp_path / "a.txt")) == 0.6123
    assert leer_umbral(str(tmp_path / "b.json")) == 0.55
    assert leer_umbral(str(tmp_path / "c.json")) == 0.7
    try:
        leer_umbral(str(tmp_path / "d.json"))
        assert False
    except ValueError as e:
        assert "umbral" in str(e)

    monkeypatch.setenv("MODELO_PATH", "/app/ai/modelo_siamesa-v1.pt")
    monkeypatch.setenv("UMBRAL_PATH", str(tmp_path / "b.json"))
    monkeypatch.setenv("UMBRAL_DISTANCIA", "0.99")  
    monkeypatch.delenv("MODELO_VERSION", raising=False)
    get_ajustes.cache_clear()
    aj = get_ajustes()
    assert aj.modelo_version == "modelo_siamesa-v1" and aj.umbral_distancia == 0.55
    monkeypatch.delenv("UMBRAL_PATH")
    get_ajustes.cache_clear()
    assert get_ajustes().umbral_distancia == 0.99
    get_ajustes.cache_clear()

def test_campos_en_blanco_no_crean_docentes(client, db):
    for clave in ("nombre", "apellido", "numero_empleado"):
        assert alta(client, capturas(), **{clave: "   "}).status_code == 422
    assert db.scalar(select(func.count()).select_from(Docente)) == 0

def test_embedding_nulo_o_no_finito_no_se_guarda(client, db, monkeypatch):
    from .helpers import ExtractorFalso

    for valor in (0.0, np.nan, np.inf):
        monkeypatch.setattr(ExtractorFalso, "embeddings", lambda self, lote: np.full((len(lote), 3), valor))
        respuesta = alta(client, capturas())
        assert respuesta.status_code == 422
        assert len(respuesta.json()["detail"]["imagenes"]) == 10
    assert db.scalar(select(func.count()).select_from(Docente)) == 0
    assert db.scalar(select(func.count()).select_from(Embedding)) == 0