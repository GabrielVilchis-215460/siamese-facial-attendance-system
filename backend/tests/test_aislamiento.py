"""Los commits de pruebas no deben acabar en PostgreSQL ni pasar de una prueba a otra."""
import os, pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.dialects import postgresql, sqlite

from app.api.v1.Registro_docentes.router import get_extractor_dep
from app.config.ajustes import get_ajustes
from app.config.database import get_db, get_engine
from app.dev.main import crear_app_sqlite
from app.main import app as produccion
from app.models import Embedding
from .helpers import ExtractorFalso, alta, capturas

def test_sin_conexion_implicita_a_postgres(engine):
    assert "DATABASE_URL" not in os.environ
    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        get_engine()
    assert get_db not in produccion.dependency_overrides
    assert engine.dialect.name == "sqlite"
    with engine.connect() as con:
        assert con.scalar(text("PRAGMA foreign_keys")) == 1
        assert con.exec_driver_sql("PRAGMA database_list").first()[2] == ""

def test_cada_aplicacion_en_memoria_empieza_vacia(client, ajustes):
    assert alta(client, capturas()).status_code == 201
    otra = crear_app_sqlite()
    otra.dependency_overrides[get_ajustes] = lambda: ajustes
    with TestClient(otra) as nuevo:
        assert nuevo.get("/api/v1/docentes").json() == []
    assert len(client.get("/api/v1/docentes").json()) == 1

def test_sqlite_manual_ignora_database_url_y_persiste(tmp_path, monkeypatch, ajustes):
    archivo = tmp_path / "dev.sqlite3"
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://invalido.invalid/ignorar")
    for vez in range(2):
        api = crear_app_sqlite(archivo)
        api.dependency_overrides[get_extractor_dep] = lambda: ExtractorFalso()
        api.dependency_overrides[get_ajustes] = lambda: ajustes
        with TestClient(api) as cliente:
            assert cliente.get("/api/entorno").json()["almacenamiento"] == "archivo"
            if vez == 0:
                assert alta(cliente, capturas()).status_code == 201
            listado = cliente.get("/api/v1/docentes").json()
            assert len(listado) == 1 and listado[0]["rostro_registrado"]
    assert get_engine.cache_info().misses == 0

def test_vector_conserva_tipo_postgres():
    tipo = Embedding.__table__.c.vector.type
    assert tipo.compile(dialect=sqlite.dialect()) == "JSON"
    assert tipo.compile(dialect=postgresql.dialect()) == "FLOAT[]"