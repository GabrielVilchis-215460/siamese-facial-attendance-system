import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session
from app.api.v1.Registro_docentes.router import get_extractor_dep
from app.config.ajustes import Ajustes, get_ajustes
from app.config.database import get_engine
from app.dev.main import crear_app_sqlite
from app.ml.extractor import get_extractor
from .helpers import ExtractorFalso

def pytest_configure(config):
    # Incluso durante la colección, una ruta sin override debe fallar antes de conectar.
    entorno = pytest.MonkeyPatch()
    entorno.delenv("DATABASE_URL", raising=False)
    get_engine.cache_clear()
    config.add_cleanup(entorno.undo)

@pytest.fixture(autouse=True)
def aislar_entorno(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    get_engine.cache_clear()
    get_ajustes.cache_clear()
    get_extractor.cache_clear()
    yield
    get_engine.cache_clear()
    get_ajustes.cache_clear()
    get_extractor.cache_clear()

@pytest.fixture
def ajustes() -> Ajustes:
    return Ajustes(entrada_tamano=32, imagenes_registro=10, umbral_distancia=0.3,
                   entrada_media=0.0, entrada_desv=1.0)

@pytest.fixture
def client(ajustes):
    app = crear_app_sqlite()
    app.dependency_overrides[get_extractor_dep] = lambda: ExtractorFalso()
    app.dependency_overrides[get_ajustes] = lambda: ajustes
    with TestClient(app) as cliente:
        yield cliente

@pytest.fixture
def engine(client):
    return client.app.state.motor_sqlite

@pytest.fixture
def db(engine):
    with Session(engine, expire_on_commit=False) as sesion:
        yield sesion