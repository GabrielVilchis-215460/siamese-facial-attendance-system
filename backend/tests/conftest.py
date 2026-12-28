"""Pruebas con PostgreSQL ni PyTorch y un extractor falso."""
from __future__ import annotations
import cv2, pytest
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import JSON, create_engine, event
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from app.api.v1.Asistencia.router import router as router_asistencias
from app.api.v1.Registro_docentes.router import get_extractor_dep, router
from app.config.ajustes import Ajustes, get_ajustes
from app.config.database import get_db
from app.models import Embedding
from app.config.base import Base

# ARRAY(Float) es de PostgreSQL: en SQLite se usa JSON solo dentro de las pruebas.
Embedding.__table__.c.vector.type = JSON()

class ExtractorFalso:
    """Embedding = color medio de la captura, normalizado (3 dimensiones)."""
    def embeddings(self, lote: np.ndarray) -> np.ndarray:
        # lote: (N, 3, H, W) en [0, 1]; se usa el color medio como "rostro"
        v = lote.mean(axis=(2, 3))
        return v.astype(np.float32)

def png(color: tuple[int, int, int], lado: int = 300) -> bytes:
    img = np.full((lado, lado, 3), color[::-1], np.uint8)  # color dado en RGB; OpenCV guarda BGR
    return cv2.imencode(".png", img)[1].tobytes()

@pytest.fixture
def ajustes() -> Ajustes:
    return Ajustes(entrada_tamano=32, imagenes_registro=10, umbral_distancia=0.3, entrada_media=0.0, entrada_desv=1.0)

@pytest.fixture
def engine():
    eng = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})

    @event.listens_for(eng, "connect")
    def _fk(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(eng)
    return eng

@pytest.fixture
def client(engine, ajustes):
    app = FastAPI()
    app.include_router(router)
    app.include_router(router_asistencias)

    def _db():
        with Session(engine, expire_on_commit=False) as s:
            yield s

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_extractor_dep] = lambda: ExtractorFalso()
    app.dependency_overrides[get_ajustes] = lambda: ajustes
    return TestClient(app)

@pytest.fixture
def db(engine):
    with Session(engine, expire_on_commit=False) as s:
        yield s

def capturas(n: int = 10, base=(200, 120, 90), extra=()):
    """n capturas de la 'misma persona' (variaciones pequeñas) + capturas extra."""
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        c = tuple(int(np.clip(b + rng.integers(-6, 7), 0, 255)) for b in base)
        out.append(png(c))
    out.extend(extra)
    return out

def alta(client, imagenes, **campos):
    datos = {"numero_empleado": "E001", "nombre": "Ana", "apellido": "Pérez", "correo": "ana@uni.mx"}
    datos.update(campos)
    return client.post("/docentes", data=datos,
                       files=[("imagenes", (f"{i}.png", b, "image/png")) for i, b in enumerate(imagenes)])