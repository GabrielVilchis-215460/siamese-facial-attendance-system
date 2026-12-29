"""Motores para desarrollo y pytest. Comparten los modelos, nunca leen DATABASE_URL."""
from pathlib import Path
from sqlalchemy import Engine, URL, create_engine, event
from sqlalchemy.pool import StaticPool
from app.config.base import Base
from app import models  # noqa: F401  Registra todas las tablas en Base.metadata.

def crear_sqlite(archivo: Path | None = None) -> Engine:
    """Sin archivo, crea una base nueva por prueba, compartida con el hilo de FastAPI."""
    opciones = {"check_same_thread": False}
    if archivo is None:
        motor = create_engine("sqlite://", poolclass=StaticPool, connect_args=opciones)
    else:
        archivo.parent.mkdir(parents=True, exist_ok=True)
        url = URL.create("sqlite", database=str(archivo.resolve()))
        motor = create_engine(url, connect_args=opciones)

    @event.listens_for(motor, "connect")
    def activar_fk(conexion, _):
        conexion.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(motor)
    return motor
