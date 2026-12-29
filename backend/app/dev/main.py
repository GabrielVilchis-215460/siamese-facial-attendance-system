"""API local con SQLite. Desde backend: uvicorn app.dev.main:app --port 8001"""
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from sqlalchemy.orm import Session
from app.config.database import get_db
from app.dev.base import crear_sqlite
from app.main import crear_app

ARCHIVO_DEV = Path(__file__).resolve().parents[2] / ".local" / "pruebas.sqlite3"

def crear_app_sqlite(archivo: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(api: FastAPI):
        motor = crear_sqlite(archivo)
        api.state.motor_sqlite = motor
        try:
            yield
        finally:
            motor.dispose()

    api = crear_app(lifespan=lifespan)
    api.title = "PRUEBAS SQLite · Asistencia docente"

    def sesion_sqlite() -> Iterator[Session]:
        with Session(api.state.motor_sqlite, expire_on_commit=False) as sesion:
            yield sesion

    api.dependency_overrides[get_db] = sesion_sqlite

    @api.get("/api/entorno")
    def entorno():
        return {"entorno": "pruebas", "base": "sqlite",
                "almacenamiento": "memoria" if archivo is None else "archivo"}

    return api

app = crear_app_sqlite(ARCHIVO_DEV)