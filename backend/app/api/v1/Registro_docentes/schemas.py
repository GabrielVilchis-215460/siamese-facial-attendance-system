from __future__ import annotations
from datetime import datetime
from pydantic import BaseModel

class DocenteOut(BaseModel):
    id: int
    numero_empleado: str
    nombre: str
    apellido: str
    correo: str
    activo: bool
    creado_en: datetime
    deshabilitado_en: datetime | None
    rostro_registrado: bool  # este campo tiene embedding de la versión actual del modelo

class RostroOut(BaseModel):
    docente_id: int
    modelo_version: str
    registrado_en: datetime
    dimension: int