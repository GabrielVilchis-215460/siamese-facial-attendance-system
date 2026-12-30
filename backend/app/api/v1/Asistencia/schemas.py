from __future__ import annotations
from datetime import datetime, date, time
from pydantic import BaseModel

class AsistenciaOut(BaseModel):
    id: int
    docente_id: int
    docente: str  # "Nombre Apellido"
    numero_empleado: str
    materia: str
    grupo: str
    tipo: str  # 'entrada' | 'salida'
    fecha: date
    registrado_en: datetime
    hora_programada: time  # hora_inicio (entrada) u hora_fin (salida) del bloque
    delta_min: float  # negativo = antes de la hora programada
    estatus: str | None  # solo entradas (AR-05); se calcula, no se guarda
    distancia: float

class BloqueOut(BaseModel):
    """Una actividad programada y su resultado: Anticipado, Puntual, Con retraso, Ausente o pendiente."""

    fecha: date
    docente_id: int
    docente: str
    numero_empleado: str
    materia: str
    grupo: str
    hora_inicio: time
    hora_fin: time
    estatus: str | None  # None = la actividad aún no concluye
    delta_min: float | None  # solo si hay registro
    registrado_en: datetime | None