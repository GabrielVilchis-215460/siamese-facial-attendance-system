from __future__ import annotations
from datetime import date
from typing import Annotated
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session
from app.utils.status import clasificar
from app.api.v1.Asistencia.schemas import AsistenciaOut, BloqueOut
from app.api.v1.Asistencia.service import (
    Antirebote,
    BloqueAsistencia,
    bloques_del_periodo,
    AsistenciaDuplicada,
    DiaNoLaborableError,
    ErrorAsistencia,
    RostroNoReconocido,
    SinBloqueActivo,
    SinRostrosRegistrados,
    listar_asistencias,
    registrar_asistencia
)
from app.config.ajustes import Ajustes, get_ajustes
from app.config.database import get_db
from app.api.v1.Registro_docentes.router import get_extractor_dep
from app.ml.extractor import Extractor
from app.ml.preprocesamiento import ImagenInvalida
from app.models import Asistencia, Docente, Horario

router = APIRouter(prefix="/asistencias", tags=["Asistencia de docentes"])

def _salida(a: Asistencia, d: Docente, h: Horario) -> AsistenciaOut:
    entrada = a.tipo == "entrada"
    return AsistenciaOut(
        id=a.id, docente_id=d.id, docente=f"{d.nombre} {d.apellido}", numero_empleado=d.numero_empleado,
        materia=h.materia, grupo=h.grupo, tipo=a.tipo, fecha=a.fecha, registrado_en=a.registrado_en,
        hora_programada=h.hora_inicio if entrada else h.hora_fin, delta_min=a.delta_min,
        estatus=clasificar(a.delta_min).value if entrada else None, distancia=a.distancia,
    )

def _http(e: Exception) -> HTTPException:
    """Cuerpo estable para la terminal: {"codigo": ..., "mensaje": ...} (+ datos del caso)."""
    detalle: dict = {"codigo": getattr(e, "codigo", "error"), "mensaje": str(e)}
    if isinstance(e, RostroNoReconocido):
        return HTTPException(status.HTTP_403_FORBIDDEN, detalle)  # AR-01 / AR-07: no se escribe registro
    if isinstance(e, AsistenciaDuplicada):
        detalle["registro_existente"] = {"tipo": e.existente.tipo, "registrado_en": e.existente.registrado_en.isoformat()}
        return HTTPException(status.HTTP_409_CONFLICT, detalle)  # AR-03: se conserva el primero
    if isinstance(e, Antirebote):
        detalle["segundos_restantes"] = e.restante
        return HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, detalle)
    if isinstance(e, SinRostrosRegistrados):
        return HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detalle)
    if isinstance(e, (SinBloqueActivo, DiaNoLaborableError)):
        return HTTPException(422, detalle)
    raise e

@router.post("", response_model=AsistenciaOut, status_code=status.HTTP_201_CREATED)
def registrar(
    imagen: Annotated[UploadFile, File(description="Captura de la terminal (rostro dentro del óvalo)")],
    db: Session = Depends(get_db),
    extractor: Extractor = Depends(get_extractor_dep),
    aj: Ajustes = Depends(get_ajustes),
) -> AsistenciaOut:
    """Identifica al docente por su rostro y registra su entrada o salida del bloque en curso."""
    datos = imagen.file.read(aj.max_imagen_bytes + 1)
    try:
        a, d, h = registrar_asistencia(db, datos, extractor, aj)
    except ImagenInvalida as e:
        raise HTTPException(422, {"codigo": "imagen_invalida", "mensaje": str(e)}) from e
    except ErrorAsistencia as e:
        raise _http(e) from e
    return _salida(a, d, h)

@router.get("", response_model=list[AsistenciaOut])
def listar(
    docente_id: int | None = None,
    desde: date | None = None,
    hasta: date | None = None,
    limite: Annotated[int, Query(ge=1, le=500)] = 50,
    desplazamiento: Annotated[int, Query(ge=0)] = 0,
    db: Session = Depends(get_db),
) -> list[AsistenciaOut]:
    return [_salida(*f) for f in listar_asistencias(db, docente_id, desde, hasta, limite, desplazamiento)]

def _bloque(b: BloqueAsistencia) -> BloqueOut:
    a = b.asistencia
    return BloqueOut(
        fecha=b.fecha, docente_id=b.docente.id, docente=f"{b.docente.nombre} {b.docente.apellido}",
        numero_empleado=b.docente.numero_empleado, materia=b.horario.materia, grupo=b.horario.grupo,
        hora_inicio=b.horario.hora_inicio, hora_fin=b.horario.hora_fin,
        estatus=b.estatus.value if b.estatus else None,
        delta_min=a.delta_min if a else None, registrado_en=a.registrado_en if a else None,
    )

@router.get("/bloques", response_model=list[BloqueOut])
def bloques(
    desde: date,
    hasta: date,
    docente_id: int | None = None,
    db: Session = Depends(get_db),
    aj: Ajustes = Depends(get_ajustes),
) -> list[BloqueOut]:
    """Actividades programadas del periodo con su estatus. `estatus` nulo = pendiente; Ausente se calcula."""
    if hasta < desde or (hasta - desde).days > 366:
        raise HTTPException(422, "Rango de fechas inválido (máximo 366 días)")
    return [_bloque(b) for b in bloques_del_periodo(db, desde, hasta, aj, docente_id)]