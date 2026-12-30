"""
Alta, consulta y actualización del rostro de docentes.
Pendiente (AR-09): proteger estas rutas para que solo las use un administrador.
"""
from __future__ import annotations
import re
from typing import Annotated
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session
from app.config.ajustes import Ajustes, get_ajustes
from app.config.database import get_db
from app.api.v1.Registro_docentes.schemas import DocenteOut, RostroOut
from app.api.v1.Registro_docentes.service import (
    CantidadImagenesIncorrecta,
    CapturasInconsistentes,
    DocenteDeshabilitado,
    DocenteDuplicado,
    DocenteNoEncontrado,
    ImagenesInvalidas,
    DatosDocente,
    obtener_docente,
    ids_con_embedding_vigente,
    listar_docentes,
    registrar_docente,
    recapturar_rostro,
)
from app.ml.extractor import Extractor, ModeloNoDisponible, get_extractor
from app.models import Docente, Embedding

router = APIRouter(prefix="/docentes", tags=["Registro de docentes"])

Texto80 = Annotated[str, Form(min_length=1, max_length=80)]
_CORREO = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# Funciones aux
def get_extractor_dep() -> Extractor:
    try:
        return get_extractor()
    except ModeloNoDisponible as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(e)) from e


def _leer(archivos: list[UploadFile], aj: Ajustes) -> list[bytes]:
    if len(archivos) != aj.imagenes_registro:
        raise CantidadImagenesIncorrecta(aj.imagenes_registro, len(archivos))
    # Lee a lo mucho el máximo permitido +1 byte para detectar excesos sin cargar todo.
    return [a.file.read(aj.max_imagen_bytes + 1) for a in archivos]


def _salida(d: Docente, con_rostro: bool) -> DocenteOut:
    return DocenteOut(
        id=d.id, numero_empleado=d.numero_empleado, nombre=d.nombre, apellido=d.apellido,
        correo=d.correo, activo=d.activo, creado_en=d.creado_en,
        deshabilitado_en=d.deshabilitado_en, rostro_registrado=con_rostro,
    )

# Errores de peticiones http
def _http(e: Exception) -> HTTPException:
    if isinstance(e, DocenteNoEncontrado):
        return HTTPException(status.HTTP_404_NOT_FOUND, str(e))
    if isinstance(e, (DocenteDuplicado, DocenteDeshabilitado)):
        return HTTPException(status.HTTP_409_CONFLICT, str(e))
    if isinstance(e, CantidadImagenesIncorrecta):
        return HTTPException(422, str(e))
    if isinstance(e, ImagenesInvalidas):
        return HTTPException(422,
                             {"mensaje": str(e), "imagenes": e.problemas})
    if isinstance(e, CapturasInconsistentes):
        return HTTPException(422,
                             {"mensaje": str(e), "imagenes": e.indices})
    raise e

# Endpoints de este modulo
@router.post("", response_model=DocenteOut, status_code=status.HTTP_201_CREATED)
def registrar(
    numero_empleado: Annotated[str, Form(min_length=1, max_length=32)],
    nombre: Texto80,
    apellido: Texto80,
    correo: Annotated[str, Form(max_length=255)],
    imagenes: Annotated[list[UploadFile], File(description="Capturas de registro (AR-08: 10)")],
    db: Session = Depends(get_db),
    extractor: Extractor = Depends(get_extractor_dep),
    aj: Ajustes = Depends(get_ajustes),
) -> DocenteOut:
    """Da de alta al docente y guarda su embedding promedio. Las imágenes no se conservan."""
    if not all(valor.strip() for valor in (numero_empleado, nombre, apellido)):
        raise HTTPException(422, "El número de empleado, nombre y apellido son obligatorios")
    if not _CORREO.fullmatch(correo.strip()):
        raise HTTPException(422, "El correo no es válido")
    datos = DatosDocente(numero_empleado.strip(), nombre.strip(), apellido.strip(), correo.strip().lower())
    try:
        docente, _ = registrar_docente(db, datos, _leer(imagenes, aj), extractor, aj)
    except (DocenteDuplicado, CantidadImagenesIncorrecta, ImagenesInvalidas, CapturasInconsistentes) as e:
        raise _http(e) from e
    return _salida(docente, True)

@router.get("", response_model=list[DocenteOut])
def listar(
    activo: bool | None = None,
    limite: Annotated[int, Query(ge=1, le=200)] = 50,
    desplazamiento: Annotated[int, Query(ge=0)] = 0,
    db: Session = Depends(get_db),
    aj: Ajustes = Depends(get_ajustes),
) -> list[DocenteOut]:
    docentes = listar_docentes(db, activo, limite, desplazamiento)
    con_rostro = ids_con_embedding_vigente(db, aj)
    return [_salida(d, d.id in con_rostro) for d in docentes]

@router.get("/{docente_id}", response_model=DocenteOut)
def detalle(docente_id: int, db: Session = Depends(get_db), aj: Ajustes = Depends(get_ajustes)) -> DocenteOut:
    try:
        d = obtener_docente(db, docente_id)
    except DocenteNoEncontrado as e:
        raise _http(e) from e
    return _salida(d, docente_id in ids_con_embedding_vigente(db, aj))

@router.put("/{docente_id}/rostro", response_model=RostroOut)
def reemplazar_rostro(
    docente_id: int,
    imagenes: Annotated[list[UploadFile], File()],
    db: Session = Depends(get_db),
    extractor: Extractor = Depends(get_extractor_dep),
    aj: Ajustes = Depends(get_ajustes),
) -> RostroOut:
    """Reemplaza el rostro del docente (p. ej. al cambiar de versión del modelo)."""
    try:
        emb: Embedding = recapturar_rostro(db, docente_id, _leer(imagenes, aj), extractor, aj)
    except (DocenteNoEncontrado, DocenteDeshabilitado, CantidadImagenesIncorrecta,
            ImagenesInvalidas, CapturasInconsistentes) as e:
        raise _http(e) from e
    return RostroOut(docente_id=docente_id, modelo_version=emb.modelo_version,
                     registrado_en=emb.creado_en, dimension=len(emb.vector))