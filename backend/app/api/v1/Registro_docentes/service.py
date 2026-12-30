"""Lógica de negocio del registro de docentes.
Incluye: errores de dominio, extracción y almacenamiento del embedding promedio (AR-06, AR-08),
alta atómica de docentes, recaptura de rostro y consultas.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from app.config.ajustes import Ajustes
from app.ml.embeddings import distancias_euclidianas, filas_invalidas, normalizar_l2, promediar
from app.ml.extractor import Extractor
from app.ml.preprocesamiento import ImagenInvalida, preparar_imagen
from app.models import Docente, Embedding

# Clases con los errores posibles en este modulo
class ErrorRegistro(Exception):
    """Base de los errores de dominio."""

class DocenteNoEncontrado(ErrorRegistro):
    pass

class DocenteDuplicado(ErrorRegistro):
    def __init__(self, campos: list[str]) -> None:
        super().__init__(f"Ya existe un docente con ese {' y '.join(campos)}")
        self.campos = campos

class DocenteDeshabilitado(ErrorRegistro):
    pass

class CantidadImagenesIncorrecta(ErrorRegistro):
    def __init__(self, esperadas: int, recibidas: int) -> None:
        super().__init__(f"Se requieren exactamente {esperadas} imágenes y se recibieron {recibidas}")

class ImagenesInvalidas(ErrorRegistro):
    def __init__(self, problemas: dict[int, str]) -> None:
        super().__init__("Hay imágenes que no se pueden usar")
        self.problemas = problemas  # {número de imagen (desde 1): motivo}

class CapturasInconsistentes(ErrorRegistro):
    def __init__(self, indices: list[int], umbral: float) -> None:
        super().__init__(
            f"No se obtuvo un promedio consistente (distancia máxima admitida: {umbral})"
        )
        self.indices = indices  # números de imagen (desde 1)
        self.umbral = umbral

# embedding promedio

@dataclass(frozen=True)
class EmbeddingPromedio:
    vector: list[float]
    distancias: list[float]  # distancia de cada captura al promedio

def extraer_embedding_promedio(
    imagenes: list[bytes], extractor: Extractor, aj: Ajustes
) -> EmbeddingPromedio:
    """Convierte las capturas en un único embedding promedio. No guarda las imágenes."""
    tensores, problemas = [], {}
    for n, datos in enumerate(imagenes, start=1):
        try:
            tensores.append(preparar_imagen(datos, aj))
        except ImagenInvalida as e:
            problemas[n] = str(e)
    if problemas:
        raise ImagenesInvalidas(problemas)

    vectores = np.asarray(extractor.embeddings(np.stack(tensores)), dtype=np.float32)
    if vectores.ndim != 2 or vectores.shape[0] != len(imagenes):
        raise RuntimeError(f"El modelo devolvió una forma inesperada: {vectores.shape}")
    invalidas = np.flatnonzero(filas_invalidas(vectores))
    if invalidas.size:
        raise ImagenesInvalidas({int(i) + 1: "embedding inválido" for i in invalidas})
    try:
        if aj.normalizar_embeddings:
            vectores = normalizar_l2(vectores)
        promedio = promediar(vectores, aj.normalizar_embeddings)
    except ValueError as exc:
        raise CapturasInconsistentes(list(range(1, len(imagenes) + 1)), aj.umbral_distancia) from exc
    distancias = distancias_euclidianas(vectores, promedio)
    # Esta medida de consistencia no comprueba la presencia ni el número de rostros (AR-02).
    lejanas = [i + 1 for i, d in enumerate(distancias) if d > aj.umbral_distancia]
    if lejanas:
        raise CapturasInconsistentes(lejanas, aj.umbral_distancia)
    return EmbeddingPromedio(promedio.astype(float).tolist(), [round(float(d), 4) for d in distancias])

def guardar_embedding(session: Session, docente_id: int, vector: list[float], aj: Ajustes) -> Embedding:
    """Inserta un nuevo embedding; el vigente es siempre el más reciente (no se sobrescribe)."""
    emb = Embedding(docente_id=docente_id, vector=vector, modelo_version=aj.version_embedding)
    session.add(emb)
    session.flush()
    return emb

def embedding_vigente(session: Session, docente_id: int, aj: Ajustes) -> Embedding | None:
    """Embedding más reciente generado con la versión actual del modelo."""
    return session.scalars(
        select(Embedding)
        .where(Embedding.docente_id == docente_id, Embedding.modelo_version == aj.version_embedding)
        .order_by(Embedding.creado_en.desc(), Embedding.id.desc())
        .limit(1)
    ).first()

def embeddings_vigentes(session: Session, aj: Ajustes) -> dict[int, list[float]]:
    """{docente_id: vector} de los docentes activos, para la verificación de asistencia."""
    filas = session.execute(
        select(Embedding.docente_id, Embedding.vector)
        .join(Docente, Docente.id == Embedding.docente_id)
        .where(Docente.activo.is_(True), Embedding.modelo_version == aj.version_embedding)
        .order_by(Embedding.creado_en, Embedding.id)  # el último sobrescribe al anterior
    )
    return {docente_id: list(vector) for docente_id, vector in filas}

# docentes
@dataclass(frozen=True)
class DatosDocente:
    numero_empleado: str
    nombre: str
    apellido: str
    correo: str

def _validar_cantidad(imagenes: list[bytes], aj: Ajustes) -> None:
    if len(imagenes) != aj.imagenes_registro:  # AR-08
        raise CantidadImagenesIncorrecta(aj.imagenes_registro, len(imagenes))

def _campos_duplicados(session: Session, datos: DatosDocente) -> list[str]:
    filas = session.execute(
        select(Docente.numero_empleado, Docente.correo).where(
            or_(Docente.numero_empleado == datos.numero_empleado, Docente.correo == datos.correo)
        )
    ).all()
    campos = []
    if any(f.numero_empleado == datos.numero_empleado for f in filas):
        campos.append("número de empleado")
    if any(f.correo == datos.correo for f in filas):
        campos.append("correo")
    return campos

def registrar_docente(
    session: Session, datos: DatosDocente, imagenes: list[bytes], extractor: Extractor, aj: Ajustes
) -> tuple[Docente, Embedding]:
    """Alta atómica: crea el docente y su embedding promedio, o no guarda nada."""
    _validar_cantidad(imagenes, aj)
    if campos := _campos_duplicados(session, datos):
        raise DocenteDuplicado(campos)

    promedio = extraer_embedding_promedio(imagenes, extractor, aj)  # antes de tocar la BD

    docente = Docente(
        numero_empleado=datos.numero_empleado, nombre=datos.nombre,
        apellido=datos.apellido, correo=datos.correo,
    )
    try:
        session.add(docente)
        session.flush()
        emb = guardar_embedding(session, docente.id, promedio.vector, aj)
        session.commit()
    except IntegrityError:  # carrera entre dos altas con el mismo correo o número
        session.rollback()
        raise DocenteDuplicado(_campos_duplicados(session, datos) or ["número de empleado o correo"]) from None
    return docente, emb

def recapturar_rostro(
    session: Session, docente_id: int, imagenes: list[bytes], extractor: Extractor, aj: Ajustes
) -> Embedding:
    """Reemplaza el rostro de un docente: agrega un embedding nuevo, que pasa a ser el vigente."""
    docente = session.get(Docente, docente_id)
    if docente is None:
        raise DocenteNoEncontrado(f"No existe el docente {docente_id}")
    if not docente.activo:
        raise DocenteDeshabilitado("El docente está deshabilitado")
    _validar_cantidad(imagenes, aj)
    promedio = extraer_embedding_promedio(imagenes, extractor, aj)
    emb = guardar_embedding(session, docente_id, promedio.vector, aj)
    session.commit()
    return emb

def obtener_docente(session: Session, docente_id: int) -> Docente:
    docente = session.get(Docente, docente_id)
    if docente is None:
        raise DocenteNoEncontrado(f"No existe el docente {docente_id}")
    return docente

def listar_docentes(
    session: Session, activo: bool | None = None, limite: int = 50, desplazamiento: int = 0
) -> list[Docente]:
    consulta = select(Docente).order_by(Docente.apellido, Docente.nombre, Docente.id)
    if activo is not None:
        consulta = consulta.where(Docente.activo.is_(activo))
    return list(session.scalars(consulta.limit(limite).offset(desplazamiento)))

def ids_con_embedding_vigente(session: Session, aj: Ajustes) -> set[int]:
    return set(session.scalars(
        select(Embedding.docente_id).where(Embedding.modelo_version == aj.version_embedding).distinct()
    ))