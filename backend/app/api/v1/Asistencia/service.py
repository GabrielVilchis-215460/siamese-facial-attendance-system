"""Lógica de negocio del registro de asistencia por rostro.

Flujo de `registrar_asistencia` (una captura de la terminal):
  1. Preprocesa y extrae el embedding (mismo recorte fijo que el alta; AR-02 sin detector).
  2. Identifica 1:N contra los embeddings vigentes de docentes activos (AR-01, AR-07).
  3. Toma la hora del servidor (AR-04) y el horario guardado en la BD (AR-10).
  4. Elige bloque y tipo (entrada/salida) según ventanas de tiempo.
  5. Guarda una fila con distancia y delta_min (AR-03: solo se conserva el primer registro).
El estatus de puntualidad no se guarda (AR-05): ver `app.utils.status.clasificar`.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from app.utils.status import Status, clasificar, semestre_de
from app.config.ajustes import Ajustes
from app.api.v1.Registro_docentes.service import embeddings_vigentes
from app.ml.embeddings import distancias_euclidianas, filas_invalidas, normalizar_l2
from app.ml.extractor import Extractor
from app.ml.preprocesamiento import ImagenInvalida, preparar_imagen
from app.models import Asistencia, DiaNoLaborable, Docente, Horario
from app.utils.constants import TipoAsistencia

# Clases con posibles errores de peticiones HTTP
class ErrorAsistencia(Exception):
    codigo = "error"

class SinRostrosRegistrados(ErrorAsistencia):
    codigo = "sin_rostros_registrados"

    def __init__(self) -> None:
        super().__init__("No hay docentes con rostro registrado para el modelo actual")

class RostroNoReconocido(ErrorAsistencia):
    """AR-01 / AR-07: la captura no está a una distancia aceptable de ningún docente."""
    codigo = "desconocido"

    def __init__(self, distancia: float, umbral: float) -> None:
        self.distancia, self.umbral = distancia, umbral
        super().__init__("Rostro no reconocido")

class DiaNoLaborableError(ErrorAsistencia):
    codigo = "dia_no_laborable"

    def __init__(self, fecha: date, motivo: str) -> None:
        self.fecha, self.motivo = fecha, motivo
        super().__init__(f"{fecha.isoformat()} es día no laborable ({motivo})")

class SinBloqueActivo(ErrorAsistencia):
    codigo = "sin_bloque_activo"

    def __init__(self, hay_clases_hoy: bool) -> None:
        super().__init__(
            "No hay una clase programada para este momento" if hay_clases_hoy
            else "El docente no tiene clases programadas hoy"
        )

class AsistenciaDuplicada(ErrorAsistencia):
    """AR-03: ya existe el registro; se conserva el primero."""
    codigo = "ya_registrada"

    def __init__(self, existente: Asistencia) -> None:
        self.existente = existente
        super().__init__(f"Ya hay una {existente.tipo} registrada para este bloque")

class Antirebote(ErrorAsistencia):
    codigo = "antirebote"

    def __init__(self, restante: int) -> None:
        self.restante = restante
        super().__init__(f"Espera {restante} s antes de volver a registrar")

def identificar(session: Session, embedding: np.ndarray, aj: Ajustes) -> tuple[int, float]:
    """Docente más cercano y su distancia; rechaza si supera el umbral (AR-07)."""
    vigentes = embeddings_vigentes(session, aj)
    if not vigentes:
        raise SinRostrosRegistrados()
    ids = list(vigentes)
    matriz = np.asarray([vigentes[i] for i in ids], dtype=np.float32)
    dist = distancias_euclidianas(matriz, embedding.astype(np.float32))
    # Una distancia NaN no debe eludir la comparación con el umbral.
    dist = np.where(np.isfinite(dist), dist, np.inf)
    k = int(np.argmin(dist))
    if float(dist[k]) > aj.umbral_distancia:
        raise RostroNoReconocido(float(dist[k]), aj.umbral_distancia)
    return ids[k], float(dist[k])

def _dt(fecha: date, hora, tz: ZoneInfo) -> datetime:
    return datetime.combine(fecha, hora, tzinfo=tz)

def _aware(dt: datetime, tz: ZoneInfo) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=tz) 

@dataclass(frozen=True)
class _Ventanas:
    inicio: datetime
    fin: datetime
    entrada: tuple[datetime, datetime]  # [abre, cierra]
    salida: tuple[datetime, datetime]

    @staticmethod
    def de(h: Horario, fecha: date, tz: ZoneInfo) -> "_Ventanas":
        ini, fin = _dt(fecha, h.hora_inicio, tz), _dt(fecha, h.hora_fin, tz)
        anticipacion = timedelta(minutes=30)
        margen_salida = timedelta(minutes=15)
        # La entrada cierra cuando abre la salida (nunca antes de hora_inicio).
        cierra_entrada = max(ini, fin - margen_salida)
        return _Ventanas(
            inicio=ini, fin=fin,
            entrada=(ini - anticipacion, cierra_entrada),
            salida=(fin - margen_salida, fin + margen_salida),
        )

def _en(ventana: tuple[datetime, datetime], t: datetime) -> bool:
    return ventana[0] <= t <= ventana[1]

def _horarios_de_hoy(session: Session, docente_id: int, fecha: date) -> list[Horario]:
    return list(session.scalars(
        select(Horario)
        .where(Horario.docente_id == docente_id, Horario.semestre == semestre_de(fecha),
               Horario.dia_semana == fecha.weekday())
        .order_by(Horario.hora_inicio)
    ))

def _elegir(bloques: list[tuple[Horario, _Ventanas, dict[str, Asistencia]]], t: datetime
            ) -> tuple[Horario, _Ventanas, str] | None:
    """Bloque y tipo a registrar ahora, o None si no corresponde ninguno."""
    salidas = [(h, v) for h, v, reg in bloques
               if "entrada" in reg and "salida" not in reg and _en(v.salida, t)]
    entradas = [(h, v) for h, v, reg in bloques if "entrada" not in reg and _en(v.entrada, t)]
    if salidas and entradas:
        # Bloques consecutivos: gana la salida mientras el anterior no termina; después, la entrada.
        if t < salidas[0][1].fin:
            return (*salidas[0], "salida")
        return (*entradas[0], "entrada")
    if salidas:
        return (*salidas[0], "salida")
    if entradas:
        return (*entradas[0], "entrada")
    return None

def registrar_asistencia(
    session: Session,
    imagen: bytes,
    extractor: Extractor,
    aj: Ajustes,
    ahora: datetime | None = None,
) -> tuple[Asistencia, Docente, Horario]:
    """Registra una entrada o salida a partir de una captura. `ahora` solo se inyecta en pruebas."""
    tz = ZoneInfo(aj.zona_horaria)
    t = (ahora or datetime.now(tz)).astimezone(tz)  # AR-04: hora del servidor
    # ImagenInvalida (captura ilegible/pequeña) se propaga tal cual al router.
    emb = np.asarray(extractor.embeddings(preparar_imagen(imagen, aj)[None, ...]), dtype=np.float32)
    if emb.ndim != 2 or emb.shape[0] != 1 or filas_invalidas(emb).any():
        raise ImagenInvalida("No se obtuvo un embedding válido de la captura")
    if aj.normalizar_embeddings:  # igual que en el alta, antes de comparar
        emb = normalizar_l2(emb)
    emb = emb[0]
    docente_id, distancia = identificar(session, emb, aj)
    docente = session.get(Docente, docente_id)

    fecha = t.date()
    festivo = session.get(DiaNoLaborable, fecha)
    if festivo is not None:
        raise DiaNoLaborableError(fecha, festivo.motivo)

    horarios = _horarios_de_hoy(session, docente_id, fecha)  # AR-10: el horario sale de la BD
    registros: dict[int, dict[str, Asistencia]] = {h.id: {} for h in horarios}
    if horarios:
        for a in session.scalars(select(Asistencia).where(
                Asistencia.docente_id == docente_id, Asistencia.fecha == fecha)):
            registros.setdefault(a.horario_id, {})[a.tipo] = a
    bloques = [(h, _Ventanas.de(h, fecha, tz), registros[h.id]) for h in horarios]

    elegido = _elegir(bloques, t)
    if elegido is None:
        # ¿Intentó registrar de nuevo dentro de un bloque ya registrado? (AR-03)
        for h, v, reg in bloques:
            if reg and v.entrada[0] <= t <= v.salida[1]:
                raise AsistenciaDuplicada(reg.get("salida") or reg["entrada"])
        raise SinBloqueActivo(bool(horarios))
    horario, v, tipo = elegido

    if aj.antirebote_segundos > 0:
        ultimo = session.scalars(
            select(Asistencia).where(Asistencia.docente_id == docente_id)
            .order_by(Asistencia.registrado_en.desc()).limit(1)).first()
        if ultimo is not None:
            transcurrido = (t - _aware(ultimo.registrado_en, tz)).total_seconds()
            if 0 <= transcurrido < aj.antirebote_segundos:
                raise Antirebote(int(aj.antirebote_segundos - transcurrido) + 1)

    programada = v.inicio if tipo == "entrada" else v.fin
    asistencia = Asistencia(
        docente_id=docente_id, horario_id=horario.id, registrado_en=t, fecha=fecha,
        tipo=TipoAsistencia(tipo).value, distancia=round(distancia, 4),
        delta_min=round((t - programada).total_seconds() / 60, 2),
    )
    session.add(asistencia)
    try:
        session.flush()
        session.commit()
    except IntegrityError as e:  # carrera: otra terminal registró el mismo bloque/tipo (AR-03)
        session.rollback()
        previo = session.scalars(select(Asistencia).where(
            Asistencia.horario_id == horario.id, Asistencia.fecha == fecha,
            Asistencia.tipo == tipo)).first()
        if previo is None:
            raise
        raise AsistenciaDuplicada(previo) from e
    return asistencia, docente, horario

def listar_asistencias(
    session: Session,
    docente_id: int | None = None,
    desde: date | None = None,
    hasta: date | None = None,
    limite: int = 50,
    desplazamiento: int = 0,
) -> list[tuple[Asistencia, Docente, Horario]]:
    q = (select(Asistencia, Docente, Horario)
         .join(Docente, Docente.id == Asistencia.docente_id)
         .join(Horario, Horario.id == Asistencia.horario_id))
    if docente_id is not None:
        q = q.where(Asistencia.docente_id == docente_id)
    if desde is not None:
        q = q.where(Asistencia.fecha >= desde)
    if hasta is not None:
        q = q.where(Asistencia.fecha <= hasta)
    q = q.order_by(Asistencia.registrado_en.desc(), Asistencia.id.desc()).limit(limite).offset(desplazamiento)
    return [tuple(f) for f in session.execute(q)]

@dataclass(frozen=True)
class BloqueAsistencia:
    """Una actividad programada en una fecha, con su asistencia (si existe) y su estatus."""

    fecha: date
    docente: Docente
    horario: Horario
    asistencia: Asistencia | None
    estatus: Status | None  # None = pendiente (la actividad aún no concluye)

def bloques_del_periodo(
    session: Session,
    desde: date,
    hasta: date,
    aj: Ajustes,
    docente_id: int | None = None,
    ahora: datetime | None = None,
) -> list[BloqueAsistencia]:
    """Todas las actividades programadas del periodo, con su estatus.

    Ausente = actividad ya concluida (hora de fin pasada), en día laborable, sin asistencia.
    Las ausencias no son filas: se calculan aquí. Docentes deshabilitados: solo hasta su baja.
    """
    tz = ZoneInfo(aj.zona_horaria)
    t = (ahora or datetime.now(tz)).astimezone(tz)
    dias = [desde + timedelta(days=i) for i in range((hasta - desde).days + 1)]
    semestres = {semestre_de(d) for d in dias}

    q = (select(Horario, Docente).join(Docente, Docente.id == Horario.docente_id)
         .where(Horario.semestre.in_(semestres)))
    if docente_id is not None:
        q = q.where(Horario.docente_id == docente_id)
    horarios = [tuple(f) for f in session.execute(q.order_by(Horario.hora_inicio, Horario.id))]

    no_laborables = set(session.scalars(
        select(DiaNoLaborable.fecha).where(DiaNoLaborable.fecha.between(desde, hasta))))
    registradas = {(a.horario_id, a.fecha): a for a in session.scalars(
        select(Asistencia).where(Asistencia.fecha.between(desde, hasta),
                                 Asistencia.tipo == TipoAsistencia.ENTRADA.value))}

    salida: list[BloqueAsistencia] = []
    for fecha in dias:
        if fecha in no_laborables:
            continue
        for h, d in horarios:
            if h.semestre != semestre_de(fecha) or h.dia_semana != fecha.weekday():
                continue
            if d.deshabilitado_en is not None and fecha > d.deshabilitado_en.astimezone(tz).date():
                continue
            a = registradas.get((h.id, fecha))
            if a is not None:
                estatus: Status | None = clasificar(a.delta_min)
            elif _dt(fecha, h.hora_fin, tz) <= t:
                estatus = clasificar(None)  # Ausente
            else:
                estatus = None
            salida.append(BloqueAsistencia(fecha, d, h, a, estatus))
    return salida