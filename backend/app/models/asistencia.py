from __future__ import annotations
from datetime import date, datetime
from typing import TYPE_CHECKING
from sqlalchemy import CheckConstraint, Date, DateTime, Float, ForeignKey, Index, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.config.base import Base 
from app.utils.constants import sql_in, TipoAsistencia

if TYPE_CHECKING:
    from .docente import Docente
    from .horario import Horario


class Asistencia(Base):
    """Una entrada o una salida registrada por rostro en la terminal."""

    __tablename__ = "asistencias"
    __table_args__ = (
        # Una entrada y una salida por bloque y día
        UniqueConstraint("horario_id", "fecha", "tipo", name="uq_asistencias_bloque_fecha_tipo"),
        Index("ix_asistencias_docente_fecha", "docente_id", "fecha"),
        Index("ix_asistencias_docente_registrado", "docente_id", "registrado_en"),
        CheckConstraint(f"tipo IN ({sql_in(TipoAsistencia)})", name="tipo_valido"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    docente_id: Mapped[int] = mapped_column(ForeignKey("docentes.id", ondelete="RESTRICT"))
    horario_id: Mapped[int] = mapped_column(ForeignKey("horarios.id", ondelete="RESTRICT"))
    registrado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    fecha: Mapped[date] = mapped_column(Date)  # fecha local del registro
    tipo: Mapped[str] = mapped_column(String(10))  # 'entrada' | 'salida'
    distancia: Mapped[float] = mapped_column(Float)  # distancia euclidiana al embedding más cercano
    # Minutos entre registrado_en y la hora del bloque: hora_inicio (entrada) u hora_fin (salida).
    # Negativo si llegó antes. Se calcula una sola vez, al registrar.
    delta_min: Mapped[float] = mapped_column(Float)

    docente: Mapped[Docente] = relationship(back_populates="asistencias")
    horario: Mapped[Horario] = relationship(back_populates="asistencias")
