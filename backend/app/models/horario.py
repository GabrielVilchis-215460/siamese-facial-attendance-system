from __future__ import annotations
from datetime import time
from typing import TYPE_CHECKING
from sqlalchemy import CheckConstraint, ForeignKey, Index, Integer, String, Time, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.config.base import Base 

if TYPE_CHECKING:
    from .asistencia import Asistencia
    from .docente import Docente


class Horario(Base):
    """Un bloque de clase en un día. Una clase en dos días son dos filas."""

    __tablename__ = "horarios"
    __table_args__ = (
        UniqueConstraint(
            "docente_id", "semestre", "dia_semana", "hora_inicio", name="uq_horarios_bloque"
        ),
        Index("ix_horarios_semestre_materia_grupo", "semestre", "materia", "grupo"),
        CheckConstraint("hora_fin > hora_inicio", name="hora_fin_posterior"),
        CheckConstraint("dia_semana BETWEEN 0 AND 6", name="dia_semana_valido"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    docente_id: Mapped[int] = mapped_column(ForeignKey("docentes.id", ondelete="RESTRICT"))
    semestre: Mapped[str] = mapped_column(String(10))  # clave tipo '2026-2'
    materia: Mapped[str] = mapped_column(String(250))
    grupo: Mapped[str] = mapped_column(String(10))
    dia_semana: Mapped[int] = mapped_column(Integer)  # 0 = lunes ... 6 = domingo
    hora_inicio: Mapped[time] = mapped_column(Time)
    hora_fin: Mapped[time] = mapped_column(Time)

    docente: Mapped[Docente] = relationship(back_populates="horarios")
    asistencias: Mapped[list[Asistencia]] = relationship(back_populates="horario")
