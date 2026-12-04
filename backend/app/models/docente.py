from __future__ import annotations
from datetime import datetime
from typing import TYPE_CHECKING
from sqlalchemy import Boolean, CheckConstraint, DateTime, String, func, true
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.config.base import Base 

if TYPE_CHECKING:
    from .asistencia import Asistencia
    from .embedding import Embedding
    from .horario import Horario


class Docente(Base):
    __tablename__ = "docentes"
    __table_args__ = (
        CheckConstraint(
            "(activo AND deshabilitado_en IS NULL) OR (NOT activo AND deshabilitado_en IS NOT NULL)",
            name="activo_coherente_con_deshabilitado_en",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    numero_empleado: Mapped[str] = mapped_column(String(32), unique=True)
    nombre: Mapped[str] = mapped_column(String(80))
    apellido: Mapped[str] = mapped_column(String(80))
    correo: Mapped[str] = mapped_column(String(255), unique=True)
    activo: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())
    creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    actualizado_en: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    # Nulo mientras el docente esté activo.
    deshabilitado_en: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # Sin cascada de borrado, los docentes por el momento de deshabilitan
    horarios: Mapped[list[Horario]] = relationship(back_populates="docente")
    embeddings: Mapped[list[Embedding]] = relationship(back_populates="docente")
    asistencias: Mapped[list[Asistencia]] = relationship(back_populates="docente")

    def deshabilitar(self, cuando: datetime) -> None:
        self.activo = False
        self.deshabilitado_en = cuando

    def habilitar(self) -> None:
        self.activo = True
        self.deshabilitado_en = None
