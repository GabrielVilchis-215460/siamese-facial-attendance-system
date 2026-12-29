from __future__ import annotations
from datetime import datetime
from typing import TYPE_CHECKING
from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, String, func
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.config.base import Base 

if TYPE_CHECKING:
    from .docente import Docente


class Embedding(Base):
    """Rostro registrado de un docente. El vigente es el más reciente por creado_en."""

    __tablename__ = "embeddings"
    __table_args__ = (
        Index("ix_embeddings_docente_modelo", "docente_id", "modelo_version"),
        Index("ix_embeddings_docente_creado", "docente_id", "creado_en"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    docente_id: Mapped[int] = mapped_column(ForeignKey("docentes.id", ondelete="RESTRICT"))
    vector: Mapped[list[float]] = mapped_column(ARRAY(Float).with_variant(JSON(), "sqlite"))  # L2-normalizado
    modelo_version: Mapped[str] = mapped_column(String(40))  # versión de la red que lo generó
    creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    docente: Mapped[Docente] = relationship(back_populates="embeddings")
