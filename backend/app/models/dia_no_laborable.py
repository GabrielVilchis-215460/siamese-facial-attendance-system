from datetime import date, datetime
from sqlalchemy import Date, DateTime, String, func
from sqlalchemy.orm import Mapped, mapped_column
from app.config.base import Base 

class DiaNoLaborable(Base):
    """Día sin clases para toda la universidad (festivo o suspensión)."""

    __tablename__ = "dias_no_laborables"

    fecha: Mapped[date] = mapped_column(Date, primary_key=True)
    motivo: Mapped[str] = mapped_column(String(100))
    creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
