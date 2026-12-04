from datetime import datetime
from sqlalchemy import CheckConstraint, DateTime, String, func
from sqlalchemy.orm import Mapped, mapped_column
from app.config.base import Base 
from app.utils.constants import Rol, sql_in

class Usuario(Base):
    """
    Cuentas que entran al panel de administracion.
    """
    __tablename__ = "usuarios"
    __table_args__ = (
        CheckConstraint(f"rol IN ({sql_in(Rol)})", name="rol_valido"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    nombre: Mapped[str] = mapped_column(String(120))
    correo: Mapped[str] = mapped_column(String(255), unique=True)
    password_hash: Mapped[str] = mapped_column(String(255)) 
    rol: Mapped[str] = mapped_column(
        String(20), default=Rol.ADMINISTRADOR.value, server_default=Rol.ADMINISTRADOR.value
    )
    creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
