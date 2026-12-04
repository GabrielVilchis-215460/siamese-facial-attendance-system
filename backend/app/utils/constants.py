import enum

class TipoAsistencia(str, enum.Enum):
    ENTRADA = "entrada"
    SALIDA = "salida"

class Rol(str, enum.Enum):
    ADMINISTRADOR = "administrador"
    COORDINADOR = "coordinador"

def sql_in(enum_cls: type[enum.Enum]) -> str:
    """Lista de valores del enum lista para un CHECK ... IN (...)."""
    return ", ".join(f"'{m.value}'" for m in enum_cls)