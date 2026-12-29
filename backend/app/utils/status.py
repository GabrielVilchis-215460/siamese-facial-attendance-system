"""
Clasificación de la puntualidad (AR-05). El status de un docente NUNCA se guarda, se calcula desde delta_min
A partir de delta_min, cada registro se puede clasificar en cuatro posibles categorias mediante tres parametros
configurables

- Un margen de anticipación (α o alpha) - 5 minutos
- Una tolerancia (τ o tau) - 10 minutos
- Y un limite de ausencia (φ o phi) - 25 minutos

- Anticipado: ∆i < −α.
- Puntual:  −α ≤∆i ≤τ.
- Con retraso:  τ < ∆i ≤φ.
- Ausente: No se registra la llegada del docente dentro de los φ minutos posteriores a
la hora programada, es decir, la actividad no tiene registro

"""
import enum
from datetime import date

ALFA = 5.0
TAU = 10.0
PHI = 25.0

class Status(str, enum.Enum):
    ANTICIPADO = "Anticipado"
    PUNTUAL = "Puntual"
    CON_RETRASO = "Con retraso"
    AUSENTE = "Ausente"

def clasificar(delta_min: float | None, alfa: float = ALFA, tau: float = TAU) -> Status:
    """Anticipado: Δ < −α · Puntual: −α ≤ Δ ≤ τ · Con retraso: Δ > τ (límites inclusivos).

    `None` (no hay registro) es Ausente. Quien llama decide cuándo una actividad sin registro
    ya cuenta como ausencia: solo cuando su hora de fin ya pasó; antes está pendiente.
    """
    if delta_min is None:
        return Status.AUSENTE
    if delta_min < -alfa:
        return Status.ANTICIPADO
    if delta_min <= tau:
        return Status.PUNTUAL
    return Status.CON_RETRASO

def semestre_de(fecha: date) -> str:
    """Clave de semestre usada en horarios.semestre (misma regla que el script de siembra)."""
    return f"{fecha.year}-{1 if fecha.month <= 6 else 2}"