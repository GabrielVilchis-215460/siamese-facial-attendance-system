"""
Script seed que genera docentes, horarios y asistencias simuladas para validar el modulo de analitica.
Este script es capaz de generar mas registros que los estipulados en el protocolo de investigación, es decir

- 20 docentes durante 6 semanas de clases tomando en cuenta los dias festivos.

Se corre desde /app dentro del contenedor del proyecto.

Desde el contenedor:

    docker compose exec backend python -m app.scripts.seed --reset --bloques-min 7 --bloques-max 7 --perfiles perfiles_simulados.csv --salida asistencias_simuladas.csv

Lee la conexión de DATABASE_URL (driver síncrono, p. ej. postgresql+psycopg://...).
Con la misma --semilla produce siempre los mismos delta_min, ausencias y perfiles, se use o no
--distancias (las distancias usan su propio generador y solo cambian esa columna).

Solo se simula `delta_min` (minutos respecto a la hora del bloque) y `distancia`;
el estatus (Anticipado / Puntual / Con retraso) NO se guarda, se calcula después.
Las ausencias no generan fila: son bloques sin entrada.
El bloque son las clases a los cual un docente esta asignado
"""
from __future__ import annotations
import argparse, csv, math, os, random, unicodedata
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo
from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import Session
from app.models import Asistencia, DiaNoLaborable, Docente, Embedding, Horario
from app.utils.constants import TipoAsistencia

# Constantes
DOMINIO_SIM = "sim.docentes.test"  # marca los docentes simulados (para --reset)
PREFIJO_EMPLEADO = "SIM"
DURACION_BLOQUE_MIN = 120
HORAS_INICIO = [7, 9, 11, 13, 15, 17]  # bloques de 2 h, de lunes a viernes
FESTIVOS = {date(2026, 9, 16): "Día de la Independencia"}

NOMBRES = ["Ana", "Luis", "María", "Jorge", "Carla", "Miguel", "Laura", "Andrés", "Sofía", "Raúl",
           "Elena", "Héctor", "Paola", "Ricardo", "Daniela", "Javier", "Mónica", "Sergio", "Irene", "Óscar"]
APELLIDOS = ["Ramírez", "Hernández", "López", "Martínez", "González", "Pérez", "Sánchez", "Torres",
             "Flores", "Rivera", "Gómez", "Díaz", "Cruz", "Morales", "Ortiz", "Reyes", "Castillo", "Mendoza"]
MATERIAS = ["Programación Orientada a Objetos", "Estructuras de Datos", "Bases de Datos", "Redes de Computadoras",
            "Ingeniería de Software", "Sistemas Operativos", "Cálculo I", "Álgebra Lineal",
            "Probabilidad y Estadística", "Inteligencia Artificial", "Arquitectura de Computadoras",
            "Sistemas Web I", "Programación Estructurada", "Sistemas Distribuidos", "Teoria Computación"]
GRUPOS = ["1A", "1B", "3A", "3B", "5A", "5B", "7A"]

@dataclass(frozen=True)
class Perfil:
    nombre: str
    peso: float
    mu0: float # media inicial de delta_min en una entrada
    sd: float # desviación estándar
    pendiente: float = 0.0  # cambio de la media por semana (tendencia gradual)
    salto: float = 0.0  # desplazamiento brusco de la media desde `semana_cambio`

# Estos perfiles solo son para caracterizar el posible comportamiento del docente basado en sus registros
PERFILES = [
    Perfil("puntual", 0.35, mu0=-4.0, sd=3.0),
    Perfil("tendiente_retraso", 0.20, mu0=5.0, sd=4.0),
    Perfil("erratico", 0.15, mu0=0.0, sd=9.0),
    Perfil("mejora_gradual", 0.10, mu0=7.0, sd=4.0, pendiente=-1.8),
    Perfil("deterioro_brusco", 0.20, mu0=-2.0, sd=4.0, salto=9.0),
]

AR_PHI = 0.3  # correlación entre registros consecutivos del mismo docente

# funciones aux
def sin_acentos(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")

def semestre_de(fecha: date) -> str:
    return f"{fecha.year}-{1 if fecha.month <= 6 else 2}"

def elegir_bloques(rng: random.Random, n: int) -> list[tuple[int, int]]:
    """n pares (dia_semana, indice_hora) sin bloques contiguos el mismo día."""
    candidatos = [(d, h) for d in range(5) for h in range(len(HORAS_INICIO))]
    rng.shuffle(candidatos)
    elegidos: list[tuple[int, int]] = []
    for d, h in candidatos:
        if any(d == d2 and abs(h - h2) < 2 for d2, h2 in elegidos):
            continue
        elegidos.append((d, h))
        if len(elegidos) == n:
            break
    return sorted(elegidos)

def cargar_distancias(ruta: str | None) -> list[float] | None:
    if not ruta:
        return None
    with open(ruta, encoding="utf-8") as f:
        valores = [float(l.strip()) for l in f if l.strip()]
    if not valores:
        raise SystemExit(f"{ruta} no contiene distancias")
    return valores

# funcion principal
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--docentes", type=int, default=20)
    p.add_argument("--semanas", type=int, default=6)
    p.add_argument("--inicio", type=date.fromisoformat, default=date(2026, 8, 31),
                   help="Lunes de la primera semana (AAAA-MM-DD)")
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--bloques-min", type=int, default=6, help="Bloques por semana, mínimo por docente")
    p.add_argument("--bloques-max", type=int, default=8, help="Bloques por semana, máximo por docente")
    p.add_argument("--distancias", help="Archivo con una distancia por línea (distancias reales de pares genuinos)")
    p.add_argument("--perfiles", help="CSV de salida con el perfil de comportamiento simulado de cada docente")
    p.add_argument("--salida", help="CSV de salida con todos los registros de asistencia simulados")
    p.add_argument("--reset", action="store_true", help="Borra antes los datos simulados previos")
    p.add_argument("--dry-run", action="store_true", help="Genera y resume, pero no guarda nada")
    a = p.parse_args()

    if a.inicio.weekday() != 0:
        raise SystemExit("--inicio debe ser un lunes")
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("Falta la variable de entorno DATABASE_URL")

    rng = random.Random(a.semilla)
    tz = ZoneInfo(os.environ.get("ZONA_HORARIA", "America/Ciudad_Juarez"))
    distancias_reales = cargar_distancias(a.distancias)
    semestre = semestre_de(a.inicio)
    fin = a.inicio + timedelta(weeks=a.semanas)

    # este es un generados especial para las distancias
    rng_dist = random.Random(a.semilla + 1)

    def distancia() -> float:
        if distancias_reales:
            return round(rng_dist.choice(distancias_reales), 4)
        return round(min(0.75, max(0.05, rng_dist.gauss(0.35, 0.10))), 4)

    engine = create_engine(url)
    with Session(engine) as s:
        sim = select(Docente.id).where(Docente.correo.like(f"%@{DOMINIO_SIM}"))
        if s.scalar(sim.limit(1)) is not None:
            if not a.reset:
                raise SystemExit("Ya hay docentes simulados. Usa --reset para reemplazarlos.")
            s.execute(delete(Asistencia).where(Asistencia.docente_id.in_(sim)))
            s.execute(delete(Embedding).where(Embedding.docente_id.in_(sim)))
            s.execute(delete(Horario).where(Horario.docente_id.in_(sim)))
            s.execute(delete(Docente).where(Docente.id.in_(sim)))
            s.flush()

        # Calendario: festivos dentro de la ventana + los que ya existan en la BD
        for f, motivo in FESTIVOS.items():
            if a.inicio <= f < fin and s.get(DiaNoLaborable, f) is None:
                s.add(DiaNoLaborable(fecha=f, motivo=motivo))
        s.flush()
        no_laborables = set(s.scalars(select(DiaNoLaborable.fecha)))

        n_ent = n_sal = n_aus = n_ret = 0
        suma_delta = 0.0
        perfiles_docentes: list[dict] = []
        registros_csv: list[dict] = []
        usados: set[str] = set()

        for i in range(1, a.docentes + 1):
            while True:
                nombre, apellido = rng.choice(NOMBRES), rng.choice(APELLIDOS)
                base = f"{sin_acentos(nombre)}.{sin_acentos(apellido)}".lower()
                if base not in usados:
                    usados.add(base)
                    break
            d = Docente(numero_empleado=f"{PREFIJO_EMPLEADO}{i:04d}", nombre=nombre, apellido=apellido,
                        correo=f"{base}{i}@{DOMINIO_SIM}")
            s.add(d)
            s.flush()

            # Los primeros docentes cubren cada perfil una vez; el resto, según los pesos.
            perfil = (PERFILES[i - 1] if i <= len(PERFILES)
                      else rng.choices(PERFILES, weights=[x.peso for x in PERFILES])[0])
            semana_cambio = rng.choice([2, 3]) if perfil.salto else None
            p_ausencia = rng.uniform(0.01, 0.08)
            n_bloques = rng.randint(a.bloques_min, a.bloques_max)

            bloques = elegir_bloques(rng, n_bloques)
            materias = rng.sample(MATERIAS, math.ceil(len(bloques) / 2))
            grupos = [rng.choice(GRUPOS) for _ in materias]
            horarios: dict[int, list[Horario]] = {k: [] for k in range(5)}
            for j, (dia, h) in enumerate(bloques):
                ini = time(HORAS_INICIO[h])
                fin_h = (datetime.combine(a.inicio, ini) + timedelta(minutes=DURACION_BLOQUE_MIN)).time()
                hor = Horario(docente_id=d.id, semestre=semestre, materia=materias[j // 2],
                              grupo=grupos[j // 2], dia_semana=dia, hora_inicio=ini, hora_fin=fin_h)
                s.add(hor)
                horarios[dia].append(hor)
            s.flush()

            ruido = 0.0
            for off in range(a.semanas * 7):
                fecha = a.inicio + timedelta(days=off)
                if fecha.weekday() > 4 or fecha in no_laborables:
                    continue
                semana = off // 7
                dia_bloques = sorted(horarios[fecha.weekday()], key=lambda x: x.hora_inicio)
                for k, hor in enumerate(dia_bloques):
                    if rng.random() < p_ausencia:
                        n_aus += 1
                        continue
                    mu = perfil.mu0 + perfil.pendiente * semana
                    if semana_cambio is not None and semana >= semana_cambio:
                        mu += perfil.salto
                    mu += {0: 1.5, 4: 1.0}.get(fecha.weekday(), 0.0) + (2.0 if k == 0 else 0.0)
                    ruido = AR_PHI * ruido + rng.gauss(0, perfil.sd * math.sqrt(1 - AR_PHI**2))
                    delta = round(min(50.0, max(-25.0, mu + ruido)), 2)
                    inicio_dt = datetime.combine(fecha, hor.hora_inicio, tzinfo=tz)
                    dist_e = distancia()
                    s.add(Asistencia(docente_id=d.id, horario_id=hor.id, fecha=fecha,
                                     tipo=TipoAsistencia.ENTRADA.value, distancia=dist_e, delta_min=delta,
                                     registrado_en=inicio_dt + timedelta(minutes=delta)))
                    registros_csv.append({"numero_empleado": d.numero_empleado, "materia": hor.materia,
                                          "grupo": hor.grupo, "hora_inicio": hor.hora_inicio.strftime("%H:%M"),
                                          "fecha": fecha.isoformat(),
                                          "tipo": TipoAsistencia.ENTRADA.value, "delta_min": delta,
                                          "distancia": dist_e,
                                          "registrado_en": (inicio_dt + timedelta(minutes=delta)).isoformat()})
                    n_ent += 1
                    suma_delta += delta
                    n_ret += delta > 10  # TOLERANCIA_MINUTOS por defecto
                    if rng.random() < 0.03:  # olvidó registrar la salida
                        continue
                    delta_s = round(min(15.0, max(-8.0, rng.gauss(1.0, 3.0))), 2)
                    fin_dt = datetime.combine(fecha, hor.hora_fin, tzinfo=tz)
                    dist_s = distancia()
                    s.add(Asistencia(docente_id=d.id, horario_id=hor.id, fecha=fecha,
                                     tipo=TipoAsistencia.SALIDA.value, distancia=dist_s, delta_min=delta_s,
                                     registrado_en=fin_dt + timedelta(minutes=delta_s)))
                    registros_csv.append({"numero_empleado": d.numero_empleado, "materia": hor.materia,
                                          "grupo": hor.grupo, "hora_inicio": hor.hora_inicio.strftime("%H:%M"),
                                          "fecha": fecha.isoformat(),
                                          "tipo": TipoAsistencia.SALIDA.value, "delta_min": delta_s,
                                          "distancia": dist_s,
                                          "registrado_en": (fin_dt + timedelta(minutes=delta_s)).isoformat()})
                    n_sal += 1

            perfiles_docentes.append({"numero_empleado": d.numero_empleado, "perfil": perfil.nombre, "mu0": perfil.mu0,
                           "sd": perfil.sd, "pendiente_semana": perfil.pendiente, "salto": perfil.salto,
                           "semana_cambio": semana_cambio if semana_cambio is not None else "",
                           "p_ausencia": round(p_ausencia, 3), "bloques_semana": len(bloques)})

        if a.dry_run:
            s.rollback()
        else:
            s.commit()

    if a.perfiles and not a.dry_run:
        with open(a.perfiles, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(perfiles_docentes[0]))
            w.writeheader()
            w.writerows(perfiles_docentes)
    if a.salida and not a.dry_run:
        with open(a.salida, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(registros_csv[0]))
            w.writeheader()
            w.writerows(registros_csv)

    total = n_ent + n_sal
    print(f"Semestre {semestre} | {a.inicio} a {fin - timedelta(days=1)} | semilla {a.semilla}"
          f"{' | DRY-RUN, no se guardó' if a.dry_run else ''}")
    print(f"Docentes: {a.docentes} | registros: {total} ({n_ent} entradas, {n_sal} salidas) "
          f"→ {total / a.docentes:.1f} por docente")
    print(f"Ausencias (sin fila): {n_aus} | delta medio de entradas: {suma_delta / max(n_ent, 1):+.2f} min | "
          f"entradas con más de 10 min de retraso: {100 * n_ret / max(n_ent, 1):.1f}%")
    for pf in PERFILES:
        print(f"  {pf.nombre:<18} {sum(v['perfil'] == pf.nombre for v in perfiles_docentes)} docentes")
    if a.perfiles and not a.dry_run:
        print(f"Perfiles simulados: {a.perfiles}")
    if a.salida and not a.dry_run:
        print(f"Asistencias simuladas: {a.salida} ({len(registros_csv)} filas)")

if __name__ == "__main__":
    main()