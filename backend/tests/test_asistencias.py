"""Registro de asistencia según el protocolo: AR-01, 03, 04, 05, 07, 10. Sin PostgreSQL ni PyTorch."""
from __future__ import annotations
from datetime import date, datetime, time
from zoneinfo import ZoneInfo
import pytest
from sqlalchemy import func, select
from app.api.v1.Asistencia import service as svc
from app.utils.status import Status, clasificar
from app.models import Asistencia, DiaNoLaborable, Docente, Horario
from .helpers import ExtractorFalso, alta, capturas, png

TZ = ZoneInfo("America/Ciudad_Juarez")
LUNES = date(2026, 12, 21)  # lunes del semestre 2026-2
ROSTRO = png((200, 120, 90))
OTRO = png((20, 200, 30))

def a_las(h: int, m: int = 0, s: int = 0, dia: date = LUNES) -> datetime:
    return datetime(dia.year, dia.month, dia.day, h, m, s, tzinfo=TZ)

def bloque(db, docente_id: int, ini: int, fin: int, dia_semana: int = 0, materia: str = "Bases de Datos") -> Horario:
    h = Horario(docente_id=docente_id, semestre="2026-2", materia=materia, grupo="3A",
                dia_semana=dia_semana, hora_inicio=time(ini), hora_fin=time(fin))
    db.add(h)
    db.commit()
    return h

@pytest.fixture
def docente_id(client) -> int:
    r = alta(client, capturas())
    assert r.status_code == 201, r.text
    return r.json()["id"]

def marcar(db, ajustes, ahora, imagen=ROSTRO):
    return svc.registrar_asistencia(db, imagen, ExtractorFalso(), ajustes, ahora=ahora)

def total(db) -> int:
    return db.scalar(select(func.count()).select_from(Asistencia))

# status (AR-05)
@pytest.mark.parametrize("delta, esperado", [
    (-20, Status.ANTICIPADO), (-5.01, Status.ANTICIPADO), (-5, Status.PUNTUAL), (0, Status.PUNTUAL),
    (10, Status.PUNTUAL), (10.01, Status.CON_RETRASO), (45, Status.CON_RETRASO),
    (None, Status.AUSENTE),
])
def test_clasificar_con_limites_inclusivos(delta, esperado):
    assert clasificar(delta) == esperado

def test_llegada_antes_del_inicio_se_liga_a_la_siguiente_actividad(db, docente_id, ajustes):
    h = bloque(db, docente_id, 9, 11)
    a, d, hor = marcar(db, ajustes, a_las(8, 58))
    assert (a.tipo, a.delta_min, a.horario_id, a.fecha) == ("entrada", -2.0, h.id, LUNES)
    assert a.distancia < 0.05 and d.id == docente_id
    assert clasificar(a.delta_min) == Status.PUNTUAL

def test_anticipado_y_con_retraso(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    bloque(db, docente_id, 13, 15)
    a, *_ = marcar(db, ajustes, a_las(8, 40))
    assert a.delta_min == -20.0 and clasificar(a.delta_min) == Status.ANTICIPADO
    b, *_ = marcar(db, ajustes, a_las(13, 15))
    assert b.delta_min == 15.0 and clasificar(b.delta_min) == Status.CON_RETRASO

def test_llegada_con_la_actividad_en_curso_mide_el_retraso(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    a, *_ = marcar(db, ajustes, a_las(10, 30))  # antes de abrir la ventana de salida
    assert a.delta_min == 90.0 and clasificar(a.delta_min) == Status.CON_RETRASO

def test_primera_marca_al_inicio_es_entrada(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    a, *_ = marcar(db, ajustes, a_las(9, 0))
    assert a.tipo == "entrada"

def test_termina_la_actividad_sin_registro_no_se_registra(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    with pytest.raises(svc.SinBloqueActivo) as e:
        marcar(db, ajustes, a_las(11, 0))  # fin exclusivo: la actividad ya concluyó
    assert "No hay una clase programada" in str(e.value)
    assert total(db) == 0

def test_docente_sin_actividades_hoy(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11, dia_semana=1)  # solo martes
    with pytest.raises(svc.SinBloqueActivo) as e:
        marcar(db, ajustes, a_las(9, 0))
    assert "no tiene clases programadas" in str(e.value)

# AR-03: registro único
def test_segundo_registro_conserva_el_primero(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    primero, *_ = marcar(db, ajustes, a_las(8, 58))
    with pytest.raises(svc.AsistenciaDuplicada) as e:
        marcar(db, ajustes, a_las(9, 30))
    assert e.value.existente.id == primero.id
    assert total(db) == 1 and db.scalar(select(Asistencia.delta_min)) == -2.0

def test_repetir_antes_del_inicio_tambien_es_duplicado(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    marcar(db, ajustes, a_las(8, 40))
    with pytest.raises(svc.AsistenciaDuplicada):
        marcar(db, ajustes, a_las(8, 45))
    assert total(db) == 1

def test_repetir_no_registra_la_siguiente_actividad(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    bloque(db, docente_id, 13, 15)
    marcar(db, ajustes, a_las(9, 5))
    with pytest.raises(svc.AsistenciaDuplicada):
        marcar(db, ajustes, a_las(9, 30))  # la actividad en curso ya tiene asistencia
    assert total(db) == 1

def test_cada_actividad_tiene_su_propio_registro(db, docente_id, ajustes):
    a = bloque(db, docente_id, 9, 11, materia="A")
    b = bloque(db, docente_id, 11, 13, materia="B")  # consecutivas
    x, *_ = marcar(db, ajustes, a_las(9, 0))
    y, *_ = marcar(db, ajustes, a_las(11, 0))  # a las 11:00 en punto ya es la actividad B
    assert (x.horario_id, y.horario_id, y.delta_min) == (a.id, b.id, 0.0)

# AR-01 / AR-07
def test_persona_desconocida_no_escribe_registro(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    with pytest.raises(svc.RostroNoReconocido) as e:
        marcar(db, ajustes, a_las(9, 0), imagen=OTRO)
    assert e.value.distancia > ajustes.umbral_distancia
    assert total(db) == 0

def test_docente_deshabilitado_no_se_reconoce(client, db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    r = alta(client, capturas(base=(20, 200, 30)), numero_empleado="E002", correo="otro@uni.mx")
    assert r.status_code == 201, r.text  # otro docente activo, con otro rostro
    db.get(Docente, docente_id).deshabilitar(a_las(8, 0))
    db.commit()
    with pytest.raises(svc.RostroNoReconocido):
        marcar(db, ajustes, a_las(9, 0))

def test_sin_rostros_registrados(db, ajustes):
    with pytest.raises(svc.SinRostrosRegistrados):
        marcar(db, ajustes, a_las(9, 0))

def test_dia_no_laborable(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    db.add(DiaNoLaborable(fecha=LUNES, motivo="Suspensión"))
    db.commit()
    with pytest.raises(svc.DiaNoLaborableError):
        marcar(db, ajustes, a_las(9, 0))
    assert total(db) == 0

def test_bloques_con_estatus_y_ausente(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11, materia="A")    # registrada con 3 min de retraso
    bloque(db, docente_id, 11, 13, materia="B")   # concluida sin registro -> Ausente
    bloque(db, docente_id, 17, 19, materia="C")   # aún no concluye -> pendiente
    marcar(db, ajustes, a_las(9, 3))
    r = svc.bloques_del_periodo(db, LUNES, LUNES, ajustes, ahora=a_las(15, 0))
    por_materia = {b.horario.materia: b for b in r}
    assert por_materia["A"].estatus == Status.PUNTUAL and por_materia["A"].asistencia.delta_min == 3.0
    assert por_materia["B"].estatus == Status.AUSENTE and por_materia["B"].asistencia is None
    assert por_materia["C"].estatus is None

def test_ausente_cuenta_hasta_que_termina_la_actividad(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    en_curso = svc.bloques_del_periodo(db, LUNES, LUNES, ajustes, ahora=a_las(10, 59))
    concluida = svc.bloques_del_periodo(db, LUNES, LUNES, ajustes, ahora=a_las(11, 0))
    assert en_curso[0].estatus is None and concluida[0].estatus == Status.AUSENTE

def test_ausentes_omiten_festivos_otros_dias_y_docentes_dados_de_baja(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)                  # lunes
    bloque(db, docente_id, 9, 11, dia_semana=1)    # martes
    martes = date(2026, 12, 22)
    db.add(DiaNoLaborable(fecha=martes, motivo="Suspensión"))
    db.commit()
    lunes2 = date(2026, 12, 28)
    r = svc.bloques_del_periodo(db, LUNES, lunes2, ajustes, ahora=a_las(20, 0, dia=lunes2))
    assert sorted(b.fecha for b in r) == [LUNES, lunes2]  # el martes festivo no cuenta
    assert all(b.estatus == Status.AUSENTE for b in r)
    db.get(Docente, docente_id).deshabilitar(a_las(12, 0, dia=LUNES))
    db.commit()
    r = svc.bloques_del_periodo(db, LUNES, lunes2, ajustes, ahora=a_las(20, 0, dia=lunes2))
    assert [b.fecha for b in r] == [LUNES]  # tras la baja ya no se le exige asistencia

@pytest.fixture
def hora_fija(monkeypatch):
    """Congela datetime.now() del servicio (AR-04: la hora la pone el servidor)."""
    def _fijar(dt: datetime):
        class Fijo(datetime):
            @classmethod
            def now(cls, tz=None):
                return dt.astimezone(tz) if tz else dt
        monkeypatch.setattr(svc, "datetime", Fijo)
    return _fijar

def foto(cliente, imagen=ROSTRO):
    return cliente.post("/api/v1/asistencias", files={"imagen": ("c.png", imagen, "image/png")})

def test_api_registra_y_lista(client, db, docente_id, hora_fija):
    bloque(db, docente_id, 9, 11)
    hora_fija(a_las(9, 12))
    r = foto(client)
    assert r.status_code == 201, r.text
    j = r.json()
    assert (j["tipo"], j["delta_min"], j["estatus"], j["materia"]) == ("entrada", 12.0, "Con retraso", "Bases de Datos")
    lista = client.get("/api/v1/asistencias", params={"docente_id": docente_id}).json()
    assert [x["id"] for x in lista] == [j["id"]]

def test_api_codigos_de_error(client, db, docente_id, hora_fija):
    bloque(db, docente_id, 9, 11)
    hora_fija(a_las(9, 0))
    r = foto(client, OTRO)
    assert r.status_code == 403 and r.json()["detail"]["codigo"] == "desconocido"
    assert foto(client).status_code == 201
    hora_fija(a_las(9, 30))
    r = foto(client)
    assert r.status_code == 409 and r.json()["detail"]["registro_existente"]["tipo"] == "entrada"
    hora_fija(a_las(14, 0))
    r = foto(client)
    assert r.status_code == 422 and r.json()["detail"]["codigo"] == "sin_bloque_activo"
    assert foto(client, b"no es una imagen").status_code == 422

def test_api_bloques_incluye_ausentes(client, db, docente_id, hora_fija):
    bloque(db, docente_id, 9, 11, materia="A")
    bloque(db, docente_id, 11, 13, materia="B")
    hora_fija(a_las(9, 0))
    assert foto(client).status_code == 201
    hora_fija(a_las(14, 0))
    r = client.get("/api/v1/asistencias/bloques", params={"desde": "2026-12-21", "hasta": "2026-12-21"})
    assert r.status_code == 200
    estatus = {b["materia"]: b["estatus"] for b in r.json()}
    assert estatus == {"A": "Puntual", "B": "Ausente"}
    assert client.get("/api/v1/asistencias/bloques", params={"desde": "2026-12-22", "hasta": "2026-12-21"}).status_code == 422

def test_salida_y_antirebote_en_bloques_consecutivos(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    siguiente = bloque(db, docente_id, 11, 13)
    marcar(db, ajustes, a_las(9))
    salida, *_ = marcar(db, ajustes, a_las(10, 59, 45))
    assert salida.tipo == "salida"
    with pytest.raises(svc.Antirebote):
        marcar(db, ajustes, a_las(11))
    entrada, *_ = marcar(db, ajustes, a_las(11, 0, 45))
    assert entrada.horario_id == siguiente.id and entrada.tipo == "entrada"
    assert total(db) == 3

def test_embedding_nan_no_identifica_al_primer_docente(client, db, docente_id, hora_fija, monkeypatch):
    import numpy as np

    bloque(db, docente_id, 9, 11)
    hora_fija(a_las(9))
    monkeypatch.setattr(ExtractorFalso, "embeddings", lambda self, lote: np.full((1, 3), np.nan))
    assert foto(client).status_code == 422
    assert total(db) == 0