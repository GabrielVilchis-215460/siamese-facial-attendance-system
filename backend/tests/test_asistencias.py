"""Registro de asistencia: identificación, ventanas, AR-03/04/05/07/10. Sin PostgreSQL ni PyTorch."""
from __future__ import annotations
from datetime import date, datetime, time
from zoneinfo import ZoneInfo
import pytest
from sqlalchemy import func, select
from app.api.v1.Asistencia import service as svc
from app.utils.status import Estatus, clasificar
from app.models import Asistencia, DiaNoLaborable, Docente, Horario
from .conftest import ExtractorFalso, alta, capturas, png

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
    (-20, Estatus.ANTICIPADO), (-5.01, Estatus.ANTICIPADO), (-5, Estatus.PUNTUAL), (0, Estatus.PUNTUAL),
    (10, Estatus.PUNTUAL), (10.01, Estatus.CON_RETRASO), (45, Estatus.CON_RETRASO),
])
def test_clasificar_con_limites_inclusivos(delta, esperado):
    assert clasificar(delta) == esperado

# Entrada y salida
def test_entrada_puntual_guarda_delta_y_distancia(db, docente_id, ajustes):
    h = bloque(db, docente_id, 9, 11)
    a, d, hor = marcar(db, ajustes, a_las(8, 58))
    assert (a.tipo, a.delta_min, a.horario_id, a.fecha) == ("entrada", -2.0, h.id, LUNES)
    assert a.distancia < 0.05 and d.id == docente_id
    assert clasificar(a.delta_min) == Estatus.PUNTUAL

def test_entrada_anticipada_y_con_retraso(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    a, *_ = marcar(db, ajustes, a_las(8, 40))
    assert a.delta_min == -20.0 and clasificar(a.delta_min) == Estatus.ANTICIPADO

def test_entrada_con_retraso(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    a, *_ = marcar(db, ajustes, a_las(9, 15))
    assert a.delta_min == 15.0 and clasificar(a.delta_min) == Estatus.CON_RETRASO

def test_salida_despues_de_la_entrada(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    marcar(db, ajustes, a_las(9, 2))
    a, *_ = marcar(db, ajustes, a_las(11, 5))
    assert (a.tipo, a.delta_min) == ("salida", 5.0)

def test_salida_sin_entrada_no_se_registra(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    with pytest.raises(svc.SinBloqueActivo):  # ya cerró la entrada y no hubo entrada previa
        marcar(db, ajustes, a_las(10, 50))
    assert total(db) == 0

def test_entrada_fuera_de_ventana(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    with pytest.raises(svc.SinBloqueActivo) as e:
        marcar(db, ajustes, a_las(8, 20))  # la ventana abre 30 min antes
    assert "no hay una clase" in str(e.value).lower()
    assert total(db) == 0

def test_docente_sin_clases_hoy(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11, dia_semana=1)  # solo martes
    with pytest.raises(svc.SinBloqueActivo) as e:
        marcar(db, ajustes, a_las(9, 0))
    assert "no tiene clases" in str(e.value).lower()

# AR-03: registro único
def test_segundo_registro_conserva_el_primero(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    primero, *_ = marcar(db, ajustes, a_las(8, 58))
    with pytest.raises(svc.AsistenciaDuplicada) as e:
        marcar(db, ajustes, a_las(9, 30))
    assert e.value.existente.id == primero.id
    assert total(db) == 1 and db.scalar(select(Asistencia.delta_min)) == -2.0

def test_salida_repetida_es_duplicada(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11)
    marcar(db, ajustes, a_las(9, 0))
    marcar(db, ajustes, a_las(11, 0))
    with pytest.raises(svc.AsistenciaDuplicada):
        marcar(db, ajustes, a_las(11, 10))
    assert total(db) == 2

def test_consecutivos_salida_del_anterior_y_luego_entrada_del_siguiente(db, docente_id, ajustes):
    a = bloque(db, docente_id, 9, 11, materia="A")
    b = bloque(db, docente_id, 11, 13, materia="B")
    marcar(db, ajustes, a_las(9, 0))
    s, *_ = marcar(db, ajustes, a_las(10, 59, 30))
    assert (s.tipo, s.horario_id) == ("salida", a.id)
    with pytest.raises(svc.Antirebote) as e:  # 20 s después: aún dentro del antirebote
        marcar(db, ajustes, a_las(10, 59, 50))
    assert 0 < e.value.restante <= 60
    n, *_ = marcar(db, ajustes, a_las(11, 1))
    assert (n.tipo, n.horario_id, n.delta_min) == ("entrada", b.id, 1.0)

def test_consecutivos_pasada_la_hora_gana_la_entrada_del_siguiente(db, docente_id, ajustes):
    bloque(db, docente_id, 9, 11, materia="A")
    b = bloque(db, docente_id, 11, 13, materia="B")
    marcar(db, ajustes, a_las(9, 0))  # olvidó la salida de A
    n, *_ = marcar(db, ajustes, a_las(11, 2))
    assert (n.tipo, n.horario_id) == ("entrada", b.id)

# --------------------------------------------------------------------------- AR-01 / AR-07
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
    return cliente.post("/asistencias", files={"imagen": ("c.png", imagen, "image/png")})

def test_api_registra_entrada_y_la_lista(client, db, docente_id, hora_fija):
    bloque(db, docente_id, 9, 11)
    hora_fija(a_las(9, 12))
    r = foto(client)
    assert r.status_code == 201, r.text
    j = r.json()
    assert (j["tipo"], j["delta_min"], j["estatus"], j["materia"]) == ("entrada", 12.0, "Con retraso", "Bases de Datos")
    lista = client.get("/asistencias", params={"docente_id": docente_id}).json()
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