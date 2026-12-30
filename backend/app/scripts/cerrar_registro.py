"""SCRUM-35. Prueba local del docente 1 (A-67) en el servicio SQLite."""
from __future__ import annotations
import argparse, base64, hashlib, json, math, os, secrets, sqlite3, subprocess, sys, time
from contextlib import closing
from datetime import datetime
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2]
COMPOSE = ["docker", "compose", "-f", str(BACKEND.parent / "docker-compose.dev.yml")]
MODULO = "app.scripts.cerrar_registro"
API = "http://127.0.0.1:8001"
RUTA = "/api/v1/docentes/1"
V1 = "modelo_siamesa-v1"
V2 = "modelo_siamesa-v1-yunet-2c2072a3297c4"
UMBRAL = 0.7143886089324951

def verificar(condicion, mensaje):
    if not condicion:
        raise ValueError(mensaje)

def historial():
    """Solo lectura. La firma se usa en memoria y se excluye del informe."""
    uri = (BACKEND / ".local/pruebas.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        docente = db.execute("SELECT numero_empleado, activo FROM docentes WHERE id=1").fetchone()
        verificar(docente == ("A-67", 1), "No se encontró al docente activo 1 / A-67 en SQLite.")
        filas = db.execute("SELECT id, modelo_version, vector, creado_en FROM embeddings "
                           "WHERE docente_id=1 ORDER BY creado_en, id").fetchall()
    resultados = []
    for i, version, raw, fecha in filas:
        v = json.loads(raw)
        norma = math.sqrt(math.fsum(x*x for x in v))
        if version in (V1, V2):
            verificar(len(v) == 128 and abs(norma-1) < 1e-5, f"Vector inválido en fila {i}.")
        resultados.append(dict(id=i, version=version, dimension=len(v), norma=norma, fecha=fecha,
                               firma=hashlib.sha256(raw.encode()).hexdigest()))
    verificar([r["id"] for r in resultados if r["version"] == V1][-1:] == [1],
              "La referencia V1 vigente no es el embedding 1 del diagnóstico.")
    return resultados

def controles(fotos, aj):
    """Solo devuelve controles si el detector real cuenta 0 y 2 en los JPEG finales."""
    import cv2
    import numpy as np
    from app.ml.detector import RostrosInvalidos
    from app.ml.preprocesamiento import decodificar, preparar_imagen, preparar_rgb

    def probar(rgb, cantidad):
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        verificar(ok, "Falló la codificación del control.")
        datos = buf.tobytes()
        try:
            preparar_imagen(datos, aj)
        except RostrosInvalidos as exc:
            if exc.cantidad == cantidad:
                return base64.b64encode(datos).decode("ascii")
        return None

    vacia = probar(np.zeros((320, 320, 3), np.uint8), 0)
    verificar(vacia, "No se pudo validar el control sin rostro.")
    for foto in fotos:
        _, cara, _ = preparar_rgb(decodificar(foto, aj), aj)
        for lado in (300, 240, 192):
            img = np.full((320, 640, 3), 90, np.uint8)
            p = (320-lado)//2
            for x in (p, p+320):
                img[p:p+lado, x:x+lado] = cv2.resize(cara, (lado, lado))
            doble = probar(img, 2)
            if doble:
                return [vacia, doble]
    raise ValueError("YuNet no confirmó dos rostros en el control. No se envió ese PUT.")

def interno(operacion):
    """Se ejecuta en el servicio pruebas con los pesos del participante."""
    if operacion == "historial":
        return historial()
    from dataclasses import replace
    import numpy as np
    from app.config.ajustes import get_ajustes
    from app.ml.extractor import get_extractor
    from app.scripts.comparar_preprocesamientos import calcular_referencia
    from app.scripts.visualizar_preprocesamiento import referencia

    aj = get_ajustes()
    verificar(aj.version_embedding == V2 and aj.umbral_distancia == UMBRAL,
              "La versión o el umbral difieren del CSV.")
    fotos = [base64.b64decode(s, validate=True) for s in json.load(sys.stdin.buffer)]
    red = get_extractor()
    for modo in ["central", "yunet"]:
        cfg = replace(aj, preprocesamiento=modo)
        ref, error = calcular_referencia(list(enumerate(fotos, 1)), cfg, red)
        verificar(ref is not None, str(error))
        if modo == "central" or operacion == "validar":
            _, actual = referencia(BACKEND / ".local/pruebas.sqlite3", 1, cfg.version_embedding)
            verificar(ref.shape == actual.shape == (128,) and np.allclose(ref, actual, atol=1e-5),
                      f"El promedio {modo} difiere de SQLite. Revisa las diez fotos y los pesos.")
    return controles(fotos, aj) if operacion == "controles" else []

def ejecutar(cmd, entrada=b""):
    proc = subprocess.run(cmd, input=entrada, stdout=subprocess.PIPE, timeout=300)
    if proc.returncode:
        raise RuntimeError(f"Falló {cmd[0]} con código {proc.returncode}.")
    return proc.stdout

def motor(operacion, fotos=()):
    data = json.dumps([base64.b64encode(b).decode("ascii") for b in fotos]).encode()
    cmd = COMPOSE + ["exec", "-T", "pruebas", "python", "-m", MODULO, "--interno", operacion]
    return json.loads(ejecutar(cmd, data))

def api(ruta, fotos=None):
    # Sin archivos temporales ni redirecciones. Un PUT nunca se reintenta automáticamente.
    cmd = ["curl.exe" if os.name == "nt" else "curl", "-q", "-sS", "--noproxy", "*",
           "--max-time", "240", "--write-out", "\n%{http_code}", API + ruta]
    cuerpo = bytearray()
    if fotos:
        borde = secrets.token_hex(24)
        cmd += ["-X", "PUT", "-H", f"Content-Type: multipart/form-data; boundary={borde}",
                "--data-binary", "@-"]
        for i, foto in enumerate(fotos, 1):
            cuerpo += (f'--{borde}\r\nContent-Disposition: form-data; name="imagenes"; '
                       f'filename="{i}.jpg"\r\nContent-Type: image/jpeg\r\n\r\n').encode()
            cuerpo += foto + b"\r\n"
        cuerpo += f'--{borde}--\r\n'.encode()
    datos, status = ejecutar(cmd, bytes(cuerpo)).rsplit(b"\n", 1)
    return int(status), json.loads(datos)

def entorno():
    codigo, e = api("/api/entorno")
    requerido = dict(base="sqlite", entorno="pruebas", almacenamiento="archivo",
                     preprocesamiento="yunet", version_embedding=V2)
    verificar(codigo == 200 and all(e.get(k) == v for k, v in requerido.items()),
              "Se requiere el servicio pruebas en 8001 con SQLite, YuNet y la versión del CSV.")

def comprobar(filas):
    entorno()
    codigo, d = api(RUTA)
    verificar(codigo == 200 and d.get("id") == 1 and d.get("numero_empleado") == "A-67"
              and d.get("activo") is True, "El docente 1 / A-67 no está activo en la API.")
    existe = any(r["version"] == V2 for r in filas)
    verificar(d.get("rostro_registrado") is existe, "La API y SQLite discrepan sobre V2.")
    return existe

def capturas():
    carpeta = BACKEND / "pruebas/registro"
    rutas = sorted((p for p in carpeta.iterdir() if p.is_file() and p.suffix.lower()
                    in {".jpg", ".jpeg", ".png"}), key=lambda p: p.name.casefold())
    verificar(len(rutas) == 10 and all(0 < p.stat().st_size <= 5242880 for p in rutas),
              "Usa las 10 fotos de registro originales, de hasta 5 MiB cada una.")
    fotos = [p.read_bytes() for p in rutas]
    verificar(len(set(fotos)) == 10, "Hay copias exactas entre las fotos del registro.")
    return fotos

def prueba(args, registrar):
    entorno()
    previo = motor("historial")
    existe = comprobar(previo)
    registrar(f"GET /api/entorno y GET {RUTA} · HTTP 200 · SQLite, YuNet, docente activo.")
    registrar(f"Filas iniciales de embeddings = {len(previo)}. V2 presente = {existe}.")
    fotos = capturas()
    operacion = "controles" if args.negativas else "preparar"
    casos = motor(operacion, fotos)
    registrar("Las diez fotos reproducen V1. El servicio pudo calcular el promedio V2.")
    for control, texto in zip(casos, ["ningún rostro", "2 rostros"]):
        verificar(comprobar(previo) == existe, "Cambio de estado inesperado.")
        codigo, obj = api(RUTA + "/rostro", fotos[:9] + [base64.b64decode(control)])
        verificar(motor("historial") == previo, "Un control negativo alteró el historial.")
        verificar(codigo == 422, f"Se esperaba 422 en el control de {texto}. HTTP {codigo}.")
        detalle = obj.get("detail")
        problemas = detalle.get("imagenes", {}) if isinstance(detalle, dict) else {}
        verificar(set(problemas) == {"10"} and texto in problemas["10"],
                  f"El rechazo no corresponde a la captura de control con {texto}.")
        registrar(f"PUT {RUTA}/rostro · HTTP 422 · Detección en foto 10 = {texto}. Historial intacto.")
    if not existe:
        verificar(args.guardar, "V2 aún no está guardada. Para registrarla usa --guardar.")
        verificar(not comprobar(previo) and motor("historial") == previo,
                  "El historial cambió antes del guardado. Revisa SQLite.")
        codigo, obj = api(RUTA + "/rostro", fotos)
        registrar(f"PUT {RUTA}/rostro · Diez capturas válidas · HTTP {codigo}.")
        verificar(codigo == 200 and obj.get("docente_id") == 1 and obj.get("modelo_version") == V2
                  and obj.get("dimension") == 128, "Revisa la respuesta y el estado antes de repetir.")
    else:
        registrar("Se omitió el PUT de alta de V2 porque ya había una referencia de esta versión.")
    actual = motor("historial")
    nuevas = [r for r in actual if r not in previo]
    verificar(all(r in actual for r in previo) and len(nuevas) == int(not existe)
              and all(r["version"] == V2 for r in nuevas) and comprobar(actual),
              "El historial resultante o la versión activa no coincide con lo esperado.")
    registrar("V1 y el historial previo se conservaron. GET del docente con rostro_registrado=true.")
    if args.reiniciar:
        ejecutar(COMPOSE + ["restart", "pruebas"])
        for intento in range(45):
            try:
                entorno()
                break
            except (OSError, RuntimeError, ValueError):
                if intento == 44:
                    raise RuntimeError("La API no quedó disponible después del reinicio.")
                time.sleep(1)
        verificar(motor("historial") == actual and comprobar(actual), "Falló la persistencia.")
        registrar("Tras reiniciar pruebas, se conservaron todas las filas y V2 continuó activa.")
    motor("validar", fotos)
    registrar("Ambos promedios recalculados coinciden con los vigentes en SQLite.")
    for r in actual:
        registrar(f"Embedding {r['id']} · {r['version']} · {r['dimension']} dimensiones · "
                  f"norma L2 {r['norma']:.10f}.")
    registrar("Comprobaciones solicitadas completadas.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guardar", action="store_true", help="Añadir V2 si aún no existe.")
    parser.add_argument("--negativas", action="store_true", help="Probar dos PUT con controles inválidos.")
    parser.add_argument("--reiniciar", action="store_true", help="Reiniciar solo pruebas y revisar persistencia.")
    parser.add_argument("--interno", choices=["historial","controles","preparar","validar"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.interno:
        print(json.dumps(interno(args.interno), allow_nan=False))
        return
    fecha = datetime.now().astimezone()
    base = Path(os.getenv("LOCALAPPDATA") or Path.home() / ".local/share") / "AsistenciaDocente"
    base.mkdir(parents=True, exist_ok=True)
    ruta = base / f"SCRUM-35-registro-{fecha:%Y%m%d-%H%M%S-%f}.md"
    print("Evidencia local:", ruta, flush=True)
    with ruta.open("x", encoding="utf-8") as archivo:
        print("# SCRUM-35 · Persistencia de V2\n\n" + fecha.isoformat() + "\n", file=archivo)
        def registrar(texto):
            print(texto, flush=True)
            print("- " + texto, file=archivo, flush=True)
        try:
            prueba(args, registrar)
        except Exception as exc:
            registrar("Comprobación interrumpida. " + str(exc))
            raise SystemExit(1) from exc

if __name__ == "__main__":
    main()