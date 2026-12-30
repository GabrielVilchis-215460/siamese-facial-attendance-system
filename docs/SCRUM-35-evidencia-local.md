# SCRUM-35 · Evidencia de pruebas locales

**Registro de docentes, extracción y almacenamiento del embedding promedio**  
Sesión de referencia del 29 de diciembre de 2026 · Ciudad Juárez · Windows PowerShell · FastAPI

**Cierre funcional local verificado.** La suite ampliada pasó las 71 pruebas en 10.85 segundos. El embedding 2 recuperado de SQLite reprodujo las 16 distancias de YuNet a seis decimales y todas las decisiones del ensayo en memoria. Véase la sección 10.

**Alta inicial.** El alta con diez capturas de webcam creó al docente `A-67` en SQLite. El listado devolvió un único docente con `rostro_registrado=true`. La consulta directa a la base mostró un embedding de **128 dimensiones**, con norma L2 **1.0000000143425998**. El registro persistió tras reiniciar el servicio.

| Qué se comprobó | Resultado | Evidencia |
|---|---|---|
| Aislamiento del entorno local | SQLite en archivo, puerto 8001 | Respuesta de `GET /api/entorno` |
| Alta y listado | Docente 1 activo, con rostro registrado | Cuerpos JSON de POST y GET |
| Duplicados y cantidad de capturas | Dos conflictos y un rechazo por cantidad | Confirmación manual del bloque de pruebas |
| Extracción y almacenamiento | Un vector con norma próxima a 1 | Lectura directa de SQLite |
| Consultas genuinas V1 | 12 aceptadas de 13 válidas | Scripts locales sobre V1 |
| Consultas de otra identidad V1 | 3 rechazadas de 3 válidas | Scripts locales sobre V1 |
| Comparación con YuNet | 15/16 aciertos con V1 y 16/16 con V2 | CSV y capturas del diagnóstico, sección 8 |
| Persistencia de YuNet | Dos controles rechazados sin cambios, una inserción y dos referencias verificadas tras reiniciar | Ejecución local, sección 9 |
| Suite inicial | 54 aprobadas en el entorno virtual y 54 en el contenedor | Confirmación manual de dos ejecuciones de la misma suite |

## 1. Cómo interpretar la evidencia

- **Salida conservada** indica que se dispone del cuerpo de respuesta, la línea de consola o una captura de pantalla. Las llamadas históricas de `curl.exe` sin `-i` muestran el cuerpo. En esos casos, el código HTTP de la tabla corresponde al contrato de la API y no a una cabecera capturada.
- **Confirmación manual** indica que se reportó que la salida coincidió con lo esperado. No se reconstruyen cuerpos JSON ausentes.
- **Ejecución independiente** identifica pruebas posteriores con datos de control y pesos de ensayo. Se documentan en el apéndice y se excluyen de las métricas de reconocimiento.

Los comandos de reproducción están adaptados para ejecutarse desde `backend`. La evidencia distingue el primer ensayo en el puerto 8000 de las pruebas aisladas posteriores. El documento omite fotografías, vectores y credenciales.

## 2. Primer ensayo en la API habitual

Se utilizaron diez selfies de años anteriores seleccionadas al azar. El número de empleado fue `A-67`. Esta prueba antecede al aislamiento con SQLite. **No es necesario repetirla sobre PostgreSQL.**

| Caso | Solicitud a `localhost:8000` | HTTP de referencia | Resultado observado |
|---|---|---:|---|
| A01 | `POST /docentes` | 404 | Ruta sin el prefijo de la API. La lista de fotos aún no se había preparado en el fragmento de consola. |
| A02 | `POST /api/v1/docentes` | 422 | Con la lista de imágenes preparada, el servicio señaló las posiciones 4 y 8 por inconsistencia con el promedio. |
| A03 | Alta posterior con algunas imágenes repetidas | — | La captura de la base muestra un vector del docente 41. No se conservó la respuesta HTTP del alta. |

**A01 · Cuerpo de respuesta**

```json
{"detail":"Not Found"}
```

**A02 · Cuerpo de respuesta**

```json
{"detail":{"mensaje":"Algunas capturas no corresponden al mismo rostro que el resto (distancia al promedio mayor a 0.7143886089324951)","imagenes":[4,8]}}
```

**A03 · Captura de la consulta en PostgreSQL**

| docente_id | modelo_version | dims | norma |
|---:|---|---:|---:|
| 41 | modelo_siamesa-v1 | 128 | 0,9999999472 |

Repetir capturas cambia el peso de cada foto en el promedio. Este ensayo aporta evidencia de almacenamiento. Se excluyó de la evaluación posterior. Las posiciones 4 y 8 se refieren al orden del envío inicial y no permiten identificar archivos de las consultas posteriores.

## 3. Entorno aislado y configuración del modelo

```powershell
curl.exe http://localhost:8001/api/entorno
```

```json
{"entorno":"pruebas","base":"sqlite","almacenamiento":"archivo"}
```

La respuesta corresponde a la versión probada. La ampliación con YuNet agrega los campos `preprocesamiento` y `version_embedding`. La base del contenedor de pruebas está en `/app/.local/pruebas.sqlite3`.

```powershell
docker compose -f ..\docker-compose.dev.yml exec pruebas ls -lh /app/ai
docker compose -f ..\docker-compose.dev.yml exec pruebas python -c "from app.config.ajustes import get_ajustes; print(get_ajustes())"
```

| Parámetro observado | Valor |
|---|---|
| Checkpoint | `/app/ai/modelo_siamesa-v1.pt`, 43 M según `ls -lh` |
| Calibración | `/app/ai/umbral_final.json`, 66 bytes |
| Versión | `modelo_siamesa-v1` |
| Entrada | RGB de 160 × 160 px, media 0.5 y desviación 0.5 |
| Recorte V1 | Cuadrado de lado 0.8 del lado menor, centrado en (0.5, 0.5) |
| Normalización de embeddings | Activada |
| Umbral de distancia euclidiana | 0.7143886089324951 |
| Requisitos de alta | 10 imágenes, máximo 5 242 880 bytes por archivo, mínimo 200 px por lado |
| Antirrebote y zona horaria | 60 segundos, `America/Ciudad_Juarez` |

## 4. Pruebas de registro con curl.exe

Todas las rutas de esta sección usan `http://localhost:8001`. Para el alta se tomaron diez capturas nuevas con webcam.

| Caso | Método y ruta | Entrada o condición | HTTP de referencia | Resultado | Respaldo |
|---|---|---|---:|---|---|
| P00 | `GET /api/v1/docentes` | Antes del alta | 200 | `[]` | Salida conservada |
| P01 | `POST /api/v1/docentes` | A-67, diez JPG | 201 | Docente 1 creado con rostro registrado | Salida conservada |
| P01-L | `GET /api/v1/docentes` | Después del alta | 200 | El listado contiene únicamente al docente 1 | Salida conservada |
| P02 | `POST /api/v1/docentes` | Mismo número y correo | 409 | Alta duplicada rechazada | Confirmación manual |
| P03 | `POST /api/v1/docentes` | A-68, mismo correo | 409 | Correo duplicado rechazado | Confirmación manual |
| P04 | `POST /api/v1/docentes` | A-69, otro correo y nueve JPG | 422 | Cantidad insuficiente rechazada | Confirmación manual |
| P05 | `GET /api/v1/docentes` | Tras reiniciar `pruebas` | 200 | Se conservó el único registro | Confirmación manual |

**P01 · Respuesta del alta**

```json
{"id":1,"numero_empleado":"A-67","nombre":"Gabriel","apellido":"Vilchis","correo":"gabriel@example.com","activo":true,"creado_en":"2026-12-30T00:27:13","deshabilitado_en":null,"rostro_registrado":true}
```

**P01-L · Listado posterior**

```json
[{"id":1,"numero_empleado":"A-67","nombre":"Gabriel","apellido":"Vilchis","correo":"gabriel@example.com","activo":true,"creado_en":"2026-12-30T00:27:13","deshabilitado_en":null,"rostro_registrado":true}]
```

Se conserva `creado_en` tal como llegó. La cadena carece de sufijo de zona horaria.

### Comandos para reproducir P00 a P05

Ejecutar desde `backend` en PowerShell. El bloque requiere una base de pruebas vacía para reproducir el alta inicial. Si ya existe el docente 1, se detiene antes de escribir. Para inspeccionar la base existente, ir directamente a la sección 5. No hace falta eliminar el volumen.

```powershell
$api = 'http://localhost:8001'
$entorno = Invoke-RestMethod "$api/api/entorno" -ErrorAction Stop
if ($entorno.entorno -ne 'pruebas' -or $entorno.base -ne 'sqlite' -or $entorno.almacenamiento -ne 'archivo') {
    throw 'Se esperaba el entorno de pruebas con SQLite en archivo'
}
if ($entorno.preprocesamiento -and $entorno.preprocesamiento -ne 'central') {
    throw 'Esta serie corresponde a V1 con recorte central'
}
$lista = curl.exe -fsS "$api/api/v1/docentes"
$lista
if ($LASTEXITCODE -ne 0 -or $lista.Trim() -ne '[]') { throw 'Revisa la base. No se repetirá el alta' }

$imagenes = @(Get-ChildItem .\pruebas\registro\*.jpg -File | Sort-Object Name)
if ($imagenes.Count -ne 10) { throw 'Selecciona diez capturas de registro' }
$fotos = @()
foreach ($foto in $imagenes) { $fotos += @('-F', "imagenes=@$($foto.FullName)") }
$nueve = $fotos[0..17]
$datos = @('-F','nombre=Gabriel','-F','apellido=Vilchis','-F','correo=gabriel@example.com')
curl.exe -i -X POST "$api/api/v1/docentes" -F "numero_empleado=A-67" @datos @fotos
curl.exe -i "$api/api/v1/docentes"
curl.exe -i -X POST "$api/api/v1/docentes" -F "numero_empleado=A-67" @datos @fotos
curl.exe -i -X POST "$api/api/v1/docentes" -F "numero_empleado=A-68" @datos @fotos
curl.exe -i -X POST "$api/api/v1/docentes" -F "numero_empleado=A-69" -F "nombre=Prueba" -F "apellido=Registro" -F "correo=prueba@example.com" @nueve

docker compose -f ..\docker-compose.dev.yml restart pruebas
curl.exe -i --retry 10 --retry-connrefused --retry-delay 1 "$api/api/v1/docentes"
```

En la primera ejecución se corrigieron dos problemas de ruta de PowerShell. Desde `backend`, anteponer otro `backend` a la carpeta de fotos buscaba `backend\backend`. El archivo de Compose está un nivel arriba. Ambos errores ocurrieron antes de que se ejecutara la operación esperada.

## 5. Comprobación directa del embedding

Esta lectura se ejecuta en el contenedor con SQLite en modo de solo lectura. Muestra dimensiones y norma, sin imprimir los componentes del vector.

```powershell
docker compose -f ..\docker-compose.dev.yml exec pruebas python -c "import sqlite3, json, numpy as np; db=sqlite3.connect('file:/app/.local/pruebas.sqlite3?mode=ro',uri=True); rows=db.execute('SELECT docente_id, modelo_version, vector FROM embeddings').fetchall(); [print('Docente:', i, '| Modelo:', m, '| Dimensiones:', len(json.loads(v)), '| Norma:', np.linalg.norm(json.loads(v))) for i,m,v in rows]"
```

**Salida registrada tras el alta V1**

```text
Docente: 1 | Modelo: modelo_siamesa-v1 | Dimensiones: 128 | Norma: 1.0000000143425998
```

La diferencia absoluta respecto de 1 es aproximadamente `1.43 × 10⁻⁸`, compatible con el redondeo de punto flotante. Esta medición verifica la dimensión y la normalización del vector persistido. Para comprobar el promedio elemento por elemento habría que recalcularlo con las mismas diez imágenes y los mismos pesos.

## 6. Verificación local 1 a 1 con el modelo entrenado

Estas consultas usaron el script de Python, separado de las llamadas HTTP. Se comparó cada captura con el embedding 1 del docente 1, versión `modelo_siamesa-v1`. Se acepta cuando la distancia euclidiana es menor o igual a `0.7143886089324951`. El script mostró el umbral redondeado a `0.7143886`.

```powershell
python -m app.scripts.comparar_consultas --docente 1 --carpeta pruebas/consulta
python -m app.scripts.comparar_consultas --docente 1 --carpeta pruebas/yo
python -m app.scripts.comparar_consultas --docente 1 --carpeta pruebas/otra
```

| Grupo | Archivos | Válidas | Aceptadas | Rechazadas | Inválidas | Copias omitidas | Mínima | Media | Máxima |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Webcam, misma persona | 5 | 5 | 5 | 0 | 0 | 0 | 0.176612 | 0.261289 | 0.402030 |
| Fotos históricas, misma persona | 10 | 8 | 7 | 1 | 0 | 2 | 0.145955 | 0.410980 | 0.751541 |
| Otra persona | 4 | 3 | 0 | 3 | 1 | 0 | 0.920442 | 1.137137 | 1.300341 |
| **Total** | **19** | **16** | **12** | **4** | **1** | **2** | — | — | — |

### Detalle de los 19 archivos

| Carpeta | Archivo | Distancia | Decisión |
|---|---|---:|---|
| consulta | `1.jpg` | 0.232993 | Aceptada |
| consulta | `02.jpg` | 0.263420 | Aceptada |
| consulta | `03.jpg` | 0.176612 | Aceptada |
| consulta | `04.jpg` | 0.231393 | Aceptada |
| consulta | `05.jpg` | 0.402030 | Aceptada |
| yo | `20230710_171110_HDR.jpg` | 0.751541 | Rechazada |
| yo | `20230806_173157_HDR - copia (2).jpg` | 0.145955 | Aceptada |
| yo | `20230806_173157_HDR - copia.jpg` | — | Copia exacta omitida |
| yo | `20230806_173157_HDR.jpg` | — | Copia exacta omitida |
| yo | `20230813_183112.jpg` | 0.192526 | Aceptada |
| yo | `20230910_180756.jpg` | 0.482378 | Aceptada |
| yo | `20230910_180822.jpg` | 0.308033 | Aceptada |
| yo | `20231123_100211.jpg` | 0.642691 | Aceptada |
| yo | `20231231_175634.jpg` | 0.368422 | Aceptada |
| yo | `20231231_175648.jpg` | 0.396298 | Aceptada |
| otra | `images (1).jpg` | 1.300341 | Rechazada |
| otra | `images (2).jpg` | 1.190630 | Rechazada |
| otra | `images (3).jpg` | 0.920442 | Rechazada |
| otra | `images.jpg` | — | Inválida, lado menor inferior a 200 px |

### Revisión de los dos casos destacados

- **Falso rechazo.** `20230710_171110_HDR.jpg` quedó aproximadamente 0.037152 por encima del umbral. El participante reportó un dedo sobre la parte superior del ojo izquierdo. La oclusión es una posible explicación. El recorte de la captura de pantalla fue intencional y no permite deducir que el sistema haya cortado el rostro.
- **Rechazo correcto más cercano al umbral.** `images (3).jpg` quedó 0.206053 por encima. La vista de diagnóstico muestra una imagen de 240 × 240 px, un recorte central de 192 × 192 px y una entrada RGB de 160 × 160 px.

## 7. Resultados descriptivos y límites

Se consideró positiva la identidad registrada. Entre las 16 comparaciones válidas, la distribución fue la siguiente.

| Identidad declarada | Aceptada | Rechazada | Total |
|---|---:|---:|---:|
| Misma persona | 12 verdaderos positivos | 1 falso negativo | 13 |
| Otra persona | 0 falsos positivos | 3 verdaderos negativos | 3 |

| Métrica | Cálculo | Valor observado |
|---|---:|---:|
| Exactitud | 15/16 | 93.75 % |
| Precisión de las aceptaciones | 12/12 | 100 % |
| Sensibilidad | 12/13 | 92.31 % |
| F1 | 24/25 | 96.00 % |
| Tasa de falsa aceptación (FAR) | 0/3 | 0 % |
| Tasa de falso rechazo (FRR) | 1/13 | 7.69 % |

**Alcance.** Son ensayos funcionales con un docente inscrito y una sola identidad externa. Las fotos de una misma persona no constituyen participantes independientes. Observar cero falsas aceptaciones en tres intentos no permite estimar una FAR poblacional de cero. La prueba tampoco evalúa identificación 1 a N, detección de vida, marcación en horario ni una comparación formal entre arquitecturas.

Se mantiene el umbral original. Para comparar V1 y V2 se deben usar las mismas fotos de alta y de consulta, calcular un promedio por método y reportar por separado las capturas sin detección y con múltiples rostros. Las cifras de esta sección corresponden solo a V1.

## 8. Comparación de V1 y V2 con el modelo entrenado

**Resultado de la sesión del 29 de diciembre a las 19:28, hora de Ciudad Juárez.** YuNet recuperó la única consulta genuina rechazada por V1 y conservó los tres rechazos de la otra identidad. Solo cambió una de las 16 decisiones. La consulta externa más cercana quedó a 0.040337 del umbral con V2.

### Método y trazabilidad

Se ejecutó el siguiente comando desde `backend` con el servicio de pruebas activo.

```powershell
python -m app.scripts.visualizar_preprocesamiento --comparar --docente 1 --abrir
```

| Parámetro | Valor de la ejecución |
|---|---|
| Fecha y hora del CSV | `2026-12-29T19:28:05-07:00` |
| Docente y embedding de control | 1 y 1 |
| Pesos de la siamesa | `modelo_siamesa-v1` para ambos métodos |
| Identificador de configuración V2 | `modelo_siamesa-v1-yunet-2c2072a3297c4` |
| Referencias | Dos promedios en memoria, uno por método, con las mismas 10 fotos |
| V1 | Recorte central del 80 % del lado menor |
| V2 | YuNet a 320 × 320 px, confianza mínima 0.80, margen del 20 % por lado cuando cabe |
| Entrada y regla de aceptación | 160 × 160 px, distancia euclidiana ≤ 0.7143886089324951 |
| Archivo fuente | `distancias.csv`, 19 filas de datos |
| SHA-256 del CSV | `6524820ff07ea372ed9a9f8c1fe70a7cf166a6b29c6b24055e39edfd0fadf189` |

El lector de SQLite usó la referencia V1 como control. El CSV registró `avisos=[]` y las 16 distancias V1 coinciden a seis decimales con la sesión anterior. El primer archivo de webcam figura como `1.jpg` en el registro anterior y `01.jpg` en el CSV. Se conserva el nombre informado en cada sesión.

OpenCV emitió la advertencia `setPreferableTarget Targets are not supported by the new graph engine for now`. La ejecución terminó y generó distancias para todos los pares válidos. El campo de avisos del CSV corresponde a las comprobaciones del comparador. La advertencia de OpenCV salió por consola.

**Cobertura.** Se obtuvieron 16 pares válidos de 19 archivos. Los dos duplicados y la imagen inferior al tamaño mínimo se excluyeron en ambos métodos. YuNet detectó exactamente un rostro en las 16 consultas que llegaron al detector. En este lote no hubo consultas con cero o varios rostros. El diagnóstico no escribió en SQLite ni registró asistencia.

### Resultados por grupo

Las medias y diferencias se calcularon con la precisión completa del CSV y se redondearon al final. Una distancia menor favorece a la identidad registrada. Para otra identidad interesa que la distancia se mantenga por encima del umbral.

| Grupo | Media V1 | Media V2 | Cambio medio V2 − V1 | Aciertos V1 | Aciertos V2 |
|---|---:|---:|---:|---:|---:|
| Webcam | 0.261289 | 0.207094 | -0.054195 | 5/5 | 5/5 |
| Selfies históricas | 0.410980 | 0.380973 | -0.030007 | 7/8 | 8/8 |
| Todas las genuinas | 0.353407 | 0.314097 | -0.039310 | 12/13 | 13/13 |
| Otra identidad | 1.137137 | 0.981065 | -0.156072 | 3/3 | 3/3 |

La distancia disminuyó en 7 de las 13 consultas genuinas y aumentó en las otras 6. Entre las tres consultas externas hubo dos distancias menores y una mayor. La mejora de la media genuina no se repitió en todas las fotos.

| Métrica sobre pares válidos | V1 central | V2 YuNet |
|---|---:|---:|
| Aceptaciones genuinas | 12/13 | 13/13 |
| Rechazos correctos de otra identidad | 3/3 | 3/3 |
| Tasa de falso rechazo | 1/13 (7.69 %) | 0/13 (0 %) |
| Tasa de falsa aceptación | 0/3 (0 %) | 0/3 (0 %) |
| Exactitud | 15/16 (93.75 %) | 16/16 (100 %) |
| Precisión | 12/12 (100 %) | 13/13 (100 %) |
| Sensibilidad | 12/13 (92.31 %) | 13/13 (100 %) |
| F1 | 96.00 % | 100 % |

### Comparación por archivo

El cambio es la distancia V2 menos la distancia V1. Las dos copias y la imagen inválida se detallan en la sección 6.

| Grupo | Archivo | V1 | V2 | Cambio | Decisión V1 → V2 |
|---|---|---:|---:|---:|---|
| consulta | `01.jpg` | 0.232993 | 0.123160 | -0.109833 | Aceptada → Aceptada |
| consulta | `02.jpg` | 0.263420 | 0.301388 | +0.037969 | Aceptada → Aceptada |
| consulta | `03.jpg` | 0.176612 | 0.261592 | +0.084979 | Aceptada → Aceptada |
| consulta | `04.jpg` | 0.231393 | 0.188102 | -0.043290 | Aceptada → Aceptada |
| consulta | `05.jpg` | 0.402030 | 0.161227 | -0.240802 | Aceptada → Aceptada |
| yo | `20230710_171110_HDR.jpg` | 0.751541 | 0.498951 | -0.252590 | Rechazada → Aceptada |
| yo | `20230806_173157_HDR - copia (2).jpg` | 0.145955 | 0.338928 | +0.192973 | Aceptada → Aceptada |
| yo | `20230813_183112.jpg` | 0.192526 | 0.221765 | +0.029239 | Aceptada → Aceptada |
| yo | `20230910_180756.jpg` | 0.482378 | 0.504037 | +0.021659 | Aceptada → Aceptada |
| yo | `20230910_180822.jpg` | 0.308033 | 0.360770 | +0.052737 | Aceptada → Aceptada |
| yo | `20231123_100211.jpg` | 0.642691 | 0.422900 | -0.219791 | Aceptada → Aceptada |
| yo | `20231231_175634.jpg` | 0.368422 | 0.353262 | -0.015160 | Aceptada → Aceptada |
| yo | `20231231_175648.jpg` | 0.396298 | 0.347174 | -0.049124 | Aceptada → Aceptada |
| otra | `images (1).jpg` | 1.300341 | 0.923998 | -0.376342 | Rechazada → Rechazada |
| otra | `images (2).jpg` | 1.190630 | 1.264472 | +0.073842 | Rechazada → Rechazada |
| otra | `images (3).jpg` | 0.920442 | 0.754726 | -0.165716 | Rechazada → Rechazada |

### Qué explican los recortes

- **Selfie del 10 de julio de 2023.** En `20230710_171110_HDR.jpg` el lado pasó de 1536 a 1684 px. La distancia bajó de 0.751541 a 0.498951 y quedó 0.215437 por debajo del umbral. Cambiaron tanto el recorte de la consulta como el promedio de registro. El ensayo no aísla el efecto de la oclusión reportada.
- **Recorte desplazado hacia arriba.** En `images (2).jpg`, el inicio vertical pasó de 112 a 0 px y el lado de 395 a 389 px. El encuadre V2 conserva mejor la parte superior del rostro. La distancia subió de 1.190630 a 1.264472. Ambas versiones rechazaron la consulta.
- **Menor margen de rechazo.** En `images (3).jpg`, el recorte pasó de 192 a 160 px de lado. La distancia bajó de 0.920442 a 0.754726. El margen sobre el umbral se redujo de 0.206053 a 0.040337. La confianza de 0.920 corresponde a la detección del rostro y no representa una probabilidad de identidad.

Las capturas muestran que YuNet cambia la posición y el tamaño del recorte. Esta versión no aplica rotación ni alineación geométrica mediante ojos u otros puntos faciales.

### Interpretación y siguiente prueba

| Distancia observada | V1 | V2 |
|---|---:|---:|
| Genuina más alta | 0.751541 | 0.504037 |
| Externa más baja | 0.920442 | 0.754726 |
| Separación entre esos dos extremos | 0.168900 | 0.250689 |

La separación entre los extremos aumentó en este lote, aunque la consulta externa más cercana quedó más próxima al umbral fijo. Los dos resultados son compatibles porque la distancia genuina máxima disminuyó aún más. Las 16 decisiones correctas de V2 corresponden a un solo docente y una única identidad externa.

Se recomienda conservar el umbral actual para la siguiente ronda con más identidades, sesiones e iluminación variada. Registrar fallos de detección y decisiones por separado. Si se recalibra el umbral, usar participantes de validación separados de la evaluación final. Este ensayo compara el preprocesamiento de una misma red siamesa y deja pendiente la comparación entre reconocedores.

## 9. Persistencia de V2 y validación tras reiniciar el contenedor

**Resultado satisfactorio.** En la ejecución del 29 de diciembre de 2026 a las 19:51, el docente 1 conservó el embedding 1 de V1 y obtuvo el embedding 2 de YuNet. El servicio recuperó ambos después del reinicio. Los dos vectores almacenados coincidieron, dentro de la tolerancia numérica, con sus promedios recalculados a partir de las diez capturas originales.

La fuente es la salida de consola compartida por el participante. El script indicó como bitácora local `SCRUM-35-registro-20261229-195157-120049.md`. Esta prueba usa el modelo entrenado del participante y el volumen SQLite del servicio `pruebas`.

```powershell
python -m app.scripts.cerrar_registro --guardar --negativas --reiniciar
```

### Secuencia observada

En el primer intento, la API del puerto 8001 y la variable de entorno del contenedor indicaban `central`. La comprobación inicial interrumpió el script antes de los PUT. En la ejecución documentada a continuación, el entorno ya indicaba `yunet`, con una sola fila y sin referencia V2.

| Caso | Operación | Resultado observado |
|---|---|---|
| P06 | GET de `/api/entorno` y `/api/v1/docentes/1` | HTTP 200. SQLite en archivo, YuNet y docente activo. |
| P07 | Recálculo con las diez fotos de registro | Se reprodujo V1 y se pudo calcular V2. |
| P08 | PUT de `/api/v1/docentes/1/rostro` con la foto 10 sin rostro | HTTP 422 en la captura 10. Historial intacto. |
| P09 | Mismo PUT con dos rostros en la foto 10 | HTTP 422 en la captura 10. Historial intacto. |
| P10 | Mismo PUT con las diez capturas válidas | HTTP 200. Se agregó una sola referencia V2, se conservó V1 y el GET devolvió `rostro_registrado=true`. |
| P11 | Reinicio del servicio `pruebas` | Las dos filas se conservaron y V2 siguió activa. |
| P12 | Recálculo y cotejo de vectores después del reinicio | Coincidencia para las dos versiones. Comprobaciones completadas. |

Los controles P08 y P09 usaron una imagen vacía y una composición con dos copias del rostro. El script comprobó previamente el número de detecciones. Estos casos evalúan la validación de la recaptura. No constituyen intentos de registrar asistencia.

| ID de embedding | Versión en SQLite | Dimensiones | Norma L2 |
|---:|---|---:|---:|
| 1 | `modelo_siamesa-v1` | 128 | 1.0000000143 |
| 2 | `modelo_siamesa-v1-yunet-2c2072a3297c4` | 128 | 1.0000000256 |

### Mensajes de consola y alcance

- Durante el reinicio aparecieron tres mensajes `curl: (52) Empty reply from server` en los sondeos de disponibilidad. El script reintentó el GET de entorno, recuperó la conexión y verificó la persistencia. El PUT exitoso se ejecutó una sola vez.
- OpenCV emitió dos avisos de `setPreferableTarget`. Los cálculos y las comprobaciones posteriores terminaron correctamente.
- En el código revisado de alta y recaptura, el servicio procesa las imágenes y persiste el vector, su versión y los datos de asociación al docente. No se identificó una operación de almacenamiento permanente de fotos en esas rutas. La ejecución comprueba el historial de SQLite y no audita archivos temporales del servidor.

## 10. Regresión final y cierre funcional de SCRUM-35

**Resultado satisfactorio en SQLite.** El participante ejecutó la suite ampliada en el contenedor de pruebas y consultó la referencia V2 persistida después del reinicio. Las 16 distancias válidas coincidieron a seis decimales con el diagnóstico en memoria de la sección 8. También coincidieron las 16 decisiones y los tres archivos excluidos.

### Comandos ejecutados desde backend

```powershell
docker compose -f ..\docker-compose.dev.yml exec pruebas python -m pytest -q
foreach ($grupo in 'consulta', 'yo', 'otra') {
    python -m app.scripts.comparar_consultas --docente 1 --carpeta "pruebas/$grupo"
}
```

### P13 · Pruebas automatizadas

```text
71 passed in 10.85s
```

La salida corresponde al servicio `pruebas` del participante. La ejecución inicial de 54 pruebas y esta ejecución de la suite ampliada se documentan por separado.

### P14 a P16 · Lectura del embedding persistido

Las tres ejecuciones identificaron la misma referencia. La consola mostró el umbral redondeado a siete decimales.

```text
Docente 1 | embedding 2 | modelo_siamesa-v1-yunet-2c2072a3297c4 | 128 dimensiones
Umbral de distancia: 0.7143886 (se acepta si d <= umbral)
```

| Caso y carpeta | Válidas | Aceptadas | Rechazadas | Copias | Inválidas | Mínima | Media | Máxima |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P14 · `consulta` | 5 | 5 | 0 | 0 | 0 | 0.123160 | 0.207094 | 0.301388 |
| P15 · `yo` | 8 | 8 | 0 | 2 | 0 | 0.221765 | 0.380973 | 0.504037 |
| P16 · `otra` | 3 | 0 | 3 | 0 | 1 | 0.754726 | 0.981065 | 1.264472 |
| **Total** | **16** | **13** | **3** | **2** | **1** | — | — | — |

El cotejo utilizó la carpeta y el nombre de cada archivo como clave. Se redondeó cada distancia V2 del CSV a los seis decimales que imprime el script y se comparó con el valor de consola. La columna V2 de la tabla por archivo de la sección 8 también recoge los valores reproducidos desde SQLite.

- La selfie `20230710_171110_HDR.jpg` siguió aceptada con 0.498951.
- La consulta externa más cercana, `images (3).jpg`, siguió rechazada con 0.754726.
- Se omitieron las dos copias exactas de la carpeta `yo`. El archivo `otra/images.jpg` incumplió el mínimo de 200 px por lado y se excluyó del recuento de rechazos.
- OpenCV emitió el aviso de `setPreferableTarget` en las tres ejecuciones. Los tres grupos produjeron resultados completos.

### Dictamen y límites

La evidencia respalda el cierre funcional local del registro de docentes, la extracción del promedio de diez capturas y su almacenamiento por versión. El flujo conservó V1, rechazó las recapturas inválidas sin modificar el historial y recuperó V2 después del reinicio. La revisión de código sobre la conservación de imágenes se documenta en la sección 9.

Estas consultas repiten los mismos archivos del diagnóstico inicial. Son una comprobación de reproducibilidad y cuentan como 16 consultas únicas en el análisis. El benchmark del sprint 4 utilizará las particiones de LFW y los criterios del protocolo experimental. La regresión final se ejecutó en SQLite. La validación de V2 en PostgreSQL y la autorización administrativa de las rutas requieren comprobaciones independientes antes del despliegue.

## Apéndice · Pruebas de integración independientes

Estas ejecuciones comprueban el funcionamiento del software con pesos de ensayo. Las métricas de las secciones 7 y 8 provienen exclusivamente de las pruebas con el modelo entrenado.

### Control previo de V1

El ensayo aislado con datos de prueba reportó HTTP 422 para nueve imágenes, 201 para diez, 409 al repetir el alta, 200 al listar y 200 al actualizar `PUT /api/v1/docentes/1/rostro`. El vector de control tuvo norma 1.0000000084983869. La llamada a `POST /api/v1/asistencias` devolvió 422 con `sin_bloque_activo` en ausencia de un horario aplicable. No se acreditó una marca de asistencia exitosa en ese ensayo.

### Comprobación adicional de V1 y YuNet

Ejecución local con Uvicorn en `127.0.0.1:18972`, SQLite temporal, `curl`, detector ONNX de YuNet y ResNet18 con pesos aleatorios. Se usaron variantes de brillo de una imagen de ensayo, una composición con dos rostros y una imagen vacía. Se registraron los códigos HTTP directamente con `curl -w '%{http_code}'`. No se utilizó el contenedor del participante.

| Modo | Método y ruta | Condición | HTTP observado | Salida relevante |
|---|---|---|---:|---|
| V1 | `POST /docentes` | Sin prefijo | 404 | `Not Found` |
| V1 | `GET /api/v1/docentes` | Base nueva | 200 | `[]` |
| V1 | `POST /api/v1/docentes` | Nueve imágenes | 422 | Se requieren exactamente 10 imágenes y se recibieron 9 |
| V1 | `POST /api/v1/docentes` | Diez imágenes | 201 | Docente 1, rostro registrado |
| V1 | `POST /api/v1/docentes` | Mismo número y correo | 409 | Ya existe un docente con ese número de empleado y correo |
| V1 | `POST /api/v1/docentes` | Otro número, mismo correo | 409 | Ya existe un docente con ese correo |
| V1 | `GET /api/v1/docentes` | Tras los intentos | 200 | Un docente |
| V2 | `GET /api/v1/docentes` | Al iniciar con YuNet sobre la misma base | 200 | Mismo docente, `rostro_registrado=false` para V2 |
| V2 | `PUT /api/v1/docentes/1/rostro` | Dos rostros en la décima imagen | 422 | Se detectaron 2 rostros. Debe aparecer solo uno. |
| V2 | `PUT /api/v1/docentes/1/rostro` | Décima imagen vacía de rostros | 422 | No se detectó ningún rostro |
| V2 | `PUT /api/v1/docentes/1/rostro` | Diez imágenes con un rostro | 200 | Dimensión 128 |
| V2 | `GET /api/v1/docentes` | Tras la recaptura | 200 | `rostro_registrado=true` |
| V2 | `POST /api/v1/asistencias` | Dos rostros | 422 | `imagen_invalida` |
| V2 | `POST /api/v1/asistencias` | Ningún rostro | 422 | `imagen_invalida` |

`GET /api/entorno` indicó `central` al inicio y `yunet` tras el cambio. Al terminar, el docente 1 conservaba dos referencias separadas.

| Versión registrada | Dimensiones | Norma L2 |
|---|---:|---:|
| `modelo_siamesa-v1` | 128 | 0.9999999982672169 |
| `modelo_siamesa-v1-yunet-2c2072a3297c4` | 128 | 1.0000000246239644 |

La suite ampliada pasó **71 pruebas** en un entorno virtual local. En una ejecución independiente del comparador con siete archivos de control se obtuvieron tres pares con distancia, una imagen pequeña, una copia, una escena con dos rostros y otra sin rostro. La suma SHA-256 del archivo SQLite coincidió antes y después de generar el diagnóstico. Se comprobó el HTML en navegador. El controlador se ejecutó localmente con un adaptador de línea de comandos en lugar del transporte de Docker Compose.

**Validación con pesos entrenados.** La comparación del participante se completó y se documenta en la sección 8. Las pruebas de este apéndice se mantienen separadas de esa evaluación.
