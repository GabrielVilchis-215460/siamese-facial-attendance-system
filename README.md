# 🧑‍🏫 Sistema de Asistencia con Reconocimiento Facial
> _"Registro de asistencia docente con redes siamesas y analítica de puntualidad."_

## 👥 Integrantes del Equipo

| Matrícula | Nombre                           | Rol |
| --------- | -------------------------------- | --- |
| 215460    | **Gabriel Alberto Vilchis Ríos** | Desarrollador |
| —         | **Dr. Rogelio Florencia Juárez** | Director de tesis |

## 📖 Descripción

Sistema de **checador de asistencia docente** que identifica a cada docente mediante **reconocimiento facial con redes siamesas** y registra sus entradas y salidas. Incluye un panel administrativo con **analítica del comportamiento de asistencia** (puntualidad, ausencias, alertas de cambio y propensión al retraso).

## ⚙️ Stack Tecnologico

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white"/>
  <img src="https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white"/>
  <img src="https://img.shields.io/badge/React-20232a?style=for-the-badge&logo=react&logoColor=61DAFB"/>
  <img src="https://img.shields.io/badge/SQLAlchemy-D71F00?style=for-the-badge&logo=sqlalchemy&logoColor=white"/>
  <img src="https://img.shields.io/badge/postgresql-4169e1?style=for-the-badge&logo=postgresql&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white"/>
  <img src="https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white"/>
  <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white"/>
  <img src="https://img.shields.io/badge/Nginx-009639?style=for-the-badge&logo=nginx&logoColor=white"/>
</p>

## Pruebas de registro con SQLite

Para trabajar con `curl` sin escribir en PostgreSQL, sigue la [guía de pruebas aisladas](docs/pruebas-sqlite.md). El servidor de pruebas escucha en **127.0.0.1:8001**. Levántalo con `docker compose -f docker-compose.dev.yml up -d --build`. El archivo de desarrollo es independiente. La API normal del puerto 8000 sigue usando PostgreSQL mediante `docker-compose.yml`.

Consulta también las [notas del modelo y la calibración](docs/modelo-siamesa.md) antes de interpretar los resultados.

## 🛠️ Instrucciones de Uso

### 📋 Requisitos

- Docker Desktop (Compose v2)
- Python 3.12
- Git

### 🔑 Variables de entorno

Copia el archivo de ejemplo para crear tu `.env` en la raíz del proyecto:

```bash
cp .env.example .env
```

```powershell
Copy-Item .env.example .env
```

Después edita `.env` y completa los valores:

```dotenv
POSTGRES_USER=tu_usuario
POSTGRES_PASSWORD=una_contrasena_segura
POSTGRES_DB=sistema_asistencia
ZONA_HORARIA=America/Ciudad_Juarez
```

### 🐳 Opción A: con Docker (recomendada)

#### 1. Construir las imágenes

```bash
docker compose build
```

#### 2. Levantar la base de datos

```bash
docker compose up -d --wait db
```

#### 3. Crear las tablas (migraciones)

```bash
docker compose run --rm backend alembic upgrade head
```

> Si el repositorio aún no tiene ninguna migración, genera la inicial primero. Ver la sección **Comandos de ayuda**.

#### 4. Levantar todos los servicios

```bash
docker compose up -d
docker compose ps
```

#### 5. Detener los servicios

```bash
docker compose down
# Para borrar también los datos de la base (volumen pgdata):
docker compose down -v
```

#### 🌐 Dónde ver el proyecto

| Qué | URL |
| --- | --- |
| App completa (nginx, HTTPS) | https://localhost:8443 |
| App completa (nginx, HTTP) | http://localhost:8080 |
| API – Swagger | http://localhost:8000/docs |
| API – ReDoc | http://localhost:8000/redoc |
| Base de datos (DBeaver / psql) | `localhost:5433` |

> El certificado de nginx es autofirmado: el navegador mostrará una advertencia, es normal en desarrollo.

---

### 💻 Opción B: Backend en local

La base de datos corre en Docker y el backend en tu máquina.

#### 1. Levantar la base de datos

```bash
docker compose up -d --wait db
```

#### 2. Crear el ambiente virtual

```bash
python -m venv venv
```

#### 3. Activar el ambiente virtual

```bash
./venv/Scripts/activate
```

Para desactivarlo:

```bash
deactivate
```

#### 4. Instalar las dependencias

```bash
cd backend
pip install -r requirements.txt
```

#### 5. Definir la conexión a la base de datos

Usa los valores de tu `.env` y el puerto `5433`.

PowerShell:

```powershell
$env:DATABASE_URL = "postgresql+psycopg://tu_usuario:una_contrasena_segura@localhost:5433/sistema_asistencia"
```

Git Bash / Linux / Mac:

```bash
export DATABASE_URL="postgresql+psycopg://tu_usuario:una_contrasena_segura@localhost:5433/sistema_asistencia"
```

#### 6. Correr las migraciones

Desde la carpeta `backend/`:

```bash
alembic upgrade head
```

#### 7. Levantar el server de FastAPI

```bash
uvicorn app.main:app --reload --port 8000
# Para cerrar el server: ctrl + c
```

| Qué | URL |
| --- | --- |
| API – Swagger | http://localhost:8000/docs |
| API – ReDoc | http://localhost:8000/redoc |

---

### 🧰 Comandos de ayuda

#### 🗄️ Migraciones con Docker

```bash
# Generar la migración inicial (solo si no existe ninguna)
docker compose run --rm backend alembic revision --autogenerate -m "esquema inicial"

# Tras modificar un modelo: generar y aplicar
docker compose run --rm backend alembic revision --autogenerate -m "descripcion del cambio"
docker compose run --rm backend alembic upgrade head

# Versión actual
docker compose run --rm backend alembic current

# Historial
docker compose run --rm backend alembic history

# Deshacer la última migración
docker compose run --rm backend alembic downgrade -1
```

> Revisa siempre el archivo generado en `backend/alembic/versions/` antes de aplicarlo.

#### 🗄️ Migraciones en local

Desde la carpeta `backend/`, con `DATABASE_URL` definida:

```bash
alembic revision --autogenerate -m "descripcion del cambio"
alembic upgrade head
alembic current
alembic history
alembic downgrade -1
```

#### 🐘 Consultar la base desde la terminal

```bash
docker compose exec db psql -U <POSTGRES_USER> -d <POSTGRES_DB> -c '\dt'
docker compose exec db psql -U <POSTGRES_USER> -d <POSTGRES_DB> -c '\d horarios'
```

#### 📜 Logs y estado

```bash
docker compose ps
docker compose logs -f backend
docker compose logs -f db
```

#### 🔄 Reconstruir tras cambios

```bash
docker compose up -d --build
```

---


## 📁 Estructura del Proyecto

```
backend/
├── app/                      # Directorio principal de la aplicación
│   ├── config/               # Configuración global y base declarativa
│   │   └── base.py           # Base de SQLAlchemy y convención de nombres
│   ├── models/               # Modelos de base de datos (SQLAlchemy 2.0)
│   │   ├── usuario.py        # Cuentas administrativas
│   │   ├── docente.py        # Docentes (se deshabilitan, no se borran)
│   │   ├── horario.py        # Bloques de clase por día y semestre
│   │   ├── embedding.py      # Vectores faciales del modelo siamés
│   │   ├── asistencia.py     # Registros de entrada y salida
│   │   └── dia_no_laborable.py  # Calendario escolar (días sin clase)
│   ├── utils/                # Archivos/funciones reutilizables
│   │   └── constants.py      # Enumeraciones (tipo de asistencia, roles)
│   └── main.py               # Punto de entrada y montaje de rutas de FastAPI
├── alembic/                  # Migraciones de base de datos mediante Alembic
│   ├── versions/             # Archivos de migración generados
│   └── env.py                # Conexión y metadata para autogenerate
├── alembic.ini               # Configuración de la herramienta de migraciones
├── Dockerfile                # Imagen del backend (PyTorch CPU opcional)
└── requirements.txt          # Dependencias del backend

nginx/
└── Dockerfile                # Proxy inverso con certificado autofirmado

docker-compose.yml            # Servicios: db, backend, nginx
.env.example                  # Plantilla de variables de entorno
.gitignore                    # Archivos omitidos en el control de versiones
README.md                     # Documentación general del proyecto
```