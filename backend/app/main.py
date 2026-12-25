from fastapi import FastAPI
from app.api.v1.routers import api_router

app = FastAPI(
    title="Sistema de Asistencia Laboral Mediante Reconocimiento Facial con Redes Siamesas y Analítica de Comportamiento de Asistencia",
    docs_url="/docs"
)

# Listado de todos los endpoints
app.include_router(api_router)

@app.get("/")
def read_root():
    return {"mensaje": "Bienvenido al Sistema de Asistencia Laboral", "docs": "/api/docs"}

@app.get("/api/health")
def health():
    return {"estado": "ok"}

