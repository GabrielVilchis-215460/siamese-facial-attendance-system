from fastapi import FastAPI
from fastapi.responses import JSONResponse
from app.ml.detector import DetectorNoDisponible
from app.api.v1.routers import api_router

def crear_app(*, lifespan=None) -> FastAPI:
    api = FastAPI(
        title="Sistema de Asistencia Laboral Mediante Reconocimiento Facial con Redes Siamesas y Analítica de Comportamiento de Asistencia",
        docs_url="/docs",
        lifespan=lifespan,
    )
    api.include_router(api_router)

    @api.exception_handler(DetectorNoDisponible)
    async def fallo_detector(request, exc):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @api.get("/")
    def read_root():
        return {"mensaje": "Bienvenido al Sistema de Asistencia Laboral", "docs": "/docs"}

    @api.get("/api/health")
    def health():
        return {"estado": "ok"}

    return api

app = crear_app()