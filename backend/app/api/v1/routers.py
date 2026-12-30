from fastapi import APIRouter
from app.api.v1.Registro_docentes.router import router as docentes_router
from app.api.v1.Asistencia.router import router as asistencia_router

api_router = APIRouter(prefix="/api/v1")

api_router.include_router(docentes_router)
api_router.include_router(asistencia_router)