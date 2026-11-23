from fastapi import FastAPI

from app.config import settings
from app.routers import estimations

app = FastAPI(
    title="Estimador CAG",
    description=(
        "API que genera estimaciones de proyectos de software a partir de "
        "transcripciones de reuniones con clientes, usando Cache-Augmented "
        "Generation (CAG): estimaciones previas se inyectan como contexto en el prompt."
    ),
    version="0.1.0",
)

# Router de estimaciones bajo /api/v1
app.include_router(estimations.router, prefix="/api/v1")


@app.get("/health", tags=["health"])
async def health():
    """Estado del servicio."""
    return {
        "status": "ok",
        "environment": settings.app_env,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
    }