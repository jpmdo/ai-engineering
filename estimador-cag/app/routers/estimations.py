from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.config import settings
from app.services.llm_service import generate_estimation

router = APIRouter(tags=["estimations"])


# ---------- Schemas ----------

class EstimationRequest(BaseModel):
    transcription: str = Field(
        ...,
        min_length=20,
        description="Texto de la transcripción de la reunión con el cliente",
        examples=["En la reunión con el cliente se discutió la necesidad de una app web para..."],
    )


class EstimationResponse(BaseModel):
    estimation: str = Field(description="Estimación generada en Markdown")
    model: str
    provider: str
    created_at: datetime


# ---------- Endpoint ----------

@router.post("/estimate", response_model=EstimationResponse)
async def estimate(request: EstimationRequest) -> EstimationResponse:
    """Genera una estimación de proyecto a partir de la transcripción de una reunión."""
    try:
        estimation = await generate_estimation(request.transcription)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Error al llamar al LLM: {e}")

    return EstimationResponse(
        estimation=estimation,
        model=settings.llm_model,
        provider=settings.llm_provider,
        created_at=datetime.now(timezone.utc),
    )