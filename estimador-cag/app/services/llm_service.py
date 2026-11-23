import textwrap
import re

from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from app.config import settings
from app.context.examples import ESTIMATION_EXAMPLES

INSTRUCCIONES = """\
Eres un estimador de software experto. Tu trabajo es generar estimaciones de proyectos
a partir de la transcripción de una reunión con un cliente.

Usa como referencia las estimaciones previas que aparecen abajo:
- Sigue exactamente el mismo formato Markdown (título, desglose de tareas, total,
  equipo recomendado y duración).
- Mantén una granularidad y un ritmo de trabajo consistentes con esos ejemplos.
- Verifica que el total de horas sea la suma exacta del desglose.
- Si la transcripción no aclara algo importante, añade una sección "### Supuestos"
  con lo que asumiste.
- Responde siempre en español.
"""


def build_system_prompt() -> str:
    """Instrucciones + ejemplos de estimaciones previas (el contexto CAG)."""
    ejemplos = "\n\n".join(
        f"### Ejemplo {i}\n"
        f"**Resumen de la reunión:**\n{ej['meeting_summary'].strip()}\n\n"
        f"**Estimación generada:**\n{textwrap.dedent(ej['estimation']).strip()}"
        for i, ej in enumerate(ESTIMATION_EXAMPLES, start=1)
    )
    return f"{INSTRUCCIONES}\n## Estimaciones previas de referencia\n\n{ejemplos}"


# El contexto es estático: se construye una sola vez al cargar el módulo
SYSTEM_PROMPT = build_system_prompt()


async def generate_estimation(transcript: str) -> str:
    """Envía la transcripción al LLM configurado y devuelve la estimación."""
    if settings.llm_provider == "anthropic":
        respuesta = await _call_anthropic(transcript)
    else:
        respuesta = await _call_openai(transcript)
    return corregir_total(respuesta)


async def _call_openai(transcript: str) -> str:
    client = AsyncOpenAI(api_key=settings.openai_api_key)
    response = await client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},  # [system]
            {"role": "user", "content": transcript},       # [user]
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content             # [assistant]


async def _call_anthropic(transcript: str) -> str:
    client = AsyncAnthropic(api_key=settings.anthropic_api_key)
    response = await client.messages.create(
        model=settings.llm_model,
        max_tokens=2048,
        system=SYSTEM_PROMPT,                              # [system]
        messages=[{"role": "user", "content": transcript}],  # [user]
    )
    return response.content[0].text                        # [assistant]


def corregir_total(estimacion: str) -> str:
    """Recalcula el total sumando las horas del desglose y lo corrige si el modelo se equivocó."""
    horas = [
        int(h)
        for h in re.findall(r"^\d+\.\s.*:\s*(\d+)\s*horas", estimacion, re.MULTILINE)
    ]
    total = re.search(r"Total estimado:\s*(\d+)", estimacion)
    if horas and total and int(total.group(1)) != sum(horas):
        estimacion = estimacion.replace(total.group(0), f"Total estimado: {sum(horas)}")
    return estimacion