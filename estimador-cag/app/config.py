from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Modelos por defecto para cada proveedor (se usan si LLM_MODEL no está definido)
DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
}


class Settings(BaseSettings):
    # API keys: opcionales, pero la del proveedor elegido es obligatoria
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None

    # Configuración del LLM
    llm_provider: Literal["openai", "anthropic"] = "openai"
    llm_model: str | None = None

    # Configuración de la app
    app_env: str = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "DEBUG"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_ignore_empty=True,  # "OPENAI_API_KEY=" vacío cuenta como no definido
        extra="ignore",         # ignora variables del .env que no estén aquí
    )

    @model_validator(mode="after")
    def check_api_key(self):
        if self.llm_provider == "openai" and not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY es requerida cuando LLM_PROVIDER=openai")
        if self.llm_provider == "anthropic" and not self.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY es requerida cuando LLM_PROVIDER=anthropic")

        if not self.llm_model:
            self.llm_model = DEFAULT_MODELS[self.llm_provider]
        return self


settings = Settings()