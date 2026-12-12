# Estimator - Servicio de Estimacion de Software con IA

Servicio FastAPI que estima proyectos de software con un LLM. Recibe una peticion tipada (descripcion del proyecto + tipo, nivel de detalle y formato de salida), renderiza un par de prompts **versionados con Jinja2** y llama al modelo a traves de un wrapper de LiteLLM con fallback de proveedor y cache en Redis.

## Que es CAG y por que lo usamos

CAG (Cache Augmented Generation) es un patron donde el contexto relevante se inyecta directamente en el prompt como texto estatico. Aqui, los ejemplos de estimaciones de referencia (few-shot) viven en `app/prompts/estimation/<version>/examples.j2` y se incluyen en el prompt de sistema, sin base de datos vectorial ni busqueda semantica.

Este enfoque es ideal para empezar porque:
- Es simple de implementar y depurar
- No requiere infraestructura adicional (ni embeddings, ni vector stores)
- Funciona bien cuando el volumen de contexto es manejable (pocos ejemplos)

En modulos posteriores del master, el servicio evolucionara a **RAG** (Retrieval Augmented Generation) con base de datos vectorial. El seam a sustituir es el bloque de ejemplos de los templates (y el campo opcional `reference_projects`, que ya permite pasar contexto por peticion).

## Requisitos previos

- **Docker** y **Docker Compose** instalados
- Al menos una **API key** de OpenAI o Anthropic (el fallback puede usar cualquiera de los dos)
- Python **NO** es necesario localmente para el servicio — todo se ejecuta dentro del contenedor

## Inicio rapido con Docker (recomendado)

1. Entrar al directorio:
   ```bash
   cd estimator
   ```

2. Copiar el archivo de variables de entorno y configurar las API keys:
   ```bash
   cp .env.example .env
   # Editar .env y poner tu API key real
   ```

3. Construir y levantar el servicio (API + Redis):
   ```bash
   docker compose up --build
   ```

4. La API queda en `http://localhost:8000` y Redis en `redis://localhost:6379`.

Para levantar tambien la app Rails (`estimator-web`), ejecutar `docker compose up --build` desde la raiz del repositorio.

## Alternativa: ejecucion local sin Docker

```bash
uv sync
# Configurar .env con tus API keys y REDIS_URL=redis://localhost:6379
uv run uvicorn app.main:app --reload
```

Si Redis no esta disponible, la cache se salta (se registra `cache_get_failed`) y el servicio sigue respondiendo.

## Contrato de la API

`POST /api/v1/estimate` — respuesta completa en una sola llamada.

| Campo | Tipo | Notas |
|---|---|---|
| `description` | string | Obligatorio, 20–80000 caracteres (cabe una transcripcion de reunion) |
| `project_type` | `mobile_app` \| `web_saas` \| `internal_tool` \| `data_pipeline` | Obligatorio |
| `detail_level` | `summary` \| `medium` \| `detailed` | Obligatorio |
| `output_format` | `phases_table` \| `line_items` \| `narrative` | Obligatorio |
| `reference_projects` | lista de `ReferenceProject` \| `null` | Opcional, maximo 5. Cada uno: `name` y `description` obligatorios; `project_type`, `total_hours`, `total_cost_eur`, `duration_weeks` opcionales |

Query param opcional: `?prompt_version=v2` (por defecto `v1`). Debe ser `v<numero>` y existir en disco.

Respuesta `200`: `{"text": "...", "prompt_version": "v1"}`. Errores: `422` si la peticion o la version no son validas (no se llama al LLM), `502` si falla el LLM.

`POST /api/v1/estimate/stream` — mismo body y query param, respuesta Server-Sent Events. Cada `data` es un objeto JSON:

1. `status` → `{"phase": "preparing", "prompt_version": "v1"}`, luego `{"phase": "calling_llm"}`
2. `token` → `{"chunk": "..."}`, uno por fragmento de texto
3. `complete` → `{"prompt_version": "v1"}` (o `error` → `{"message": "..."}` si falla el LLM)

Las tramas se separan con `\n\n`: es lo que espera el cliente JavaScript de `estimator-web`.

## Probar el servicio

```bash
# Estimacion basica
curl -s -X POST http://localhost:8000/api/v1/estimate \
  -H 'Content-Type: application/json' \
  -d '{
    "description": "A mobile app for managing restaurant reservations: user registration, restaurant search by cuisine and location, real-time availability, push reminders and an admin panel for owners.",
    "project_type": "mobile_app",
    "detail_level": "medium",
    "output_format": "phases_table"
  }' | jq

# Mismo proyecto con el prompt v2 (tono para fundadores no tecnicos)
curl -s -X POST 'http://localhost:8000/api/v1/estimate?prompt_version=v2' \
  -H 'Content-Type: application/json' \
  -d '{"description": "A small CRM with auth, contacts and roles. MVP in six weeks.",
       "project_type": "web_saas", "detail_level": "summary", "output_format": "narrative"}' | jq

# Con proyectos de referencia
curl -s -X POST http://localhost:8000/api/v1/estimate \
  -H 'Content-Type: application/json' \
  -d '{"description": "A small CRM with auth, contacts and roles. MVP in six weeks.",
       "project_type": "web_saas", "detail_level": "medium", "output_format": "line_items",
       "reference_projects": [{"name": "Agency CRM", "description": "Contacts and deals pipeline for a 10-person agency.",
                               "total_hours": 420, "total_cost_eur": 26250, "duration_weeks": 10}]}' | jq

# Streaming SSE
curl -N -X POST http://localhost:8000/api/v1/estimate/stream \
  -H 'Content-Type: application/json' \
  -d '{"description": "A small CRM with auth, contacts and roles. MVP in six weeks.",
       "project_type": "web_saas", "detail_level": "summary", "output_format": "narrative"}'
```

## Prompts versionados

```
app/prompts/
├── loader.py                  # render_estimation_prompt(request, version="v1") -> (system, user)
└── estimation/
    ├── v1/                    # tono de estimador senior
    │   ├── system.j2          # rol, tarifas, bloques {% if %} por output_format y detail_level, {% include %} de examples.j2
    │   ├── user.j2            # <project_description> + bucle {% for %} de reference_projects
    │   └── examples.j2        # un ejemplo few-shot por formato de salida
    └── v2/                    # identico a v1 salvo el rol y un bloque <tone> (CTO fraccional, lenguaje llano)
```

- El loader usa Jinja2 con `StrictUndefined` (una variable mal escrita falla al renderizar), `trim_blocks` y `lstrip_blocks`.
- `system` y `user` se envian al modelo como dos mensajes separados.
- Para crear una version nueva basta con copiar `v1/` a `v3/` y editarla: aparece sola en `?prompt_version` y en el selector de Streamlit, sin tocar codigo.
- Tarifas (62.50 EUR/h desarrollo, 50 EUR/h diseno) en `system.j2`. Los numeros de `examples.j2` deben cuadrar con ellas.

## Estructura del proyecto

```
estimator/
├── app/
│   ├── main.py              # Aplicacion FastAPI, logging (structlog), CORS, health check
│   ├── config.py            # Configuracion con Pydantic Settings
│   ├── dependencies.py      # Singletons: cache Redis y LLMWrapper
│   ├── middleware.py        # Request ID por peticion (X-Request-ID)
│   ├── routers/
│   │   └── estimations.py   # POST /api/v1/estimate y /api/v1/estimate/stream
│   ├── schemas/
│   │   └── estimation.py    # Contrato Pydantic: enums, EstimationRequest, ReferenceProject, EstimationResponse
│   ├── prompts/             # Templates Jinja2 versionados + loader (ver arriba)
│   ├── services/
│   │   ├── llm_wrapper.py   # LiteLLM: fallback de proveedor, cache, coste, logging
│   │   └── cache.py         # Cache exact-match en Redis
│   └── fixtures/            # Transcripciones de ejemplo (validas como description)
├── tests/                   # pytest: contrato, templates, endpoints, streaming, request ID, wrapper, cache
├── streamlit_app.py         # Cliente Streamlit (formulario)
├── Dockerfile               # Build multi-stage con uv
├── docker-compose.yml       # API + Redis para desarrollo local
└── pyproject.toml           # Dependencias y configuracion
```

## LiteLLM, fallback y cache

- El wrapper intenta `PRIMARY_MODEL` (por defecto `gpt-4o-mini`) y, si falla, `FALLBACK_MODEL` (por defecto `claude-haiku-4-5-20251001`).
- La cache es exact-match: la clave es un SHA-256 del prompt completo y los parametros de generacion. Cualquier cambio en el prompt renderizado (version, formato, nivel de detalle, proyectos de referencia) usa otra entrada de cache.

Para verificar la cache, enviar la misma peticion dos veces: la segunda responde al instante y los logs muestran `cache_hit` en lugar de `cache_miss`.

```bash
docker compose exec redis redis-cli KEYS 'estimation:*'
```

## Observabilidad

Los logs usan `structlog` (consola en desarrollo, JSON con `APP_ENV=production`).

- **`prompt_rendered`** — un evento por cada render con `prompt_version`, `output_format`, `detail_level`, numero de `reference_projects`, longitudes y dos hashes: `system_sha256` (identifica la variante exacta del template) y `user_sha256` (identifica la entrada). Nunca se registra el contenido del prompt, porque lleva datos del cliente.
- **`request_id`** — cada linea de log de una peticion lleva el mismo `request_id`, que se devuelve en la cabecera `X-Request-ID`. Si el cliente envia un `X-Request-ID` valido, se reutiliza para seguir la peticion entre servicios.

## Streamlit

Streamlit corre **fuera** de Docker y envia el formulario a `POST /api/v1/estimate`. Valida con los mismos modelos Pydantic que el servicio, incluye un selector de version de prompt y una tabla opcional de proyectos de referencia:

```bash
cd estimator
uv sync
uv run streamlit run streamlit_app.py
# Abrir http://localhost:8501
```

La URL del backend se lee de `ESTIMATOR_API_BASE_URL` (por defecto `http://localhost:8000`).

## Tests

```bash
uv run pytest                        # suite completa: rapida, sin red ni LLM real
uv run pytest tests/test_prompts.py  # solo los tests de templates
uv run ruff check .
```

El LLM se sustituye con `app.dependency_overrides[get_llm_wrapper]`. Los tests de templates se ejecutan contra todas las versiones de `app/prompts/estimation/`.

## Documentacion interactiva

Con el servicio corriendo:

- **Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc:** [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

> Este proyecto forma parte del **Master en AI Engineering** y servira como base para evolucionar hacia una arquitectura RAG con base de datos vectorial en modulos posteriores.
