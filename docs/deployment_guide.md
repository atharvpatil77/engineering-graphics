# Deployment Guide

## A. Local Development Startup

```bash
# Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Install dependencies (if not already installed)
pip install -r requirements.txt

# Run the development server
python -c "import app.main; app.main.run_dev()"
```

The server will start on `http://127.0.0.1:8000` with auto‑reload enabled.

## B. Production Startup Command

```bash
# In a production environment (Linux/container)
uvicorn app.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --log-level info
```

You may use a process manager such as **gunicorn** or **systemd** to keep the service alive.

## C. Required Environment Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `EGAI_LLM_PROVIDER` | Provider mode – `mock` (default) or `gemini` | `mock` |
| `EGAI_LLM_MODEL` | Model identifier (optional for mock) | `gemini-2.0-flash` |
| `EGAI_API_KEY` | Google Gemini API key (only required when `EGAI_LLM_PROVIDER=gemini`) | `AIza…` |
| `EGAI_LLM_TIMEOUT` | HTTP timeout for LLM calls (seconds) | `60` |
| `EGAI_EMBEDDING_MODEL` | Sentence‑Transformers model used for dense vectors | `sentence-transformers/all-MiniLM-L6-v2` |
| `EGAI_DATASET_VERSION` | Version tag for the knowledge corpus | `0.1.0` |
| `EGAI_LOG_LEVEL` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) | `INFO` |

## D. Required Files / Directories

- `app/` – FastAPI entry point, routes, and service layer.
- `static/` – CSS, JS, images required by the frontend.
- `templates/` – Jinja2 HTML templates (`index.html`, `chat.html`, `architecture.html`).
- `data/embeddings/` – Pre‑computed dense embedding numpy file and manifest.
- `data/knowledge/` – The immutable knowledge unit JSON files (read‑only).
- `src/engineering_graphics_ai/` – Core RAG, model, and config modules.
- `requirements.txt` / `pyproject.toml` – Python dependencies.
- `.env.example` – Sample environment file (see Section 4).

## E. Gemini API Key Setup

1. Obtain a free Gemini API key from the Google AI Studio portal.
2. Add the key to the environment (or `.env` file) as `EGAI_API_KEY`.
3. Ensure `EGAI_LLM_PROVIDER=gemini`.

When `EGAI_LLM_PROVIDER=mock` the key is optional and the system uses a fake provider for offline testing.

## F. Health‑Check Endpoint

``GET /api/health`` returns a JSON payload, e.g.:

```json
{
  "status": "online",
  "system_name": "Engineering Graphics AI (EG‑AI)",
  "subsystem": "EG‑AI CORE v1.0",
  "knowledge_units_indexed": 141,
  "retrieval_pipeline": "Hybrid Vector + Neural Cross‑Encoder Reranker + HP/VP Precision Signals",
  "grounding": "Strict BIS‑Compliant Engineering Knowledge Corpus"
}
```

A `200 OK` response indicates the service is ready.

## G. Expected Startup Behavior

- The application loads the configuration from environment variables (via `pydantic‑settings`).
- Embedding files are memory‑mapped on first request; they are **not** re‑trained.
- The Cross‑Encoder model is downloaded on first use and cached in the container’s filesystem.
- If the Gemini provider is configured, the first LLM call will attempt a network request; otherwise the mock provider instantly returns a canned answer.

## H. Approximate Resource Requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| CPU | 2 cores | 4+ cores |
| RAM | 4 GB | 8 GB (to hold embeddings and model caches) |
| Disk | 2 GB (static assets + embeddings) | 5 GB |
| GPU | *Not required* (all inference uses CPU) | Optional for faster embedding/Cross‑Encoder loading |

## I. Troubleshooting

- **ImportError: `engineering_graphics_ai` not found** – Ensure `PYTHONPATH` includes the `src` directory (`export PYTHONPATH=src` on Linux, or set `$env:PYTHONPATH='src;.'` on Windows).
- **Missing embedding file** – Verify that `data/embeddings/embeddings.npy` exists and is readable.
- **Cross‑Encoder download failure** – The container needs internet access on first start; after the model is cached, subsequent starts are offline.
- **Health endpoint returns 500** – Check the logs; most often caused by missing environment variables.

## J. Security Notes

- Never commit real API keys; use `.env.example` for distribution.
- Keep the `data/knowledge/` directory read‑only.
- Set `EGAI_LOG_LEVEL=WARNING` or higher in production to avoid leaking internal details.
- Consider placing the FastAPI app behind a reverse proxy (nginx) with TLS termination.

---
*This guide reflects the current repository state as of the latest commit.*
