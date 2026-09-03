# Deployment Checklist

## PRE‑DEPLOYMENT
- [ ] Run full test suite (`pytest`)
- [ ] Verify required environment variables are set (`.env.example` provided)
- [ ] Ensure all secrets are **not** committed
- [ ] Install Python dependencies (`pip install -r requirements.txt`)
- [ ] Verify embedding files exist (`data/embeddings/embeddings.npy`)
- [ ] Verify Cross‑Encoder model is cached or can be downloaded
- [ ] Confirm `src/` is on `PYTHONPATH`
- [ ] Check static assets (`static/`) are present
- [ ] Validate template files (`templates/`)
- [ ] Review `app/main.py` for correct uvicorn command

## DEPLOYMENT
- [ ] Start the FastAPI service (e.g., `uvicorn app.main:app --host 0.0.0.0 --port 8000`)
- [ ] Query health endpoint `/api/health` (expect `200` and `status: online`)
- [ ] Perform a simple API request `/api/chat` with a mock payload and verify a response
- [ ] Load the frontend route `/chat` and ensure HTML is returned
- [ ] Verify static files are served (`/static/css/style.css` etc.)
- [ ] If using Gemini provider, confirm no real API call is made during smoke test

## POST‑DEPLOYMENT
- [ ] Enable HTTPS via reverse proxy (nginx, Caddy, etc.)
- [ ] Configure rate limiting on API endpoints
- [ ] Set production logging level (`EGAI_LOG_LEVEL=WARNING` or `ERROR`)
- [ ] Hook monitoring/metrics (Prometheus, health checks)
- [ ] Verify secret protection (environment variables not exposed)
- [ ] Document domain configuration (to be done after student pack approval)
- [ ] Plan rollback procedure (retain previous container image or Git tag)
