"""FastAPI application entry point for Engineering Graphics AI."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.routes import router

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = PROJECT_ROOT / "static"

app = FastAPI(
    title="Engineering Graphics AI (EG-AI)",
    description="Futuristic CAD & Technical Drawing Intelligent Assistant",
    version="1.0.0",
)

# Mount static assets
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Register routes
app.include_router(router)


def run_dev(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Launch development server."""
    import uvicorn
    uvicorn.run("app.main:app", host=host, port=port, reload=True)


if __name__ == "__main__":
    run_dev()
