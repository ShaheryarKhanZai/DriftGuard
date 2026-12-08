from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.routes import router
from config import get_settings


def create_app() -> FastAPI:
    s = get_settings()
    s.generated_dir.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="DriftGuard API", version="1.0.0")
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins, allow_methods=["*"], allow_headers=["*"])
    app.include_router(router, prefix="/api")
    app.mount("/generated", StaticFiles(directory=str(s.generated_dir)), name="generated")
    return app


app = create_app()
