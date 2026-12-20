"""FastAPI entry point: `uvicorn app.main:app --reload`, docs at /docs."""
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.db import init_db
from app.routers import agent, boms, builds, forecast, match, parts


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="PCB Inventory Assistant",
    description="Parts inventory, BOMs, build shortage checks, demand forecasts, reorder suggestions, part matching and a plain-language assistant for a small PCB assembly shop.",
    version="0.4.0",
    lifespan=lifespan,
)
app.include_router(parts.router)
app.include_router(boms.router)
app.include_router(builds.router)
app.include_router(forecast.router)
app.include_router(match.router)
app.include_router(agent.router)


@app.get("/health", tags=["meta"])
def health():
    return {"status": "ok"}
