import asyncio
import os
from pathlib import Path
import traceback

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from backend import run_travel_agent, resume_travel_agent

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _get_client_ip(request: Request) -> str:
    """Resolve the client IP, honoring X-Forwarded-For behind a proxy."""
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        client_ip = forwarded_for.split(",")[0].strip()
        if client_ip:
            return client_ip
    return get_remote_address(request)


def _env_flag(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _rate_limit_value(env_var: str, default: str) -> str:
    return os.getenv(env_var, default).strip() or default


REDIS_URL = os.getenv("REDIS_URL", "").strip()
RATE_LIMIT_ENABLED = _env_flag("RATE_LIMIT_ENABLED", default=True)
RATE_LIMIT_TRAVEL = _rate_limit_value("RATE_LIMIT_TRAVEL", "5/minute")
RATE_LIMIT_APPROVE = _rate_limit_value("RATE_LIMIT_APPROVE", "15/minute")

limiter = Limiter(
    key_func=_get_client_ip,
    storage_uri=REDIS_URL or "memory://",
    headers_enabled=True,
    in_memory_fallback_enabled=True,
    enabled=RATE_LIMIT_ENABLED,
)

app = FastAPI(
    title="BlitzPilot",
    description=(
        "LangGraph Multi-Agent Travel Planner with Supervisor, Guardrails, "
        "Human-in-the-Loop, and FastAPI Frontend"
    ),
    version="2.0.0",
)
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded):
    response = JSONResponse(
        status_code=429,
        content={
            "success": False,
            "error": f"Rate limit exceeded ({exc.detail}). Please try again later.",
        },
    )
    view_rate_limit = getattr(request.state, "view_rate_limit", None)
    if view_rate_limit is not None:
        try:
            response = request.app.state.limiter._inject_headers(
                response, view_rate_limit
            )
        except Exception:
            pass
    return response

app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static",
)

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class TravelRequest(BaseModel):
    message: str
    thread_id: str | None = None


class ApprovalRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    approved: bool
    feedback: str = ""


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.post("/api/travel")
@limiter.limit(RATE_LIMIT_TRAVEL)
async def travel_planner(request: Request, request_data: TravelRequest):
    try:
        user_message = request_data.message.strip()

        if not user_message:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Message cannot be empty.",
                },
            )

        result = await asyncio.to_thread(
            run_travel_agent,
            user_message,
            request_data.thread_id,
        )

        return JSONResponse(
            content={
                "success": True,
                **result,
            }
        )

    except Exception as exc:
        print("ERROR:", exc)
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(exc),
            },
        )


@app.post("/api/travel/approve")
@limiter.limit(RATE_LIMIT_APPROVE)
async def approve_travel_plan(request: Request, request_data: ApprovalRequest):
    try:
        if not request_data.approved and not request_data.feedback.strip():
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Please provide revision feedback when rejecting the draft.",
                },
            )

        result = await asyncio.to_thread(
            resume_travel_agent,
            request_data.thread_id,
            request_data.approved,
            request_data.feedback,
        )

        return JSONResponse(
            content={
                "success": True,
                **result,
            }
        )

    except Exception as exc:
        print("APPROVAL ERROR:", exc)
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(exc),
            },
        )


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "message": "BlitzPilot API is running",
        "rate_limiting": {
            "enabled": RATE_LIMIT_ENABLED,
            "backend": "redis" if REDIS_URL else "memory",
            "travel_limit": RATE_LIMIT_TRAVEL,
            "approve_limit": RATE_LIMIT_APPROVE,
        },
        "features": [
            "supervisor_agent",
            "input_guardrail",
            "human_in_the_loop",
            "rate_limiting",
        ],
    }


@app.get("/favicon.ico")
async def favicon():
    return JSONResponse(content={})


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )