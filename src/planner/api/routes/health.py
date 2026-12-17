"""Health check endpoint."""

import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from planner.llm.factory import create_llm_client

router = APIRouter(tags=["health"])
logger = logging.getLogger(__name__)


async def _check_database(request: Request) -> str:
    """Outcome of a read against the benchmark database: ok, busy or unavailable."""
    repo = getattr(request.app.state, "benchmark_repo", None)
    if repo is None:
        return "unavailable"
    try:
        answered = await run_in_threadpool(repo.ping)
    except Exception as e:
        logger.warning("Health check: benchmark database read failed: %s", e)
        return "unavailable"
    # A long write holds the connection; the database is in use, not down.
    return "ok" if answered else "busy"


@router.get("/health")
async def health_check(request: Request):
    """Report whether the service can serve requests.

    Returns 503 when the benchmark database can't be read (connection closed,
    schema missing, or app state not initialized), so probes and load balancers
    stop routing to an instance that would fail every recommendation.
    """
    database = await _check_database(request)
    healthy = database != "unavailable"
    return JSONResponse(
        status_code=200 if healthy else 503,
        content={
            "status": "healthy" if healthy else "unhealthy",
            "service": "planner",
            "checks": {"database": database},
        },
    )


@router.get("/api/v1/llm-status")
async def llm_status():
    """Check whether the configured LLM provider is reachable."""
    try:
        client = create_llm_client()
        available = client.is_available()
    except Exception as e:
        logger.warning("LLM status check failed: %s", e)
        available = False
    return {"available": available}
