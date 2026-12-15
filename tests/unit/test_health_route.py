"""Unit tests for the /health endpoint's database check."""

import sqlite3
import threading

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from planner.api.routes.health import router
from planner.knowledge_base.benchmarks import BenchmarkRepository
from planner.knowledge_base.loader import ensure_schema


@pytest.fixture
def repo(tmp_path):
    repo = BenchmarkRepository(db_path=str(tmp_path / "planner.db"))
    yield repo
    repo.close()  # closing an already closed connection is a no-op


@pytest.fixture
def app(repo):
    app = FastAPI()
    app.include_router(router)
    app.state.benchmark_repo = repo
    return app


@pytest.mark.unit
class TestHealthCheck:
    def test_empty_database_is_healthy(self, app):
        resp = TestClient(app).get("/health")
        assert resp.status_code == 200
        assert resp.json() == {
            "status": "healthy",
            "service": "planner",
            "checks": {"database": "ok"},
        }

    def test_closed_connection_is_unhealthy(self, app, repo):
        repo.close()
        resp = TestClient(app).get("/health")
        assert resp.status_code == 503
        assert resp.json()["status"] == "unhealthy"
        assert resp.json()["checks"] == {"database": "unavailable"}

    def test_missing_schema_is_unhealthy_until_restored(self, app, repo):
        client = TestClient(app)
        with repo._write_transaction() as conn:
            conn.execute("DROP TABLE exported_summaries")
        assert client.get("/health").status_code == 503

        with repo._write_transaction() as conn:
            ensure_schema(conn)
        assert client.get("/health").status_code == 200

    def test_uninitialized_state_is_unhealthy(self):
        app = FastAPI()
        app.include_router(router)
        resp = TestClient(app).get("/health")
        assert resp.status_code == 503
        assert resp.json()["checks"] == {"database": "unavailable"}

    def test_held_connection_reports_busy_not_unhealthy(self, app, repo):
        # A bulk load holds the connection lock; liveness must not fail because of it.
        acquired = threading.Event()
        release = threading.Event()

        def hold():
            with repo._connection_lock:
                acquired.set()
                release.wait(timeout=10)

        holder = threading.Thread(target=hold)
        holder.start()
        try:
            assert acquired.wait(timeout=5)
            resp = TestClient(app).get("/health")
        finally:
            release.set()
            holder.join()
        assert resp.status_code == 200
        assert resp.json()["checks"] == {"database": "busy"}


@pytest.mark.unit
class TestBenchmarkRepositoryPing:
    def test_ping_reads_the_benchmark_table(self, repo):
        assert repo.ping() is True

    def test_ping_raises_on_closed_connection(self, repo):
        repo.close()
        with pytest.raises(sqlite3.ProgrammingError):
            repo.ping()

    def test_ping_returns_false_when_connection_is_held(self, repo):
        with repo._connection_lock:
            result = []
            t = threading.Thread(target=lambda: result.append(repo.ping(lock_timeout=0.05)))
            t.start()
            t.join()
        assert result == [False]
        # The lock is released afterwards, so the next ping reads again.
        assert repo.ping() is True
