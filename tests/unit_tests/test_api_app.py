"""Exercise api/main.py the way production loads it.

Dockerfile and PM2 both run ``uvicorn main:app --app-dir api``: only the
``api/`` directory is on sys.path and ``api`` is not an importable package.
"""

import importlib
import sys
from pathlib import Path
from types import ModuleType
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
API_DIR = REPO_ROOT / "api"


def _load_main(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setenv("LANG_API_KEY", "s3cret")
    monkeypatch.delenv("LOGFIRE_TOKEN", raising=False)
    root_entries = {"", ".", str(REPO_ROOT)}
    monkeypatch.setattr(sys, "path", [str(API_DIR)] + [p for p in sys.path if p not in root_entries])
    for name in [m for m in sys.modules if m in ("main", "api") or m.startswith("api.")]:
        monkeypatch.delitem(sys.modules, name)
    return importlib.import_module("main")


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    main = _load_main(monkeypatch)
    yield TestClient(main.app)
    sys.modules.pop("main", None)


def test_health_is_public(client: TestClient) -> None:
    assert client.get("/health").json()["status"] == "ok"


def test_invoke_runs_graph_under_production_layout(client: TestClient) -> None:
    resp = client.post(
        "/invoke",
        json={"action": "qa", "transcript": "sorry, resolved", "call_id": "c1"},
        headers={"x-api-key": "s3cret"},
    )
    body = resp.json()
    assert resp.status_code == 200
    assert body["error"] is None
    assert body["ok"] is True and body["call_id"] == "c1"
    assert body["result"]["qa_score"]["empathy"] == 8


def test_invoke_unknown_action_returns_ok_false(client: TestClient) -> None:
    resp = client.post("/invoke", json={"action": "nope"}, headers={"x-api-key": "s3cret"})
    body = resp.json()
    assert resp.status_code == 200
    assert body["ok"] is False
    assert "unsupported action" in body["error"]


@pytest.mark.parametrize(
    "key",
    [None, "", "wrong", "s3cret-extra", "s3cr\u00e9t"],
)
def test_invoke_rejects_bad_key_with_401(client: TestClient, key: str | None) -> None:
    headers = {} if key is None else {"x-api-key": key.encode("latin-1")}
    resp = client.post("/invoke", json={"action": "qa"}, headers=headers)  # type: ignore[arg-type]
    assert resp.status_code == 401


def test_api_key_check_is_constant_time(monkeypatch: pytest.MonkeyPatch) -> None:
    main = _load_main(monkeypatch)
    calls: list[tuple[bytes, bytes]] = []

    def spy(a: bytes, b: bytes) -> bool:
        calls.append((a, b))
        return a == b

    monkeypatch.setattr(main.hmac, "compare_digest", spy)
    resp = TestClient(main.app).post("/invoke", json={"action": "qa"}, headers={"x-api-key": "guess"})
    assert resp.status_code == 401
    assert calls == [(b"guess", b"s3cret")]
