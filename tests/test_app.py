"""Tests for commit-message-api. Run: pip install pytest httpx && pytest.

/commit is tested with a mocked llm_chat and with no API key (clean 503).
/validate is fully deterministic and offline.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.pop("LLM_API_KEY", None)

from fastapi.testclient import TestClient

import app as app_module
from app import app

client = TestClient(app)


def test_root_and_health():
    assert client.get("/").json()["service"] == "commit-message-api"
    assert client.get("/health").json()["status"] == "ok"


def test_commit_without_key_is_503():
    r = client.post("/commit", json={"diff": "+x"})
    assert r.status_code == 503
    assert "LLM_API_KEY" in r.json()["error"]


def test_commit_with_mocked_llm(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    fake = (
        '{"message": "feat(auth): add login endpoint", '
        '"alternatives": ["feat(auth): implement user login", "fix(auth): add missing login route"], '
        '"type": "feat", "scope": "auth"}'
    )
    monkeypatch.setattr(app_module, "llm_chat", lambda system, user: (fake, None))
    body = client.post("/commit", json={"diff": "+ login"}).json()
    assert body["message"] == "feat(auth): add login endpoint"
    assert len(body["alternatives"]) == 2
    assert body["type"] == "feat" and body["scope"] == "auth"
    assert body["truncated"] is False


def test_commit_truncation_flag(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    seen = {}

    def fake(system, user):
        seen["user"] = user
        return ('{"message": "chore: big change", "alternatives": [], "type": "chore", "scope": null}', None)

    monkeypatch.setattr(app_module, "llm_chat", fake)
    body = client.post("/commit", json={"diff": "x" * 20000}).json()
    assert body["truncated"] is True
    assert "[diff truncated]" in seen["user"]


# ---------------------------------------------------------------- new: /validate
def test_validate_good_message():
    body = client.post("/validate", json={"message": "feat(auth): add login endpoint"}).json()
    assert body == {
        "valid": True, "issues": [], "suggestion": None,
        "type": "feat", "scope": "auth", "breaking": False,
    }


def test_validate_breaking_change():
    body = client.post("/validate", json={"message": "feat(api)!: drop v1 endpoints"}).json()
    assert body["valid"] is True
    assert body["breaking"] is True


def test_validate_fixes_case_and_period():
    body = client.post("/validate", json={"message": "Feat: Add login endpoint."}).json()
    assert body["valid"] is False
    assert body["suggestion"] == "feat: add login endpoint"
    assert len(body["issues"]) == 3  # type case, description case, trailing period


def test_validate_synonym_type():
    body = client.post("/validate", json={"message": "feature: add export button"}).json()
    assert body["valid"] is False
    assert body["suggestion"] == "feat: add export button"


def test_validate_no_colon():
    body = client.post("/validate", json={"message": "updated the readme"}).json()
    assert body["valid"] is False
    assert body["suggestion"] is None
    assert any("type" in i for i in body["issues"])


def test_validate_long_subject_and_body_line():
    msg = "fix: " + "x" * 80 + "\nbody without blank line"
    body = client.post("/validate", json={"message": msg}).json()
    assert body["valid"] is False
    assert any("72" in i for i in body["issues"])
    assert any("Second line" in i for i in body["issues"])


def test_validate_needs_no_llm_key():
    assert not os.getenv("LLM_API_KEY")
    r = client.post("/validate", json={"message": "chore: tidy up"})
    assert r.status_code == 200
    assert r.json()["valid"] is True
