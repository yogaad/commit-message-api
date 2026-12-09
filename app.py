"""commit-message-api — generate Conventional Commits messages from a diff.

POST /commit takes a git diff and returns a Conventional Commits message
plus two alternatives, produced by any OpenAI-compatible chat API
(OpenRouter by default). Configuration via environment:

    LLM_BASE_URL  default https://openrouter.ai/api/v1
    LLM_API_KEY   required, otherwise /commit answers 503
    LLM_MODEL     default openrouter/free
"""

import json
import os
import re
import urllib.error
import urllib.request
from typing import List, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

SERVICE = "commit-message-api"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/free"
MAX_DIFF_CHARS = 12000

app = FastAPI(title=SERVICE, version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------- errors
def error_response(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    first = errors[0] if errors else {}
    loc = ".".join(str(p) for p in first.get("loc", []) if p != "body")
    msg = first.get("msg", "Invalid input")
    return error_response(422, f"{loc}: {msg}" if loc else msg)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return error_response(exc.status_code, str(exc.detail))


# ---------------------------------------------------------------- models
class CommitRequest(BaseModel):
    diff: str = Field(..., min_length=1)
    style: Optional[str] = "conventional"


class CommitResponse(BaseModel):
    message: str
    alternatives: List[str]
    type: Optional[str] = None
    scope: Optional[str] = None
    truncated: bool = False


# ---------------------------------------------------------------- LLM
def llm_api_key_missing() -> Optional[JSONResponse]:
    if os.getenv("LLM_API_KEY", "").strip():
        return None
    return error_response(
        503,
        "LLM_API_KEY is not set. Set the LLM_API_KEY environment variable "
        "(and optionally LLM_BASE_URL / LLM_MODEL) and restart the service. "
        "Example: LLM_API_KEY=sk-... uvicorn app:app --port 8000",
    )


def llm_chat(system: str, user: str):
    """Call an OpenAI-compatible /chat/completions endpoint via urllib.

    Returns (content, None) on success or (None, JSONResponse) on failure.
    """
    base_url = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    model = os.getenv("LLM_MODEL", DEFAULT_MODEL)
    api_key = os.getenv("LLM_API_KEY", "").strip()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        base_url + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:200] if exc.fp else ""
        return None, error_response(502, f"LLM upstream returned HTTP {exc.code}: {body}")
    except Exception as exc:  # network errors, timeouts, bad JSON, ...
        return None, error_response(502, f"LLM upstream unreachable: {exc}")
    try:
        return data["choices"][0]["message"]["content"], None
    except (KeyError, IndexError, TypeError):
        return None, error_response(502, "LLM upstream returned an unexpected response shape")


def parse_json_object(content: str):
    """Best-effort extraction of a JSON object from an LLM reply."""
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                value = json.loads(text[start : end + 1])
                return value if isinstance(value, dict) else None
            except json.JSONDecodeError:
                return None
    return None


CONVENTIONAL_RE = re.compile(
    r"^(?P<type>feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)"
    r"(?:\((?P<scope>[^)]+)\))?!?:\s*.+"
)


def parse_conventional(message: str):
    match = CONVENTIONAL_RE.match(message.strip())
    if not match:
        return None, None
    return match.group("type"), match.group("scope")


# ---------------------------------------------------------------- routes
@app.get("/")
def root():
    return {
        "service": SERVICE,
        "description": "Generate Conventional Commits messages from a git diff with an LLM.",
        "endpoints": {
            "GET /": "Service info",
            "GET /health": "Health check",
            "POST /commit": "Generate a commit message {diff, style?}",
        },
    }


@app.get("/health")
def health():
    return {"status": "ok", "service": SERVICE}


@app.post("/commit")
def commit(payload: CommitRequest):
    missing = llm_api_key_missing()
    if missing is not None:
        return missing

    diff = payload.diff
    truncated = False
    if len(diff) > MAX_DIFF_CHARS:
        diff = diff[:MAX_DIFF_CHARS] + "\n... [diff truncated]"
        truncated = True

    style = (payload.style or "conventional").strip().lower()
    if style != "conventional":
        return error_response(400, f"Unsupported style '{payload.style}'. Only 'conventional' is supported.")

    system = (
        "You are an expert at writing git commit messages following the "
        "Conventional Commits specification (type(scope): description, "
        "imperative mood, subject <= 72 chars). Respond with ONLY a JSON "
        "object with these keys: message (string, the best commit subject "
        "line), alternatives (array of exactly 2 other subject lines), type "
        "(the Conventional Commits type), scope (string or null). "
        "No markdown, no extra keys."
    )
    content, failure = llm_chat(system, f"Git diff:\n{diff}")
    if failure is not None:
        return failure

    parsed = parse_json_object(content)
    if parsed is None:
        # Fall back to treating the whole reply as the message itself.
        message = content.strip().splitlines()[0].strip() if content.strip() else ""
        if not message:
            return error_response(502, "LLM did not return a usable commit message")
        ctype, scope = parse_conventional(message)
        return CommitResponse(message=message, alternatives=[], type=ctype, scope=scope, truncated=truncated)

    message = str(parsed.get("message", "")).strip()
    if not message:
        return error_response(502, "LLM did not return a commit message")
    alternatives = parsed.get("alternatives") or []
    if isinstance(alternatives, str):
        alternatives = [alternatives]
    alternatives = [str(a) for a in alternatives][:2]
    ctype = parsed.get("type")
    scope = parsed.get("scope")
    if not ctype:
        ctype, scope = parse_conventional(message)
    return CommitResponse(
        message=message,
        alternatives=alternatives,
        type=str(ctype) if ctype else None,
        scope=str(scope) if scope else None,
        truncated=truncated,
    )
