# commit-message-api

Send a git diff, get back a [Conventional Commits](https://www.conventionalcommits.org/)
message — plus two alternatives, the parsed `type` and `scope` — generated
by any OpenAI-compatible LLM API (OpenRouter by default). Already have a
message? `POST /validate` checks it against the spec deterministically —
no LLM key needed.

Built with FastAPI. The only runtime dependencies are `fastapi` and
`uvicorn`; the LLM call itself uses Python's standard-library `urllib`.

## Run locally

```bash
pip install -r requirements.txt

export LLM_API_KEY=sk-...            # required
export LLM_BASE_URL=https://openrouter.ai/api/v1   # optional, this is the default
export LLM_MODEL=openrouter/free                    # optional, this is the default

uvicorn app:app --port 8000
```

Without `LLM_API_KEY` the service still starts, but `POST /commit`
answers `503` with instructions instead of crashing.

Diffs longer than ~12,000 characters are truncated before being sent to
the LLM, and the response flags this with `"truncated": true`.

## Endpoints

| Method | Path      | Description                             |
| ------ | --------- | --------------------------------------- |
| GET    | `/`       | Service info and endpoint list          |
| GET    | `/health` | Health check → `{"status": "ok", ...}`  |
| POST   | `/commit` | Generate a commit message from a diff   |
| POST   | `/validate` | Validate a message against Conventional Commits (offline, no LLM key) |

All errors use a consistent shape: `{"error": "..."}`.
CORS is wide open — this is a developer tool.

## Example

```bash
git diff | python3 -c 'import json,sys; print(json.dumps({"diff": sys.stdin.read()}))' > /tmp/payload.json
curl -X POST http://localhost:8000/commit \
  -H 'Content-Type: application/json' \
  -d @/tmp/payload.json
```

Response:

```json
{
  "message": "feat(auth): add login endpoint",
  "alternatives": [
    "feat(auth): implement user login",
    "fix(auth): add missing login route"
  ],
  "type": "feat",
  "scope": "auth",
  "truncated": false
}
```

### Request fields

- `diff` (string, required) — the raw `git diff` output.
- `style` (string, optional, default `"conventional"`) — only
  `conventional` is currently supported; anything else returns `400`.

## Validate a message — `POST /validate`

Deterministic checks: known lowercase type, optional scope without
spaces, space after the colon, lowercase description start, no trailing
period, subject ≤ 72 chars, blank second line, and breaking-change
detection (`!` or a `BREAKING CHANGE:` footer). When a fix is obvious,
a corrected `suggestion` is returned (including synonym types such as
`feature` → `feat`).

```bash
curl -X POST http://localhost:8000/validate \
  -H 'Content-Type: application/json' \
  -d '{"message": "Feat: Add login endpoint."}'
```

```json
{
  "valid": false,
  "issues": [
    "Type 'Feat' must be lowercase",
    "Description should start with a lowercase letter",
    "Description should not end with a period"
  ],
  "suggestion": "feat: add login endpoint",
  "type": "feat",
  "scope": null,
  "breaking": false
}
```

A clean message returns
`{"valid": true, "issues": [], "suggestion": null, "type": "feat", "scope": "auth", "breaking": false}`.

## Tests

```bash
pip install pytest httpx
pytest
```

## License

MIT — Yoga (yogaad)
