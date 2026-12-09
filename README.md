# FindIt Detective

**AI-powered Lost & Found platform** built with FastAPI, Pydantic v2, Google Gemini (`google-genai`), Cloud Firestore, Cloud Storage, and accessible WCAG 2.1 AA Jinja2 templates.

## Agentic Architecture

FindIt Detective coordinates four single-responsibility agents under `app/agents/` via an explicit, persisted state machine (`app/agents/orchestrator.py`):

```
REPORTED -> CANDIDATES_FOUND -> VERIFICATION_PENDING -> VERIFIED | REJECTED -> NOTIFIED -> HANDOVER_SCHEDULED -> RECOVERED
```

1. **IntakeAgent** (`app/agents/intake_agent.py`): Validates inputs, strips EXIF/GPS metadata from JPEG/PNG/WebP uploads (after magic-byte verification), extracts structured attributes via Gemini Vision/Flash (with deterministic fallback), and generates private `verification_facts` for `FOUND` items (never returned publicly).
2. **MatcherAgent** (`app/agents/matcher_agent.py`): Pre-filters opposite-type candidates by configurable time window before any model call, caches embeddings by content SHA-256 hash, and computes a weighted blend of semantic embedding similarity, structured attribute overlap, image-derived attribute agreement, temporal proximity, and Haversine geographic distance.
3. **VerifierAgent** (`app/agents/verifier_agent.py`): Generates 3 non-leaking ownership questions from private `verification_facts`, evaluates claimant answers with prompt-injection defenses (random per-request XML delimiters + strict Pydantic JSON schema), enforces a 3-attempt lockout, and never discloses wrong answers or ground-truth facts.
4. **NotifierAgent** (`app/agents/notifier_agent.py`): Dispatches in-app and email notifications (`EmailProvider` interface with `StubEmailProvider`), keeps contacts masked until verification passes, proposes safe public handover locations/slots, and records recovery completion (`RECOVERED`).

Every state transition is logged (with PII redaction) and persisted in an auditable trail viewable on `/admin` and `/api/v1/audit`.

## Local Quickstart

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt

cp .env.example .env
uvicorn app.main:app --reload --port 8080
```

Open `http://127.0.0.1:8080` and click **Load Demo Data** on the home page (or `/admin`) to seed realistic lost & found items and see autonomous matching immediately.

- If `GEMINI_API_KEY` is omitted or the Gemini API is unavailable, the platform gracefully falls back to a deterministic n-gram TF-hash embedding and attribute/verification matcher and displays a clear status banner.
- OpenAPI docs are available at `/docs` and health checks at `/healthz`.

## Running Tests, Lint, and Type Checks

```bash
pytest
ruff check .
mypy app tests
```

## Deploying to Google Cloud Run

The `Dockerfile` uses a multi-stage `python:3.12-slim` build, runs as non-root user `appuser`, and binds dynamically to `$PORT`.

1. Store your Gemini API key in **Secret Manager**:
   ```bash
   echo -n "YOUR_GEMINI_API_KEY" | gcloud secrets create gemini-api-key --data-file=-
   ```
2. Provision **Firestore (Native mode)** and a **Cloud Storage** bucket for sanitized images:
   ```bash
   gcloud firestore databases create --location=us-central1
   gcloud storage buckets create gs://YOUR_PROJECT_ID-findit-media --location=us-central1
   ```
3. Build and deploy to **Cloud Run**:
   ```bash
   gcloud run deploy findit-detective \
     --source . \
     --region us-central1 \
     --allow-unauthenticated \
     --set-env-vars "ENVIRONMENT=production,REPOSITORY_BACKEND=firestore,STORAGE_BACKEND=gcs,GCP_PROJECT_ID=YOUR_PROJECT_ID,GCS_BUCKET_NAME=YOUR_PROJECT_ID-findit-media" \
     --set-secrets "GEMINI_API_KEY=gemini-api-key:latest"
   ```
