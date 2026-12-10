# Company Policy Q&A Assistant

An API-only project for answering employee questions from supplied company policy documents, using policy text as the source of truth and citing supporting sections.

## Local setup

Use Python 3.11 or newer. From the repository root, create and activate a virtual environment, install the dependencies, and copy the environment template:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                # Windows PowerShell: Copy-Item .env.example .env
```

## Run the service

```bash
python -m company_policy_qa_assistant
```

The service listens on `0.0.0.0:8000` by default. Set `PORT` in the environment or `.env` file to use another port. The initial service scaffold exposes `GET /health`:

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{"status":"ok"}
```

## Development checks

Run the test, lint, and type checks from the repository root:

```bash
python -m pytest -q
ruff check .
mypy company_policy_qa_assistant tests
```

GitHub Actions runs the same checks on pushes to `develop` and pull requests targeting `main`. The tests are offline and do not require a Gemini API key.
