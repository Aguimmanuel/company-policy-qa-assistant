# Company Policy Q&A Assistant

An API-only project for answering employee questions from supplied company policy documents, using policy text as the source of truth and citing supporting sections.

## Policy documents

Markdown policy files are stored in `policies/`. The loader discovers each file and its numbered level-two sections at runtime; document and section totals are not hard-coded. Each numbered section becomes a chunk. Missing, unreadable, or malformed input fails clearly rather than returning a partial set of policy chunks.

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

The service listens on `0.0.0.0:8000` by default. Set `PORT` in the environment or `.env` file to use another port. The initial API scaffold exposes `GET /health`:

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{"status":"ok"}
```

## Gemini provider settings

The provider adapter defaults to `gemini-3.5-flash-lite` for generation and `gemini-embedding-001` with 3,072 dimensions for embeddings. Set `GEMINI_API_KEY` in the ignored local `.env` file before making provider calls; the health endpoint and offline tests do not need a key. `EMBEDDING_BATCH_SIZE` controls texts sent per embedding request. Batching reduces request overhead, not token processing or model cost.

## Retrieval defaults

Use local BM25 top 5 and cosine-similarity top 5 candidates, fuse their ranks with Reciprocal Rank Fusion (`k=60`), and pass the top 5 sections as context. These values are configurable and untuned; no reranker is included initially. The retriever combines ranks rather than adding raw BM25 and vector scores.

## API schemas

Pydantic models define the request and response shapes and validate the JSON draft returned by the generation model. Structural citation rules are checked by the schemas; confirming that a citation belongs to retrieved policy text and that its quote matches the source remains a separate service-layer check.

## Development checks

Run the test, lint, and type checks from the repository root:

```bash
python -m pytest -q
ruff check .
mypy company_policy_qa_assistant tests
```

GitHub Actions runs the same checks on pushes to `develop` and pull requests targeting `main`. The tests are offline and do not require a Gemini API key.
