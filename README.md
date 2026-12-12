# Company Policy Q&A Assistant (RAG with citations)

A small REST API that answers employee questions using only the supplied policy documents. Answers cite supporting policy sections; when the available policy evidence does not support an answer, the service returns a refusal. A user interface is not included.

## Quick start: setup, test, run, evaluate

### 1. Create the environment

Use Python 3.11 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate            

pip install -r requirements.txt
cp .env.example .env                 
```

Edit `.env` and set `GEMINI_API_KEY`. Keep this file local; never commit API keys. The health endpoint and automated tests do not need a Gemini key, but live `/ask` requests and evaluation do.

### 2. Run automated checks

With the virtual environment active, run:

```bash
python -m pytest -q
python -m ruff check .
python -m mypy company_policy_qa_assistant tests
```

The tests use fake provider implementations for embeddings and generation, so they run offline and do not call Gemini or require a Gemini API key.

### 3. Start the API

In a terminal from the repository root:

```bash
python -m company_policy_qa_assistant
```

The service listens on port `8000` by default. Set `PORT` in `.env` or the environment to change it.

### 4. Check the service and ask a question

In a second terminal, check health:

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{"status":"ok"}
```

Send a question:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How much paternity leave do I get?"}'
```

An answered response echoes the question and includes `answered: true`, an answer, and citations. Each citation includes the policy filename (without `.md`), its numbered section, and an exact supporting quote. A refusal has `answered: false` and an empty citations array. The API accepts JSON questions of 1–1,000 characters and follows `reference-materials/API_CONTRACT.md`; requests return within the contract's 60-second limit. Invalid requests return a JSON validation error (`422`); provider or other internal failures return a JSON error (`500`), not a refusal.

### 5. Run the 15-question evaluation

With the API still running and the Gemini key configured, run this from the repository root in the second terminal:

```bash
python -m company_policy_qa_assistant.evaluate
```

The evaluator sends all 15 questions from `reference-materials/test_questions.csv`, displays each response, and asks for a manual outcome. It writes `results.csv` to the repository root. For outcomes other than `correct` and `correct_refusal`, it requires an explanatory note. The results file uses the columns and outcome labels specified in the API contract.

## Models and configuration

- **Answer generation:** Google Gemini, default model `gemini-3.5-flash-lite`; temperature is set to `0.0`.
- **Embeddings:** Google `gemini-embedding-001` with its 3,072-dimension default. Using Gemini for both embeddings and generation keeps provider setup to one integration. The full default dimension avoids adding a dimension-reduction step; neither model choice is a measured winner.
- Model names, embedding dimensions and batch size, port, timeouts, policy directory, and retrieval values are configurable. See `.env.example` for defaults.

## Design choices and rationale

| Decision | Reason for the choice | Trade-off / limit |
|---|---|---|
| **One chunk per numbered section** | Keeping the heading and full section body together preserves rules and their conditions, and maps each chunk directly to the API's numbered-section citation. The file and section counts are discovered at runtime. | A broad section can include extra text; sentence-level splitting was avoided because it could separate related bullets or conditions. Opening headers are stored separately from Section 1 so metadata is not misrepresented as numbered evidence; Opening header questions may be refused. |
| **Gemini for generation and embeddings** | `gemini-3.5-flash-lite` was selected as the initial cost/latency-conscious generation model so implementation could proceed without an alternative model comparison. `gemini-embedding-001` uses its full 3,072-dimension output; for the supplied section snapshot this is about 0.56 MiB of raw float32 vectors, so dimensionality reduction offered little storage benefit while adding an untested transformation. | This is a baseline, not a measured model winner. Hosted Gemini requires network access and quota. The index must be re-embedded if the embedding model or dimensions change. |
| **BM25 + vector search, fused with RRF** | BM25 helps with exact policy terms; embeddings help with semantic paraphrases. RRF combines ranks instead of adding raw scores from differently scaled methods. The initial setting is 5 candidates per method, RRF `k=60`, then 5 context sections—a small configurable context budget for the first evaluation. | These values are not tuned. No reranker or independent relevance threshold is used, so relevant sections can be missed and weak matches can reach the model. |
| **Lazy in-memory policy index** | Build the index on the first `/ask` and reuse it for the process lifetime. This avoids a database or persistent-cache service for the small, single-service evaluation. | The first request does the policy embedding work; restart rebuilds the index, and separate processes do not share it. |
| **Prompt-based refusal with schema and citation checks** | The prompt enforces policy-only answers and asks the model to refuse when evidence is insufficient; a fixed refusal keeps the API response shape consistent. JSON schema validation checks structure, while custom citation logic checks retrieved-section membership and source quotes. | No separate classifier or verifier call is made, avoiding another provider round trip. Refusal still depends partly on the model, and quote matching does not prove every answer claim is entailed by its citation. |

## Known limitations

- **Cold starts and provider availability:** Policy chunks are embedded lazily on the first `/ask` request and cached only in the running process. A restart reloads the files and embeds them again, so the first request can be slower and requires Gemini availability. There is no persistent or shared index across multiple service processes.
- **Retrieval is an untuned baseline:** BM25 top 5, vector top 5, RRF `k=60`, and top-5 context are configurable initial settings, not evaluation-optimized values. There is no reranker or independent relevance threshold; weakly related sections can be retrieved, so out-of-scope refusal partly depends on the generation model recognizing insufficient evidence.
- **Citation checks are not a full fact verifier:** They confirm a cited section was retrieved and the quote appears in the source; they do not prove that every generated claim is entailed by the quote. No separate verifier model is used.
- **No employee profile is provided:** The API receives only a question, not the employee's role or eligibility details. It can report conditions stated in policies but cannot confirm which conditions apply to a particular employee.
- **Limited evaluation scope:** The reported counts come from the supplied 15-question set and do not guarantee performance on other employee questions. Temperature `0.0` reduces sampling variation but does not guarantee identical outputs across repeated calls.


## Development and CI

GitHub Actions runs tests, Ruff, and mypy on pushes to `develop` and pull requests targeting `main`. The automated tests are offline; the live evaluation requires the Gemini API key.

The short write-up is at `docs/short_writeup.txt`; the demo video is at `demo/demo_video.mp4`.

## Evaluation results

The submitted 15-question run reports:

- **Correct answers:** 12
- **Correct refusals:** 3
- **Failures:** 0
