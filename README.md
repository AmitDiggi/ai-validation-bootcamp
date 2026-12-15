# ai-validation-bootcamp

A collection of Python exercises for validating AI-generated responses, API data,
and semantic similarity. The examples progress from deterministic checks to
embedding-based and hybrid evaluation.

## What’s included

- **Keyword validation** — checks whether a response contains required terms.
- **API response validation** — checks HTTP responses and validates the expected
  JSON fields.
- **AI client** — sends prompts to an Ollama-compatible `/api/generate` endpoint.
- **Semantic evaluation** — compares sentence embeddings with cosine similarity.
- **Hybrid evaluation** — combines semantic similarity (50%), keyword coverage
  (30%), and business rules (20%). Business-rule failures act as a hard failure
  gate, even when the combined score meets its threshold.

## Project layout

- `ai_validator.py` and `desterministic_rule_validator.py` — deterministic
  response-validation examples.
- `clients/ai_client.py` — HTTP client for an Ollama-compatible generation API.
- `clients/embedding_client.py` and `clients/cosine_similarity.py` — text
  embeddings and cosine similarity.
- `tests/evaluators/` — LLM, semantic, keyword-coverage, and hybrid evaluators.
- `tests/` and the root-level `test_*.py` files — automated tests.
- `day*.py` and `validate_api_response.py` — step-by-step and API-validation
  examples.

## Setup

Use Python 3.9 or later. CI currently tests Python 3.9 and 3.12. From the
repository root, create and activate a virtual environment, then install the
project’s runtime and test dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pytest requests sentence-transformers
```

The embedding client uses the `all-MiniLM-L6-v2` model by default. On its first
use, `sentence-transformers` may download the model.

## Run

Run the automated tests from the repository root:

```bash
python -m pytest -q
```

Run a local keyword-validation example:

```bash
python ai_validator.py
```

The API client defaults to `http://localhost:11434` and the `llama3` model. Start
an Ollama server and make the model available before using the AI client. The
standalone API-response example requests a public JSONPlaceholder endpoint:

```bash
python validate_api_response.py
```

The semantic and hybrid evaluator scripts can also be run from the repository
root; both use the embedding model:

```bash
python tests/evaluators/semantic_evaluator.py
python tests/evaluators/hybrid_evaluator.py
```