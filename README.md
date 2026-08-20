# SentinelAI

SentinelAI is a document question-answering system built with FastAPI, PostgreSQL, pgvector, transformer embeddings, cross-encoder reranking, and extractive question answering.

The system ingests documents, converts them into semantic chunks, stores vector embeddings in PostgreSQL, retrieves relevant evidence, reranks candidate chunks, and returns grounded answers with source citations.

A key design goal is hallucination resistance. If the requested information is not supported by the retrieved documents, SentinelAI rejects the question instead of generating an unsupported answer.

## Features

- PDF and text document ingestion
- Semantic document chunking
- Vector embedding generation
- PostgreSQL + pgvector vector storage
- Semantic similarity retrieval
- Cross-encoder reranking
- Extractive question answering
- SQuAD2-style no-answer detection
- Grounded answers with source citations
- Unsupported-question rejection
- Automated RAG evaluation framework
- FastAPI REST API
- Alembic database migrations
- Pytest regression tests
- Dockerized PostgreSQL with pgvector

## Architecture

```text
Document Upload
      |
      v
Text Extraction
      |
      v
Document Chunking
      |
      v
Embedding Generation
      |
      v
PostgreSQL + pgvector
      |
      v
Vector Candidate Retrieval
      |
      v
Cross-Encoder Reranking
      |
      v
Extractive Question Answering
      |
      v
No-Answer Detection
      |
      +------ Unsupported ------> Reject Question
      |
      v
Grounded Answer + Source Citation
```

## Evaluation Results

SentinelAI includes a synthetic evaluation corpus and a 25-question RAG benchmark covering:

- factual extraction
- semantic retrieval
- paraphrased questions
- source attribution
- unsupported-question rejection
- hallucination resistance

Latest evaluation:

| Metric | Result |
| --- | ---: |
| Evaluation cases | 25 |
| Retrieval accuracy | 100% |
| Retrieval hit rate | 100% |
| Rejection accuracy | 100% |
| Answer accuracy | 92% |
| Citation accuracy | 100% |
| Average latency | 0.94 s |
| P50 latency | 0.64 s |
| P95 latency | 0.77 s |

The two answer-level misses in the current benchmark are partial-answer formatting cases rather than retrieval failures.

Detailed benchmark results are available in:

```text
evaluation/rag_eval_results.json
```

## Tech Stack

### Backend

- Python 3.10
- FastAPI
- SQLAlchemy
- Alembic
- Pydantic

### Retrieval

- PostgreSQL
- pgvector
- Sentence Transformers
- semantic vector similarity
- cross-encoder reranking

### Question Answering

- Hugging Face Transformers
- `deepset/roberta-base-squad2`
- PyTorch
- extractive question answering
- no-answer confidence detection

### Testing and Evaluation

- Pytest
- FastAPI TestClient
- custom RAG evaluation pipeline

### Infrastructure

- Docker
- Docker Compose
- PostgreSQL 16
- pgvector

## Project Structure

```text
sentinel-ai/
├── backend/
│   ├── alembic/
│   ├── app/
│   │   ├── api/
│   │   ├── db/
│   │   ├── models/
│   │   ├── schemas/
│   │   └── services/
│   ├── tests/
│   ├── uploads/
│   ├── alembic.ini
│   └── requirements.txt
├── evaluation/
│   ├── sample_docs/
│   ├── ingest_eval_corpus.py
│   ├── rag_eval_dataset.json
│   ├── rag_eval_results.json
│   └── run_rag_eval.py
├── docker-compose.yml
├── .gitignore
└── README.md
```

## Local Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd sentinel-ai
```

### 2. Create a virtual environment

Windows:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a local `.env` file from the provided example.

Windows:

```powershell
Copy-Item .env.example .env
```

macOS/Linux:

```bash
cp .env.example .env
```

### 5. Start PostgreSQL and pgvector

From the repository root:

```bash
docker compose up -d
```

Verify that the database is running:

```bash
docker compose ps
```

### 6. Run database migrations

From the `backend` directory:

```bash
alembic upgrade head
```

### 7. Start the API

```bash
uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

## Example RAG Request

Endpoint:

```text
POST /rag/answer
```

Example request:

```json
{
  "query": "How long is the SmartHub warranty?",
  "top_k": 3,
  "similarity_threshold": 0.25
}
```

Example grounded answer:

```json
{
  "answer": "two years",
  "sources": [
    {
      "filename": "product_manual.txt",
      "chunk_index": 0
    }
  ],
  "retrieval_count": 1
}
```

If the requested information is not present in the documents, SentinelAI returns:

```json
{
  "answer": "I could not find that information in the provided documents.",
  "sources": [],
  "retrieval_count": 0
}
```

For example:

```text
What color is the SmartHub?
```

is intentionally rejected because the evaluation document does not specify the SmartHub's color.

## Run Tests

From the `backend` directory:

```bash
pytest -v
```

Current regression suite:

```text
4 passed
```

## Run the RAG Evaluation

Start the API first.

Then, from the repository root:

```bash
python evaluation/run_rag_eval.py
```

The evaluation framework measures:

- retrieval accuracy
- retrieval hit rate
- rejection accuracy
- answer accuracy
- citation accuracy
- average latency
- P50 latency
- P95 latency

## Design Decisions

### PostgreSQL + pgvector

Document metadata, chunks, and embeddings are stored in PostgreSQL. pgvector provides vector similarity search without requiring a separate vector database.

### Cross-Encoder Reranking

Vector similarity is used for initial candidate retrieval. A cross-encoder reranker then evaluates the relationship between the question and retrieved chunks to improve evidence selection.

### Extractive Question Answering

SentinelAI uses extractive QA for document-grounded factual questions. This constrains answers to information contained in retrieved document text and reduces hallucination risk.

### No-Answer Detection

Retrieving a semantically related document does not guarantee that it contains the requested fact. No-answer detection allows SentinelAI to reject unsupported questions rather than forcing an answer.

### Evaluation-Driven Development

The project includes a reproducible benchmark rather than relying only on manually selected examples. Retrieval, answer quality, rejection behavior, citations, and latency are evaluated separately.

## Limitations

- The current benchmark contains 25 questions and a small synthetic document corpus.
- Extractive QA is primarily designed for factual questions rather than long-form generation or summarization.
- Local model inference performance depends on available hardware.
- The current system is a portfolio implementation rather than a horizontally scaled production deployment.

## Future Improvements

- hybrid BM25 + vector retrieval
- larger and more diverse evaluation datasets
- semantic answer-quality evaluation
- API authentication and authorization
- structured logging and observability
- asynchronous inference
- model performance profiling
- FastAPI service containerization
- CI/CD pipeline for automated testing and evaluation

## Privacy

The public evaluation corpus uses synthetic data only.

Personal source documents, uploaded user files, environment variables, virtual environments, Python caches, and other local artifacts are excluded from version control.