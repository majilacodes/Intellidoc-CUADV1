# LexEye

- `frontend`: Next.js app for PDF upload, clause extraction, and **Doc QnA** (chat with the contract)
- `backend-api`: FastAPI service using your existing CUAD + embedding + Supabase + Gemini pipeline. After `/analyze`, chunk embeddings are stored in memory for `/chat` (retrieve relevant excerpts + Gemini answer)

**Doc QnA:** Run analysis first; the API returns a `document_id`. The UI uses it to call `POST /chat` with `{ "document_id", "message" }`. Sessions expire after 24 hours and are limited in count per process (see `backend-api/app/document_store.py`).

## 1) Backend API Setup

```bash
cd backend-api
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create `backend-api/.env` from `backend-api/.env.example` and set:
- `OPENAI_API_KEY`
- `SUPABASE_URL`
- `SUPABASE_KEY`
- `GOOGLE_API_KEY`
- `FRONTEND_ORIGIN=http://localhost:3000`

Run API:

```bash
uvicorn app.main:app --reload --port 8000
```

`POST /analyze` returns **NDJSON** (`application/x-ndjson`): progress lines with `type: "progress"` (labels such as extracting text, chunking, indexing, analyzing clauses), then a final `type: "done"` line with `document_id` and clause results. The web UI streams this to show step-by-step status.

## 2) Frontend Setup

```bash
cd frontend
npm install
cp .env.local.example .env.local
```

Set API URL in `frontend/.env.local`:

```bash
NEXT_PUBLIC_API_URL=http://localhost:8000
```

Run frontend:

```bash
npm run dev
```

Open [http://localhost:3000](http://localhost:3000), upload a PDF, and view extracted clauses.

## Supabase SQL prerequisites

Before analyzing contracts, run these in Supabase SQL editor:
- `backend-api/create_table.sql`
- `backend-api/create_vector_search_function.sql`

Your existing CUAD ingestion flow can continue to be used so `cuad_clauses` is populated.
