# RAG Eval Lab

Document Q&A with cited sources, plus evaluation of both retrieval and generated answers.

**Features:** section-aware chunking, BM25 + dense (Qdrant, saved on disk) + RRF fusion, cross-encoder reranking, query decomposition, correctness and faithfulness grading.

```mermaid
flowchart LR
  Q[Question] --> P[Rewrite / decompose] --> B[BM25] & D[Qdrant dense] --> F[RRF] --> R[Reranker] --> L[LLM answer + citations]
```

## Run
```bash
python -m venv .venv            # Python 3.12
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # add your API key
streamlit run app.py
```

## API (optional)
```bash
python -m uvicorn api:app       # second terminal; try http://127.0.0.1:8000/docs
```
Then switch on "Use FastAPI backend" in the sidebar. The API has no authentication, so keep it local.

Also included: streaming answers, exact-match caching (`cache.db`), request logs (`logs/`, includes question text), citation check and a basic prompt-injection filter.

## Evaluate
```bash
python evaluate.py                          # retrieval, no API key needed
python evaluate.py --answers                # LLM answers
python evaluate.py --answers --decompose    # with query decomposition
python -m pytest
```
The dataset (fictional service manual, 23 questions, 6 unanswerable) is in `datasets/automotive`.

## Results
_Paste your own results, before and after each feature._
| Chunking (hybrid+rerank) | hit@1 |
|---|---|
| 80 words | 0.41 |
| 160 words | 0.59 |
| Section-aware | 0.94 |

17 answerable questions on one small synthetic manual, so treat as indicative.

## What failed and why
_Write your own observations._


## Limitations
- One small synthetic document, so differences of one or two questions are noise
- The answer judge is an LLM; spot-check its verdicts
- No OCR for scanned PDFs, no authentication
- The injection filter is pattern based and easy to bypass
