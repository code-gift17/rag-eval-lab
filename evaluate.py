"""Evaluate retrieval (no LLM) or generated answers (LLM) on a dataset.

hit@k    : share of questions where ALL evidence pieces are in the top k chunks
recall@k : average share of evidence pieces found in the top k chunks
MRR      : average of 1/rank of the first chunk containing any evidence
Questions without evidence (unanswerable) are skipped for retrieval.
"""
import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

import llm
from rag import METHODS, Retriever, load_docs, make_chunks

DATASET = Path(__file__).parent / "datasets" / "automotive"
CHUNKING = [("40 words", "fixed", 40, 10), ("80 words", "fixed", 80, 20),
            ("160 words", "fixed", 160, 40), ("section", "section", 0, 0)]


def load_questions():
    return json.loads((DATASET / "questions.json").read_text(encoding="utf-8"))


def normalize(text):
    return " ".join(text.lower().split())


def score(retriever, questions, method, k):
    hit = recall = mrr = 0.0
    answerable = [q for q in questions if q["evidence"]]
    for q in answerable:
        wanted = [normalize(e) for e in q["evidence"]]
        found, first = set(), 0
        for rank, chunk in enumerate(retriever.search(q["question"], method, k), 1):
            if chunk["source"] != q["source"]:
                continue
            here = {e for e in wanted if e in normalize(chunk["text"])}
            if here and not first:
                first = rank
            found |= here
        hit += len(found) == len(wanted)
        recall += len(found) / len(wanted)
        mrr += 1 / first if first else 0
    n = len(answerable)
    return hit / n, recall / n, mrr / n


def run(methods=METHODS, k=3, progress=None):
    docs, questions = load_docs(DATASET / "docs"), load_questions()
    rows = []
    for label, strategy, size, overlap in CHUNKING:
        retriever = Retriever(make_chunks(docs, strategy, size, overlap))
        for method in methods:
            hit, recall, mrr = score(retriever, questions, method, k)
            rows.append({"chunking": label, "method": method, f"hit@{k}": round(hit, 3),
                         f"recall@{k}": round(recall, 3), "mrr": round(mrr, 3)})
            if progress:
                progress(len(rows) / (len(CHUNKING) * len(methods)))
    return pd.DataFrame(rows)


def run_answers(method="hybrid+rerank", k=4, strategy="section", size=80, overlap=20,
                decompose=False, delay=None, progress=None):
    """Answer every question and let the LLM judge it. 2 API calls each, 3 with decomposition."""
    delay = float(os.getenv("LLM_DELAY", "6")) if delay is None else delay
    retriever = Retriever(make_chunks(load_docs(DATASET / "docs"), strategy, size, overlap))
    questions = load_questions()
    rows = []
    out = DATASET / ("answers_decompose.csv" if decompose else "answers.csv")
    for n, q in enumerate(questions, 1):
        row = {"id": q["id"], "type": q["type"], "question": q["question"], "expected": q["expected"]}
        try:
            if decompose:
                queries = llm.plan_queries(q["question"])
                row["queries"] = " | ".join(queries)
                time.sleep(delay)
                hits = retriever.multi_search(queries, method, k)
            else:
                hits = retriever.search(q["question"], method, k)
            row["answer"] = llm.answer(q["question"], hits)
            time.sleep(delay)
            correct, faithful = llm.judge(q["question"], q["expected"], row["answer"], hits)
            row.update(verdict="PASS" if correct else "FAIL", faithful=faithful)
            time.sleep(delay)
        except Exception as e:
            row.update(verdict="ERROR", answer=row.get("answer", f"{type(e).__name__}: {e}"))
        rows.append(row)
        pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")  # keep partial results
        if progress:
            progress(n / len(questions))
    return pd.DataFrame(rows)


def summarize(table):
    faithful = table["faithful"].eq(True) if "faithful" in table else False
    passed = table.assign(passed=table["verdict"] == "PASS", errors=table["verdict"] == "ERROR",
                          grounded=faithful)
    return passed.groupby("type")[["passed", "grounded", "errors"]].sum().join(passed.groupby("type").size().rename("total"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--answers", action="store_true", help="evaluate LLM answers (needs API key)")
    parser.add_argument("--decompose", action="store_true", help="use query decomposition with --answers")
    args = parser.parse_args()
    if args.answers:
        if not llm.has_key():
            raise SystemExit("LLM_API_KEY is missing in .env")
        table = run_answers(args.methods[-1], decompose=args.decompose, progress=lambda p: print(f"{p:.0%}", flush=True))
        print(summarize(table).to_string())
        print(f"\nDetails are in {DATASET}")
    else:
        table = run(args.methods, args.k)
        print(table.to_string(index=False))
        table.to_csv(DATASET / "retrieval.csv", index=False)
