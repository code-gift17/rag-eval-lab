"""Chunking + retrieval: BM25, dense (Qdrant), hybrid (RRF) and hybrid + rerank."""
import atexit
import hashlib
import math
import warnings
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

METHODS = ["bm25", "dense", "hybrid", "hybrid+rerank"]
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
HEADING = re.compile(r"^(SECTION\s+\d+\b.*|\d+\.\d+\s+\S.*|#{1,6}\s+\S.*)$")


def load_docs(folder="data"):
    docs = {}
    for p in sorted(Path(folder).glob("*")):
        if p.suffix.lower() in {".md", ".txt"}:
            docs[p.name] = p.read_text(encoding="utf-8", errors="ignore")
    return docs


def read_upload(name, data: bytes):
    if name.lower().endswith(".pdf"):
        import io
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
    return data.decode("utf-8", errors="ignore")


def chunk_docs(docs, size=80, overlap=20):
    """Word-based sliding window. Returns [{'source', 'text'}]."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    chunks = []
    for name, text in docs.items():
        words = text.split()
        for start in range(0, len(words), size - overlap):
            chunks.append({"source": name, "text": " ".join(words[start:start + size])})
            if start + size >= len(words):
                break
    return chunks


def chunk_sections(docs, max_words=200, overlap=40):
    """One chunk per section/subsection. Each chunk starts with its heading path."""
    chunks = []
    for name, text in docs.items():
        top, sub, body = "", "", []

        def flush():
            if not " ".join(body).strip():
                return
            title = " > ".join(t for t in (top, sub) if t)
            for part in chunk_docs({name: "\n".join(body)}, max_words, overlap):
                chunks.append({"source": name, "text": f"{title}: {part['text']}" if title else part["text"]})

        for line in text.splitlines():
            line = line.strip()
            if not line or set(line) <= set("=-_*"):
                continue
            if HEADING.match(line):
                flush()
                body.clear()
                title = line.lstrip("# ")
                if line.startswith("SECTION") or (line.startswith("# ")):
                    top, sub = title, ""
                else:
                    sub = title
            else:
                body.append(line)
        flush()
    return chunks


def make_chunks(docs, strategy="section", size=80, overlap=20):
    if strategy == "section":
        return chunk_sections(docs)
    return chunk_docs(docs, size, overlap)


def tokenize(text):
    return re.findall(r"\w+", text.lower())


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(EMBED_MODEL)


@lru_cache(maxsize=1)
def _reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2")


@lru_cache(maxsize=1)
def _qdrant():
    """Embedded Qdrant saved on disk. Only one process can open the folder at a time."""
    from qdrant_client import QdrantClient
    try:
        client = QdrantClient(path=str(Path(__file__).parent / "qdrant_data"))
        atexit.register(client.close)  # avoids a noisy error at shutdown
        return client
    except RuntimeError:
        warnings.warn("qdrant_data is in use by another process; using an in-memory index")
        return QdrantClient(":memory:")


class Retriever:
    def __init__(self, chunks):
        if not chunks:
            raise ValueError("No text found in the documents")
        self.chunks = chunks
        self.tf = [Counter(tokenize(c["text"])) for c in chunks]
        self.lengths = [sum(t.values()) for t in self.tf]
        self.avg_len = sum(self.lengths) / len(chunks) or 1
        self.df = Counter(word for t in self.tf for word in t)
        self._collection = None

    def bm25(self, query, k1=1.5, b=0.75):
        n = len(self.chunks)
        scores = []
        for tf, length in zip(self.tf, self.lengths):
            score = 0.0
            for w in set(tokenize(query)):
                if w in tf:
                    idf = math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    score += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * length / self.avg_len))
            scores.append(score)
        return sorted(range(n), key=lambda i: -scores[i])

    def _index(self):
        """Embed once and store in Qdrant; reuse the collection if the chunks are unchanged."""
        if self._collection:
            return self._collection
        from qdrant_client import models
        key = EMBED_MODEL + "".join(c["source"] + "\0" + c["text"] + "\0" for c in self.chunks)
        name = "c_" + hashlib.sha1(key.encode()).hexdigest()[:16]
        db = _qdrant()
        if not (db.collection_exists(name) and db.count(name).count == len(self.chunks)):
            vectors = [v.tolist() for v in _embedder().passage_embed([c["text"] for c in self.chunks])]
            if db.collection_exists(name):
                db.delete_collection(name)
            db.create_collection(name, vectors_config=models.VectorParams(
                size=len(vectors[0]), distance=models.Distance.COSINE))
            db.upload_points(name, [models.PointStruct(id=i, vector=v, payload=self.chunks[i])
                                    for i, v in enumerate(vectors)], wait=True)
        self._collection = name
        return name

    def dense(self, query):
        name = self._index()
        vector = next(iter(_embedder().query_embed(query))).tolist()
        found = _qdrant().query_points(name, query=vector, limit=len(self.chunks)).points
        return [p.id for p in found]

    def hybrid(self, query, c=60):
        """Reciprocal Rank Fusion of BM25 and dense rankings."""
        fused = Counter()
        for ranking in (self.bm25(query), self.dense(query)):
            for rank, i in enumerate(ranking):
                fused[i] += 1 / (c + rank + 1)
        return [i for i, _ in fused.most_common()]

    def search(self, query, method="hybrid+rerank", k=4):
        if method == "bm25":
            ids = self.bm25(query)
        elif method == "dense":
            ids = self.dense(query)
        elif method == "hybrid":
            ids = self.hybrid(query)
        elif method == "hybrid+rerank":
            candidates = self.hybrid(query)[:20]
            scores = list(_reranker().rerank(query, [self.chunks[i]["text"] for i in candidates]))
            ids = [i for _, i in sorted(zip(scores, candidates), key=lambda x: -x[0])]
        else:
            raise ValueError(f"Unknown method: {method}")
        return [self.chunks[i] for i in ids[:k]]

    def multi_search(self, queries, method="hybrid+rerank", k=4):
        """Search each query and merge the results in turn, without duplicates."""
        results = [self.search(q, method, k) for q in queries]
        merged, seen = [], set()
        for rank in range(k):
            for hits in results:
                if rank < len(hits) and id(hits[rank]) not in seen:
                    seen.add(id(hits[rank]))
                    merged.append(hits[rank])
        return merged[:max(k, min(len(queries) * 2, len(merged)))]
