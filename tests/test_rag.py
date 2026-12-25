from evaluate import DATASET, load_questions, normalize
from rag import Retriever, chunk_docs, load_docs, make_chunks


def test_chunk_overlap():
    chunks = chunk_docs({"a.txt": " ".join(map(str, range(10)))}, size=4, overlap=2)
    assert chunks[0]["text"] == "0 1 2 3"
    assert chunks[1]["text"] == "2 3 4 5"
    assert chunks[-1]["text"].endswith("9")


def test_bm25_finds_the_code():
    retriever = Retriever(chunk_docs(load_docs(DATASET / "docs")))
    assert "P0301" in retriever.search("What does code P0301 indicate?", "bm25", 1)[0]["text"]


def test_every_evidence_exists_in_its_source():
    docs = load_docs(DATASET / "docs")
    for q in load_questions():
        for evidence in q["evidence"]:
            assert normalize(evidence) in normalize(docs[q["source"]]), (q["id"], evidence)


def test_section_chunks_keep_their_heading():
    chunks = make_chunks(load_docs(DATASET / "docs"))
    vehicle_b = [c["text"] for c in chunks if "Maintenance Record: Vehicle B" in c["text"]]
    assert vehicle_b and "Hose clamp" in vehicle_b[0]
    assert "Vehicle C" not in vehicle_b[0]
    assert not any("=====" in c["text"] for c in chunks)
