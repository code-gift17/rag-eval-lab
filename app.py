import json
import os

import httpx
import pandas as pd
import streamlit as st

import evaluate
import llm
import service
from rag import METHODS, load_docs, read_upload

st.set_page_config(page_title="RAG Eval Lab", page_icon="🔎", layout="wide")
st.markdown("""<style>
.hero{padding:1.4rem 1.6rem;border-radius:16px;margin-bottom:1rem;
background:linear-gradient(120deg,#4f46e5,#0ea5e9);color:white}
.hero h1{margin:0;font-size:1.9rem;color:white}.hero p{margin:.3rem 0 0;opacity:.9}
</style>
<div class="hero"><h1>🔎 RAG Eval Lab</h1>
<p>Apne documents se sawaal pucho, aur naapo ki retrieval kitna accha hai.</p></div>""",
            unsafe_allow_html=True)


API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


with st.sidebar:
    st.header("Settings")
    files = st.file_uploader("Documents (PDF / TXT / MD)", type=["pdf", "txt", "md"], accept_multiple_files=True)
    method = st.selectbox("Retrieval method", METHODS, index=3)
    strategy = st.radio("Chunking", ["section", "fixed"], horizontal=True)
    size = st.slider("Chunk size (words)", 30, 300, 80, 10, disabled=strategy == "section")
    overlap = st.slider("Overlap (words)", 0, 25, 20, 5, disabled=strategy == "section")
    k = st.slider("Top K", 1, 8, 4)
    decompose = st.toggle("Query decomposition", value=False, disabled=not llm.has_key(),
                          help="Sawaal ko chhoti searches me todta hai aur follow-up samajhta hai. Ek extra API call.")
    if llm.has_key():
        st.success("LLM connected")
    else:
        st.warning("API key nahi hai: sirf relevant passages dikhenge")
    use_api = st.toggle("Use FastAPI backend", value=False, help="Pehle doosre terminal me: python -m uvicorn api:app")
    use_cache = st.toggle("Cache answers", value=True)
    if st.button("Clear chat"):
        st.session_state.history = []
    if st.button("Clear cache"):
        service.clear_cache()

docs = {f.name: read_upload(f.name, f.getvalue()) for f in files} if files else load_docs(evaluate.DATASET / "docs")
if not any(t.strip() for t in docs.values()):
    st.error("In files me text nahi mila (scanned PDF ho sakta hai).")
    st.stop()
retriever = service.build(tuple(sorted(docs.items())), strategy, size, overlap)

chat_tab, eval_tab, log_tab = st.tabs(["💬 Chat", "📊 Evaluation", "🧾 Logs"])


def events(payload):
    if not use_api:
        yield from service.ask_events(**payload)
        return
    with httpx.stream("POST", f"{API_URL}/ask/stream", json=payload, timeout=180) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line:
                yield json.loads(line)


def show_sources(hits, queries=()):
    if len(queries) > 1:
        st.caption("Searches: " + " | ".join(queries))
    with st.expander(f"Sources ({len(hits)})"):
        for n, h in enumerate(hits, 1):
            st.markdown(f"**[{n}] {h['source']}**")
            st.text(h["text"])


with chat_tab:
    a, b = st.columns(2)
    a.metric("Documents", len(docs))
    b.metric("Chunks", len(retriever.chunks))
    if not files:
        st.caption("Automotive manual loaded. Try: *What does code P0301 indicate?*")
    st.session_state.setdefault("history", [])
    box = st.container()
    with box:
        for turn in st.session_state.history:
            st.chat_message("user").write(turn["q"])
            with st.chat_message("assistant"):
                st.markdown(turn["a"])
                show_sources(turn["hits"], turn["queries"])
    question = st.chat_input("Sawaal likho...")
    if question:
        with box:
            st.chat_message("user").write(question)
            with st.chat_message("assistant"):
                payload = dict(question=question, method=method, k=k, strategy=strategy, size=size,
                               overlap=overlap, decompose=decompose, docs=docs, use_cache=use_cache,
                               history=[t["q"] for t in st.session_state.history])
                placeholder = st.empty()
                reply, meta, done = "", None, None
                try:
                    with st.spinner("Kaam chal raha hai..."):
                        for event in events(payload):
                            if event["type"] == "meta":
                                meta = event
                            elif event["type"] == "token":
                                reply += event["text"]
                                placeholder.markdown(reply + " ▌")
                            elif event["type"] == "done":
                                done = event
                            else:
                                st.error(f"Error: {event['message']}")
                except httpx.ConnectError:
                    st.error("API nahi chal rahi. Doosre terminal me `python -m uvicorn api:app` chalao, ya toggle band karo.")
                except Exception as e:
                    st.error(f"Error: {e}")
                if done:
                    placeholder.markdown(reply)
                    for warning in done["warnings"]:
                        st.warning(warning)
                    st.caption(f"{done['latency_ms']} ms" + (" · cache se" if meta["cached"] else ""))
                    show_sources(meta["hits"], meta["queries"])
                    st.session_state.history.append(
                        {"q": question, "a": reply, "hits": meta["hits"], "queries": meta["queries"]})

with eval_tab:
    st.write("Automotive dataset (`datasets/automotive`) pe evaluation. Sidebar ke uploaded files pe nahi chalta.")
    st.subheader("1. Retrieval (LLM nahi chahiye)")
    eval_k = st.number_input("k", 1, 8, 3)
    if st.button("Run retrieval evaluation", type="primary"):
        bar = st.progress(0.0)
        try:
            st.session_state.results = evaluate.run(k=int(eval_k), progress=bar.progress)
        except Exception as e:
            st.error(f"Error: {e}")
    if "results" in st.session_state:
        table = st.session_state.results
        st.dataframe(table, hide_index=True)
        st.bar_chart(table.pivot(index="chunking", columns="method", values="mrr"), stack=False)

    st.subheader("2. LLM answers")
    st.caption(f"Sidebar ka method ({method}), chunk size chunking, Top K aur decomposition setting use hogi. Kuch minute aur {69 if decompose else 46} API calls lagenge.")
    if st.button("Run answer evaluation", disabled=not llm.has_key()):
        bar = st.progress(0.0)
        try:
            st.session_state.answers = evaluate.run_answers(method, k, strategy, size, overlap, decompose, progress=bar.progress)
        except Exception as e:
            st.error(f"Error: {e}")
    if "answers" in st.session_state:
        answers = st.session_state.answers
        st.metric("Passed", f"{(answers['verdict'] == 'PASS').sum()} / {len(answers)}")
        if "faithful" in answers:
            st.metric("Grounded (faithful)", f"{answers['faithful'].eq(True).sum()} / {len(answers)}")
        st.dataframe(evaluate.summarize(answers))
        st.dataframe(answers, hide_index=True)

with log_tab:
    if service.LOG_FILE.exists():
        lines = service.LOG_FILE.read_text(encoding="utf-8").splitlines()[-200:]
        logs = pd.DataFrame([json.loads(line) for line in lines])
        a, b, c = st.columns(3)
        a.metric("Requests", len(logs))
        b.metric("Avg latency (ms)", int(logs["latency_ms"].mean()))
        c.metric("Cache hits", int(logs["cached"].sum()))
        st.dataframe(logs.iloc[::-1], hide_index=True)
    else:
        st.info("Abhi koi request nahi hui.")
