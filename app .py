"""
Class 8 Science AI Tutor  -  Streamlit app
RAG pipeline: Haystack + FAISS retrieval over the NCERT Class 8 Science textbook,
answers written by a free open-source Qwen model (no API key needed).

Run:  streamlit run app.py
"""
import os
import re
import json
import time
from pathlib import Path

import numpy as np
import streamlit as st
import torch

from haystack import Document
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.document_stores.faiss import FAISSDocumentStore
from haystack_integrations.components.retrievers.faiss import FAISSEmbeddingRetriever
from haystack_integrations.components.embedders.sentence_transformers import (
    SentenceTransformersDocumentEmbedder,
    SentenceTransformersTextEmbedder,
)
from transformers import AutoTokenizer, AutoModelForCausalLM

# --------------------------------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------------------------------
BASE_DIR    = Path(__file__).parent
CHUNKS_FILE = BASE_DIR / "class8_chunks.jsonl"     # chunks saved by the notebook
CORPUS_FILE = BASE_DIR / "class8_science.jsonl"    # used only if the chunks file is missing
LOG_FILE    = BASE_DIR / "interaction_log.jsonl"

EMB_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K       = 3          # textbook chunks used for each answer
MIN_SCORE   = 0.30       # below this the question is treated as outside the textbook
CHUNK_WORDS = 150
OVERLAP     = 30

FALLBACK = ("I'm focused on Class 8 Science; try re-phrasing your question "
            "using a topic from the textbook.")

SYSTEM_PROMPT = f"""You are a science tutor for Class 8 students.
Rules:
- Answer ONLY using the textbook context given. Never use outside knowledge.
- Use only facts and examples that appear in the context. Do not add your own examples.
- Use simple language in at most 4 sentences.
- You only answer questions about Class 8 Science. Never write poems, stories, essays, advice or suggestions.
- If the question is not a Class 8 Science question, or the answer is not in the context, reply with ONLY this sentence and nothing else:
  "{FALLBACK}" """

# requests such as "write a poem about..." never reach the model
CREATIVE_PATTERN = re.compile(
    r"\b(write|compose|create|make|generate)\b.*\b"
    r"(poem|poetry|story|essay|song|joke|letter|email|lyrics|rap)\b", re.I)

EXAMPLES = [
    "What is a force?",
    "How are winds produced?",
    "What is the difference between an element and a compound?",
]

# --------------------------------------------------------------------------
# 2. PAGE LOOK
# --------------------------------------------------------------------------
st.set_page_config(page_title="Class 8 Science AI Tutor", page_icon="🎓", layout="centered")

st.markdown(
    """
    <style>
    #MainMenu, footer, header {visibility: hidden;}
    .block-container {max-width: 820px; padding-top: 1.4rem; padding-bottom: 6rem;}

    .hero {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #06b6d4 100%);
        border-radius: 22px; padding: 28px 32px; margin-bottom: 1.3rem;
        box-shadow: 0 10px 30px rgba(79, 70, 229, 0.28);
    }
    .hero h1 {color: #ffffff; margin: 0; font-size: 2.1rem; font-weight: 750; letter-spacing: -0.5px;}
    .hero p  {color: #ffffff; opacity: 0.93; margin: 0.45rem 0 0 0; font-size: 1.05rem;}

    [data-testid="stChatMessage"] {
        border-radius: 18px; padding: 14px 18px; margin-bottom: 12px;
        background: rgba(109, 40, 217, 0.07); border: 1px solid rgba(109, 40, 217, 0.14);
    }
    [data-testid="stChatInput"] {border-radius: 16px;}

    div.stButton > button {
        border-radius: 999px; border: 1px solid rgba(109, 40, 217, 0.35);
        padding: 0.45rem 1rem; font-weight: 500; width: 100%;
    }
    div.stButton > button:hover {border-color: #6d28d9; color: #6d28d9;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>🎓 Class 8 Science AI Tutor</h1>
        <p>Ask any question from your NCERT Science textbook.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# 3. LOAD THE TEXTBOOK CHUNKS
# --------------------------------------------------------------------------
def chunk_text(text, size=CHUNK_WORDS, overlap=OVERLAP):
    words = text.split()
    if not words:
        return []
    if len(words) <= size:
        return [" ".join(words)]
    chunks, step = [], size - overlap
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if len(piece) < 40 and chunks:
            break
        chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


def load_chunks():
    if CHUNKS_FILE.exists():
        with open(CHUNKS_FILE, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if CORPUS_FILE.exists():
        chunks = []
        with open(CORPUS_FILE, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                for i, c in enumerate(chunk_text(rec["content"])):
                    chunks.append({
                        "chunk_id": f"ch{rec['chapter_number']}_sec{rec['section_number']}_c{i}",
                        "chapter_number": rec["chapter_number"],
                        "chapter_title": rec["chapter_title"],
                        "section_title": rec["section_title"],
                        "content": c,
                    })
        return chunks
    st.error("Textbook data not found. Put `class8_chunks.jsonl` (or `class8_science.jsonl`) "
             "in the same folder as app.py.")
    st.stop()

# --------------------------------------------------------------------------
# 4. RETRIEVER (Haystack + FAISS) - built once and cached
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_retriever():
    chunks = load_chunks()
    documents = [
        Document(
            id=c["chunk_id"],
            content=f"{c['section_title']}. {c['content']}",
            meta={
                "chapter_number": int(c["chapter_number"]),
                "chapter_title": c["chapter_title"],
                "section_title": c["section_title"],
                "text": c["content"],
            },
        )
        for c in chunks
    ]

    doc_embedder = SentenceTransformersDocumentEmbedder(model=EMB_MODEL, normalize_embeddings=True)
    doc_embedder.warm_up()
    documents = doc_embedder.run(documents)["documents"]
    vectors = {d.id: np.array(d.embedding, dtype="float32") for d in documents}

    store = FAISSDocumentStore(embedding_dim=384)
    store.write_documents(documents, policy=DuplicatePolicy.OVERWRITE)

    text_embedder = SentenceTransformersTextEmbedder(model=EMB_MODEL, normalize_embeddings=True)
    text_embedder.warm_up()
    retriever = FAISSEmbeddingRetriever(document_store=store, top_k=TOP_K)
    return text_embedder, retriever, vectors


def retrieve(question):
    text_embedder, retriever, vectors = load_retriever()
    q = np.array(text_embedder.run(text=question)["embedding"], dtype="float32")
    q = q / np.linalg.norm(q)
    docs = retriever.run(query_embedding=q.tolist())["documents"]
    hits = []
    for d in docs:
        v = vectors[d.id]
        hits.append({
            "score": float(np.dot(q, v / np.linalg.norm(v))),      # cosine similarity
            "chapter": f"Chapter {d.meta['chapter_number']}: {d.meta['chapter_title']}",
            "section": d.meta["section_title"],
            "content": d.meta["text"],
        })
    hits.sort(key=lambda h: -h["score"])
    return hits

# --------------------------------------------------------------------------
# 5. LANGUAGE MODEL (free Qwen model) - loaded once and cached
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_llm():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # 3B model on a GPU, smaller 1.5B model on a CPU-only computer.
    # You can force a model with:  set TUTOR_MODEL=Qwen/Qwen2.5-3B-Instruct
    default = "Qwen/Qwen2.5-3B-Instruct" if device == "cuda" else "Qwen/Qwen2.5-1.5B-Instruct"
    name = os.environ.get("TUTOR_MODEL", default)
    tok = AutoTokenizer.from_pretrained(name)
    llm = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    return tok, llm, device


def generate(question, hits):
    tok, llm, device = load_llm()
    context = "\n\n".join(h["content"] for h in hits)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Textbook context:\n{context}\n\nQuestion: {question}"},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to(device)
    with torch.no_grad():
        output = llm.generate(**inputs, max_new_tokens=250, do_sample=False)
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()

# --------------------------------------------------------------------------
# 6. THE RAG PIPELINE
# --------------------------------------------------------------------------
def answer_question(question):
    """Returns (answer, sources). Sources are empty for the fallback message."""
    hits = retrieve(question)

    if not hits or CREATIVE_PATTERN.search(question) or hits[0]["score"] < MIN_SCORE:
        answer = FALLBACK
    else:
        answer = generate(question, hits)
        low = answer.lower()
        if "i'm focused on class 8 science" in low or "could not find this" in low:
            answer = FALLBACK

    with open(LOG_FILE, "a", encoding="utf-8") as f:          # log every interaction
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "question": question, "answer": answer},
                           ensure_ascii=False) + "\n")

    if answer == FALLBACK:
        return answer, []
    sources = [{"chapter": h["chapter"], "section": h["section"],
                "snippet": h["content"][:240].rstrip() + "…"} for h in hits]
    return answer, sources

# --------------------------------------------------------------------------
# 7. CHAT INTERFACE (session state keeps the conversation)
# --------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending" not in st.session_state:
    st.session_state.pending = None


def set_pending(q):
    st.session_state.pending = q


def clear_chat():
    st.session_state.messages = []


def show_sources(sources):
    with st.expander("📖 Textbook sources"):
        for s in sources:
            st.markdown(f"**{s['chapter']}** · *{s['section']}*")
            st.caption(s["snippet"])


# load the retriever and the model on the first visit
if "ready" not in st.session_state:
    with st.spinner("Getting your tutor ready (first time only)…"):
        load_retriever()
        load_llm()
    st.session_state.ready = True

# show the conversation so far
for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🧑‍🎓" if m["role"] == "user" else "🎓"):
        st.markdown(m["content"])
        if m.get("sources"):
            show_sources(m["sources"])

# starter questions (only before the first message)
examples_box = st.empty()
if not st.session_state.messages and not st.session_state.pending:
    with examples_box.container():
        cols = st.columns(len(EXAMPLES))
        for col, q in zip(cols, EXAMPLES):
            col.button(q, on_click=set_pending, args=(q,), key=f"ex_{q}")

prompt = st.chat_input("Ask a question from your Science textbook…")
if st.session_state.pending:
    prompt, st.session_state.pending = st.session_state.pending, None

if prompt:
    examples_box.empty()
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🎓"):
        with st.spinner("Looking through your textbook…"):
            answer, sources = answer_question(prompt)
        st.markdown(answer)
        if sources:
            show_sources(sources)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})

if st.session_state.messages:
    st.button("🗑️ New chat", on_click=clear_chat)
