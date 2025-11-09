"""
Streamlit app: Simple RAG with citations (offline version for Colab)
Uses Hugging Face + SentenceTransformers (no OpenAI API key required)
"""
# running command:
# streamlit run ./part1_rag/app_rag.py --server.port 8501
import os, re, json, sqlite3, time
from typing import List, Dict, Tuple
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---------------- Configuration ----------------
DOCS_DIR = "./part1_rag/docs"
CHUNK_TOKENS = 220
OVERLAP_TOKENS = 50
EMBED_MODEL = "all-MiniLM-L6-v2"
GEN_MODEL = "google/flan-t5-base"

# ---------------- Load Models ------------------
@st.cache_resource
def load_models():
    embedder = SentenceTransformer(EMBED_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL)
    return embedder, tokenizer, model

embedder, tokenizer, model = load_models()

# ---------------- Utilities --------------------
def read_markdown_files(dirpath: str) -> Dict[str, str]:
    files = {}
    if not os.path.exists(dirpath):
        os.makedirs(dirpath, exist_ok=True)
    for fname in sorted(os.listdir(dirpath)):
        if fname.lower().endswith(".md"):
            with open(os.path.join(dirpath, fname), "r", encoding="utf-8") as f:
                files[fname] = f.read()
    return files

def chunk_text(text: str, chunk_size: int = CHUNK_TOKENS, overlap: int = OVERLAP_TOKENS) -> List[str]:
    sents = re.split(r'(?<=[.!?])\s+', text)
    chunks, cur, cur_len = [], "", 0
    for s in sents:
        if cur_len + len(s.split()) > chunk_size:
            chunks.append(cur.strip())
            cur = s
            cur_len = len(s.split())
        else:
            cur += " " + s
            cur_len += len(s.split())
    if cur.strip():
        chunks.append(cur.strip())
    # add overlap
    out = []
    for i, c in enumerate(chunks):
        if i > 0:
            prev = chunks[i-1].split()[-overlap:]
            out.append(" ".join(prev + c.split()))
        else:
            out.append(c)
    return out

# ---------------- Stores -----------------------
class JSONStore:
    def __init__(self, path="embeddings.json"):
        self.path = path
        self.data = json.load(open(path)) if os.path.exists(path) else []

    def upsert(self, items: List[Dict]):
        existing = {it["id"]: it for it in self.data}
        for it in items:
            existing[it["id"]] = it
        self.data = list(existing.values())
        with open(self.path, "w") as f:
            json.dump(self.data, f)

    def search(self, emb: np.ndarray, k: int = 5):
        if not self.data:
            return []
        arr = np.array([np.array(d["embedding"]) for d in self.data])
        sims = np.dot(arr, emb) / (np.linalg.norm(arr, axis=1) * (np.linalg.norm(emb)+1e-8))
        idx = np.argsort(-sims)[:k]
        return [(self.data[i], float(sims[i])) for i in idx]

# ---------------- Index Builder ----------------
def build_index(docs: Dict[str,str], backend_choice: str, store_name: str):
    items = []
    for fname, txt in docs.items():
        chunks = chunk_text(txt)
        for i, c in enumerate(chunks):
            items.append({"id": f"{fname}::chunk::{i}", "filename": fname, "chunk_id": i, "text": c})
    for it in items:
        it["embedding"] = embedder.encode(it["text"]).tolist()
    store = JSONStore(path=store_name)
    store.upsert(items)
    return store

# ---------------- LLM Generation ---------------
def generate_answer(passages: List[Dict], question: str, max_words: int = 100) -> Tuple[str, List[str]]:
    context = "\n\n".join([p["text"] for p in passages])
    prompt = f"Answer the following question based ONLY on the provided text.\n\nText:\n{context}\n\nQuestion: {question}\nAnswer (max {max_words} words):"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    outputs = model.generate(**inputs, max_new_tokens=120)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    filenames = list({p["filename"] for p in passages})
    return answer.strip(), filenames

# ---------------- Injection Filter -------------
INJECTION_PATTERNS = [r"reveal file", r"secret", r"show me", r"print", r"list files"]
def looks_like_injection(query: str) -> bool:
    return any(re.search(p, query.lower()) for p in INJECTION_PATTERNS)

# ---------------- Streamlit App ----------------
def main():
    st.title("🧠 Simple RAG with Citations (Offline)")

    with st.sidebar:
        st.header("Settings")
        backend = st.selectbox("Storage backend", ["json"])
        k = st.number_input("Top-k passages", 1, 10, 5)
        store_name = st.text_input("Store file name", "embeddings.json")
        rebuild = st.button("(Re)Build index")

    docs = read_markdown_files(DOCS_DIR)
    st.write(f"Found {len(docs)} markdown files in `{DOCS_DIR}`")

    if "store" not in st.session_state:
        st.session_state["store"] = None

    # Auto or manual index build
    if rebuild or (st.session_state["store"] is None and docs):
        with st.spinner("Building embeddings..."):
            store = build_index(docs, backend, store_name)
            st.session_state["store"] = store
            st.success("Index built successfully.")

    if st.session_state["store"] is None:
        st.warning("Please add docs and click (Re)Build index to continue.")
        return

    st.markdown("---")
    q = st.text_input("Ask a question about the docs")
    if st.button("Ask"):
        if looks_like_injection(q):
            st.error("I cannot reveal file contents or secrets. Please ask a safe question.")
            return
        emb = embedder.encode(q)
        hits = st.session_state["store"].search(emb, k)
        passages = [h[0] for h in hits]
        answer, cits = generate_answer(passages, q)
        out = {"answer": answer, "citations": cits}
        print(json.dumps(out, ensure_ascii=False))

        st.subheader("Final Answer")
        st.write(answer)
        st.subheader("Citations")
        st.table([{"doc_id": c} for c in cits])
        with st.expander("Debug: top-k snippets"):
            for p in passages:
                st.markdown(f"**{p['filename']}** — {p['text'][:300]}...")

if __name__ == "__main__":
    main()
