"""
Streamlit app: Simple RAG with citations (hosted LLM version)
Uses SentenceTransformers for embeddings and OpenAI API for answer generation
"""

import os, re, json
from typing import List, Dict, Tuple
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# ---------------- Configuration ----------------
DOCS_DIR = "./part1_rag/docs"
CHUNK_TOKENS = 220
OVERLAP_TOKENS = 50
EMBED_MODEL = "all-MiniLM-L6-v2"
STORE_DEFAULT = "embeddings.json"

# ---------------- Load Models ------------------
@st.cache_resource
def load_embedder():
    return SentenceTransformer(EMBED_MODEL)

embedder = load_embedder()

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

    """
    Split a long text into smaller chunks with optional token overlap.

    The text is first split into sentences. Sentences are accumulated into chunks
    until the chunk reaches the specified size (in tokens/words). Overlapping tokens
    from the previous chunk are prepended to the current chunk to preserve context.

    Args:
        text (str): The input text to be split into chunks.
        chunk_size (int, optional): Maximum number of tokens (words) per chunk. Defaults to CHUNK_TOKENS.
        overlap (int, optional): Number of tokens to overlap between consecutive chunks. Defaults to OVERLAP_TOKENS.

    Returns:
        List[str]: A list of text chunks with the specified overlap.

    Example:
        text = "This is the first sentence. This is the second sentence."
        chunks = chunk_text(text, chunk_size=5, overlap=2)
        # Output: ["This is the first sentence.", "first sentence. This is the second sentence."]
    """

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
    def __init__(self, path=STORE_DEFAULT):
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
def build_index(docs: Dict[str,str], store_name: str):

    """
    Build an embedding-based index from a collection of documents for semantic search.

    Each document is split into chunks, embeddings are computed for each chunk, 
    and the resulting items are stored in a JSON-backed store for later retrieval.

    Args:
        docs (Dict[str, str]): A dictionary mapping filenames to their textual content.
        store_name (str): Path or name of the JSON file to store the indexed embeddings.

    Returns:
        JSONStore: An instance of the JSONStore containing the indexed chunks and embeddings.

    Example:
        docs = {"file1.md": "Some text content", "file2.md": "More content"}
        store = build_index(docs, "my_index.json")
    """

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

# ---------------- Injection Filter -------------
INJECTION_PATTERNS = [r"reveal file", r"secret", r"show me", r"print", r"list files"]
def looks_like_injection(query: str) -> bool:
    return any(re.search(p, query.lower()) for p in INJECTION_PATTERNS)

# ---------------- OpenAI Client ----------------
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", st.secrets.get("OPENAI_API_KEY")))

def generate_answer(passages: List[Dict], question: str, max_words: int = 100) -> Tuple[str, List[str]]:

    """
    Generate an answer to a user question using a hosted LLM and a set of retrieved passages.

    The function constructs a prompt that instructs the LLM to answer the question
    based solely on the provided text passages. It then returns both the generated
    answer and the list of source filenames used.

    Args:
        passages (List[Dict]): A list of passages, where each passage is a dictionary
            containing at least the keys:
                - "text": The textual content of the passage.
                - "filename": The source document filename.
        question (str): The user’s question to answer.
        max_words (int, optional): Maximum number of words allowed in the answer. Defaults to 100.

    Returns:
        Tuple[str, List[str]]:
            - answer: The LLM-generated answer as a string.
            - filenames: A list of unique filenames from which the passages were drawn.

    Example:
        passages = [{"text": "Python is a programming language.", "filename": "python.md"}]
        question = "What is Python?"
        answer, sources = generate_answer(passages, question)
    """

    context = "\n\n".join([p["text"] for p in passages])
    prompt = (
        f"Answer the following question based ONLY on the provided text.\n\n"
        f"Text:\n{context}\n\n"
        f"Question: {question}\n"
        f"Answer in {max_words} words or less."
    )
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    answer = response.choices[0].message.content.strip()
    filenames = list({p["filename"] for p in passages})
    return answer, filenames

# ---------------- Streamlit App ----------------
def main():

    """
    Run the Streamlit app for a simple Retrieval-Augmented Generation (RAG) system with citations.

    The app allows users to:
        - Ask questions about the documents.
        - Retrieve top-k relevant passages.
        - Generate answers using a hosted LLM based on the retrieved passages.
        - Display the final answer, citations, and debug snippets in the UI.

    Features:
        - Sidebar settings for selecting storage backend (currently only JSON) 
          and top-k passages to retrieve.
        - Safe-guard against prompt injections.
        - Display retrieved snippets for debugging and verification.
        - Outputs the JSON of the answer and citations to the console.

    UI Elements:
        - Sidebar:
            - Storage backend selector
            - Numeric input for top-k passages
            - Text input for store filename
            - Button to rebuild the index
        - Main area:
            - Text input for the question
            - Button to submit the question
            - Final answer display
            - Citations table
            - Debug expander for top-k snippets

    Returns:
        None

    Example usage:
        Run via Streamlit CLI:
        $ streamlit run ./part1_rag/app_rag.py --server.port 8501
    """

    st.title("Simple RAG with Citations (Hosted LLM)")

    with st.sidebar:
        st.header("Settings")
        backend = st.selectbox("Storage backend", ["json"])  # only json implemented
        k = st.number_input("Top-k passages", 1, 10, 5)
        store_name = st.text_input("Store file name", STORE_DEFAULT)
        rebuild = st.button("(Re)Build index")

    docs = read_markdown_files(DOCS_DIR)
    st.write(f"Found {len(docs)} markdown files in `{DOCS_DIR}`")

    if "store" not in st.session_state:
        st.session_state["store"] = None

    if rebuild or (st.session_state["store"] is None and docs):
        with st.spinner("Building embeddings..."):
            store = build_index(docs, store_name)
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

        answer, citations = generate_answer(passages, q)
        out = {"answer": answer, "citations": citations}
        print(json.dumps(out, ensure_ascii=False))

        st.subheader("Final Answer")
        st.write(answer)
        st.subheader("Citations")
        st.table([{"doc_id": c} for c in citations])

        with st.expander("Debug: top-k snippets"):
            for p in passages:
                st.markdown(f"**{p['filename']}** — {p['text'][:300]}...")

if __name__ == "__main__":
    main()
