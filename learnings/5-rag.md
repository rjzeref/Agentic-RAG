# Agentic RAG — RAG Notes

A structured reference covering Retrieval-Augmented Generation (RAG), indexing, retrieval pipelines, diagrams, code snippets, and outputs.

---

## Table of Contents
1. [2026-12-26 — What Is RAG?](#2026-12-26--what-is-rag)
2. [RAG Pipeline Overview](#rag-pipeline-overview)
3. [Free Vector Databases for Learning](#free-vector-databases-for-learning)
4. [Semantic vs. Keyword vs. Hybrid Retrieval & Reranking](#semantic-vs-keyword-vs-hybrid-retrieval--reranking)
5. [Load Docs (Data Ingestion with Document Structure)](#load-docs-data-ingestion-with-document-structure)
6. [Chunking (Text Splitting)](#chunking-text-splitting)
7. [2026-12-27 — End-to-End Hybrid RAG Implementation (`rag.ipynb`)](#2026-12-27--end-to-end-hybrid-rag-implementation-ragipynb)
8. [Adding Citations (Page & Line Numbers)](#adding-citations-page--line-numbers)

---

## 2026-12-26 — What Is RAG?

**RAG (Retrieval-Augmented Generation)** is a technique that **optimizes the output of an LLM** by allowing it to reference an **authoritative knowledge base outside its training data** before generating a response.

It extends a general-purpose LLM's capabilities to **specific domains, internal documents, and fine-grained details**—all **without retraining or fine-tuning the model**.

### Why RAG Matters
- **Up-to-date & accurate:** Pulls live or private facts instead of relying on stale training data.
- **Grounded & trustworthy:** Anchors responses to verifiable sources, reducing hallucinations.
- **Cost-effective:** Avoids expensive model retraining—just update the knowledge base instead.
- **Domain-specific:** Adapts a general LLM to your exact company policies, docs, or nitty-gritty data.

### Limitations / Disadvantages of RAG
- **Retrieval quality bottleneck ("garbage in, garbage out"):** If the retriever fetches irrelevant or incomplete chunks, the LLM will give a wrong or incomplete answer.
- **No deep reasoning across scattered docs:** Standard RAG struggles with multi-hop questions that require connecting facts across many documents.
- **Chunking trade-offs:** Chunks that are too small lose context; chunks that are too large add noise and waste tokens.
- **Added latency & cost:** Extra embedding, vector search, and reranking steps add latency and token usage compared to a direct LLM call.
- **Index maintenance & staleness:** Keeping documents synced, re-chunked, re-embedded, and deduplicated as data changes takes ongoing effort.
- **Security & access control:** Must enforce document-level permissions so users don't retrieve data they shouldn't see.
- **Still not immune to hallucinations:** The LLM can misread, blend, or ignore retrieved context if prompts/guardrails aren't strong.

---

## RAG Pipeline Overview

```mermaid
flowchart TD
    subgraph Indexing["Indexing (Offline)"]
        direction LR
        D["1. Load Docs\n(PyPDF/Docling)"] --> C["2. Chunking\n(Recursive/Semantic)"]
        C --> E["3. Embeddings\n(OpenAI/BGE/E5)"]
        E --> V["4. Vector Store\n(HNSW/IVF/PQ)"]
    end

    subgraph Querying["Retrieval & Generation (Online)"]
        direction TB
        U["User Query"] --> R["5. Retrieval\n(Cosine/BM25/RRF)"]
        R --> RR["6. Rerank\n(Cross-Encoder)"]
        SP["System Prompt\n(Rules / Guardrails)"] -->|"Inject Rules"| L["7. LLM Generate\n(Grounded Answer)"]
        RR -->|"Top-k Context"| L
    end

    V --> R
```

### RAG Stages, Pointers & Algorithms

| Stage                             | Key Pointers                                                                                              | Common Algorithms / Methods                                                                                                                                                                 |
| :-------------------------------- | :-------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **1. Document Loading**           | Extract clean text & preserve metadata (source, page, title) from PDFs, web pages, DBs, or APIs.          | PyPDF, Unstructured, Docling, `WebBaseLoader`, CSV/JSON loaders                                                                                                                             |
| **2. Chunking (Splitting)**       | Split large docs into overlapping chunks that fit embedding & context limits without losing meaning.      | Fixed-size, **Recursive Character** (`RecursiveCharacterTextSplitter`), Token-based, Semantic chunking, Markdown/HTML-header splitting                                                      |
| **3. Embeddings (Vectorization)** | Convert each chunk (and user query) into a dense numerical vector capturing semantic meaning.             | Transformer embedding models (e.g., OpenAI `text-embedding-3-*`, Gemini embeddings, BGE, E5, Sentence-Transformers, Cohere)                                                                 |
| **4. Indexing (Vector Store)**    | Store vectors + metadata for fast similarity search at scale (FAISS, Chroma, Qdrant, Pinecone, pgvector). | **HNSW** (graph-based ANN), **IVF** (Inverted File Index), **PQ** (Product Quantization), **Flat / Exact KNN**                                                                              |
| **5. Retrieval (Search)**         | Fetch the top-*k* most relevant chunks for the query. Combine semantic + keyword matching when possible.  | **Dense:** Cosine Similarity, Dot Product, L2/Euclidean · **Sparse:** **BM25**, TF-IDF · **Hybrid:** **RRF** (Reciprocal Rank Fusion) · **Diversity:** **MMR** (Maximal Marginal Relevance) |
| **6. Reranking *(optional)***     | Re-score top-*k* retrieved chunks jointly with the query to put the best evidence at the top.             | Cross-Encoders (BGE-Reranker, Cohere Rerank, FlashRank)                                                                                                                                     |
| **7. Generation (LLM)**           | Inject retrieved context + prompt instructions into the LLM to produce a grounded, cited answer.          | Context-augmented prompting, citation/grounding checks, query rewriting (in Agentic RAG)                                                                                                    |

---

## Free Vector Databases for Learning

| Vector DB    | Setup                            | Best For                                                       | Install (`uv`)                          |
| :----------- | :------------------------------- | :------------------------------------------------------------- | :-------------------------------------- |
| **Chroma**   | Local (in-memory or folder)      | Easiest beginner RAG + metadata filtering                      | `uv add chromadb langchain-chroma`      |
| **FAISS**    | Local (in-memory / file)         | Ultra-fast search & learning ANN algos (`Flat`, `IVF`, `HNSW`) | `uv add faiss-cpu`                      |
| **Qdrant**   | Local (`:memory:`) or free cloud | Learning production features (hybrid search, filters)          | `uv add qdrant-client langchain-qdrant` |
| **Pinecone** | Free cloud Starter tier          | Trying a fully managed cloud vector DB                         | `uv add pinecone langchain-pinecone`    |

---

## Semantic vs. Keyword vs. Hybrid Retrieval & Reranking

- **Semantic (Dense) Retrieval:** **Embeddings + Cosine Similarity** (or Dot Product / L2) — matches *meaning*.
- **Keyword (Sparse) Retrieval:** **BM25** / TF-IDF — matches *exact words* (IDs, names, error codes).
- **Hybrid Retrieval:** Combines **Semantic (Cosine) + Keyword (BM25)** (typically merged with **RRF — Reciprocal Rank Fusion**).

### Where Hybrid vs. Reranking Goes
1. **Retrieval stage (Hybrid = Cosine + BM25 + RRF):** Casts a wide net to pull good candidates (e.g., top **20**).
2. **Reranking stage (Cross-Encoder):** Re-scores those 20 candidates jointly with the query and sends only the best top **3–5** to the LLM.

---

## Load Docs (Data Ingestion with Document Structure)

<img src="images/1-langchain-document-components.svg" alt="LangChain Document Components" width="1300" />

In LangChain, **Data Ingestion** loads raw files (PDFs, text, web pages, CSVs, etc.) into a standard `Document` object made up of:
- **`page_content` (`str`):** The extracted text content.
- **`metadata` (`dict`):** Contextual info about the source (e.g., `source`, `page`, `author`, `title`) used for citations and filtering.
- **`id` (`str`, optional):** Unique identifier for the document.

### Common Document Loaders

| Source Type             | Loader                    | Notes                                                            |
| :---------------------- | :------------------------ | :--------------------------------------------------------------- |
| **Plain Text (`.txt`)** | `TextLoader`              | Simple text file loader.                                         |
| **PDF (`.pdf`)**        | `PyPDFLoader` / `Docling` | Extracts text per page with page numbers in `metadata`.          |
| **Folder / Directory**  | `DirectoryLoader`         | Loads multiple files matching a glob pattern (e.g., `**/*.pdf`). |
| **Web Page (URL)**      | `WebBaseLoader`           | Fetches and parses HTML content from URLs.                       |

### Example (`Document` Structure)

```python
from langchain_core.documents import Document

doc = Document(
    page_content="RAG extends an LLM with external, authoritative knowledge.",
    metadata={
        "source": "rag_guide.pdf",
        "page": 1,
        "topic": "RAG",
    },
)
```

---

## Chunking (Text Splitting)

**Chunking** splits loaded `Document` objects into smaller, overlapping pieces so they fit within embedding/LLM context limits and return focused search results.

### Key Parameters
- **`chunk_size`:** Maximum size of each chunk (e.g., `500`–`1000` characters).
- **`chunk_overlap`:** Number of overlapping characters between consecutive chunks (e.g., `100`–`200`) so context isn't cut off at boundaries.

### Common Splitters

| Splitter | How It Splits | Best For |
| :--- | :--- | :--- |
| **`RecursiveCharacterTextSplitter`** | Tries `\n\n` → `\n` → `" "` → characters to keep paragraphs/sentences intact. | Default choice for most text & PDFs. |
| **`CharacterTextSplitter`** | Splits on one fixed separator (e.g., `\n\n`). | Simple, uniform text files. |
| **`MarkdownHeaderTextSplitter`** | Splits by `#`, `##`, `###` headings and stores them in `metadata`. | Markdown notes & documentation. |
| **`TokenTextSplitter`** | Splits strictly by token count rather than characters. | Strict model token budgets. |
| **Semantic Chunking** | Groups sentences by embedding similarity and splits where meaning shifts. | Long, multi-topic documents. |
| **Agentic / Contextual Chunking** | Uses an LLM to decide chunk boundaries or prepend a short document summary to each chunk (e.g., Contextual Retrieval). | Complex docs where standalone chunks lose document context. |

### Example (`RecursiveCharacterTextSplitter`)

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

chunks = splitter.split_documents(docs)
print(f"Created {len(chunks)} chunks")
```

---

## 2026-12-27 — End-to-End Hybrid RAG Implementation (`rag.ipynb`)

Complete hands-on RAG pipeline built in `src/RAG/rag.ipynb` without boilerplate wrapper classes:
**Load Docs → Chunk → Embed & Store (ChromaDB, Cosine) → Hybrid Retrieve (Cosine + BM25 + RRF) → Rerank (CrossEncoder) → Generate (LLM + System Prompt)**.

```mermaid
flowchart TD
    L["1. Load TXTs\n(process_all_txts)"] --> S["2. Split Chunks\n(1000 / 200)"]
    S --> E["3. Embed & Store\n(MiniLM + Chroma)"]
    E --> H["4. Hybrid Retrieve\n(Cosine + BM25 + RRF)"]
    H -->|"Top 15"| R["5. Rerank\n(CrossEncoder)"]
    R -->|"Top 5 Context"| G["6. LLM Generate\n(ChatPromptTemplate)"]
```

### 1. Load All TXT Documents (`process_all_txts`)

```python
from langchain_community.document_loaders import TextLoader
from pathlib import Path


def process_all_txts(txt_directory: str):
    """Process all TXT files in a directory."""
    all_documents = []
    txt_dir = Path(txt_directory)
    txt_files = list(txt_dir.glob("**/*.txt"))
    print(f"Found {len(txt_files)} TXT files to process")

    for txt_file in txt_files:
        print(f"\nProcessing: {txt_file.name}")
        try:
            loader = TextLoader(str(txt_file), encoding="utf-8")
            documents = loader.load()
            for doc in documents:
                doc.metadata["source_file"] = txt_file.name
                doc.metadata["file_type"] = "txt"
            all_documents.extend(documents)
            print(f"  ✓ Loaded {len(documents)} document(s)")
        except Exception as e:
            print(f"  ✗ Error: {e}")

    print(f"\nTotal documents loaded: {len(all_documents)}")
    return all_documents


all_txt_documents = process_all_txts("data")
```

Observed output:

```text
Found 2 TXT files to process

Processing: page_1.txt
  ✓ Loaded 1 document(s)

Processing: page_2.txt
  ✓ Loaded 1 document(s)

Total documents loaded: 2
```

> **Large Files Tip (20,000+ pages):** Prefer `loader.lazy_load()` (generator streaming one page at a time) and chunk/embed/upsert in batches instead of loading every page into RAM with `loader.load()`.

### 2. Chunk Documents (`split_documents`)

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents, chunk_size: int = 1000, chunk_overlap: int = 200):
    """Split documents into smaller overlapping chunks for embedding and retrieval."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    split_docs = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(split_docs)} chunks")
    if split_docs:
        print("\nExample chunk:")
        print(f"Content: {split_docs[0].page_content[:200]}...")
        print(f"Metadata: {split_docs[0].metadata}")
    return split_docs


chunks = split_documents(all_txt_documents)
```

Observed output:

```text
Split 2 documents into 14 chunks

Example chunk:
Content: Modelling Glacier Dynamics and Sea Level Rise for Future Projections in the Gulf of Alaska...
Metadata: {'source': 'data\\page_1.txt', 'source_file': 'page_1.txt', 'file_type': 'txt'}
```

### 3. Embed & Store in ChromaDB (Cosine Distance + `tqdm`)

```python
import os
import uuid
import chromadb
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

persist_dir = "data/vector_store"
os.makedirs(persist_dir, exist_ok=True)
client = chromadb.PersistentClient(path=persist_dir)
vector_store = client.get_or_create_collection(
    name="rag_documents",
    metadata={"hnsw:space": "cosine"},
)

texts = [doc.page_content for doc in tqdm(chunks, desc="Preparing texts")]
embeddings = embed_model.encode(texts, show_progress_bar=True)

batch_size = 50
for start in tqdm(range(0, len(chunks), batch_size), desc="Storing in ChromaDB"):
    end = start + batch_size
    batch_chunks = chunks[start:end]
    batch_texts = texts[start:end]
    batch_embeddings = embeddings[start:end]
    vector_store.add(
        ids=[f"doc_{uuid.uuid4().hex[:8]}_{i}" for i in range(start, start + len(batch_chunks))],
        embeddings=batch_embeddings.tolist(),
        metadatas=[{**doc.metadata, "doc_index": i} for i, doc in enumerate(batch_chunks, start=start)],
        documents=batch_texts,
    )

print(f"Total documents in vector_store: {vector_store.count()}")
```

Observed output:

```text
Total documents in vector_store: 42
```

*(Note: random UUIDs append on each re-run—14 chunks × 3 runs = 42 stored chunks. Delete/recreate the collection when rebuilding from scratch.)*

### 4. Building the BM25 Index (`BM25Okapi`)

Loads all stored chunks from ChromaDB and builds a **BM25** keyword index plus a `doc_lookup` dictionary for fast retrieval by ID.

```python
from rank_bm25 import BM25Okapi

all_data = vector_store.get(include=["documents", "metadatas"])
all_ids = all_data["ids"]
all_texts = all_data["documents"]
all_metas = all_data["metadatas"]

bm25 = BM25Okapi([text.lower().split() for text in all_texts])
doc_lookup = {
    doc_id: {"id": doc_id, "content": text, "metadata": meta}
    for doc_id, text, meta in zip(all_ids, all_texts, all_metas)
}
```

### 5. Hybrid Retrieval — Cosine + BM25 + RRF (`hybrid_retrieve`)

Combines **dense vector search (ChromaDB Cosine)** with **sparse keyword search (BM25)** and merges both ranked lists using **Reciprocal Rank Fusion (RRF)**: `score += 1 / (rrf_k + rank)`.

```python
def hybrid_retrieve(query: str, top_k: int = 15, rrf_k: int = 60):
    """Hybrid search: Cosine (ChromaDB) + BM25 merged with Reciprocal Rank Fusion (RRF)."""
    q_emb = embed_model.encode([query])[0]
    dense_res = vector_store.query(query_embeddings=[q_emb.tolist()], n_results=top_k)
    dense_ids = dense_res["ids"][0] if dense_res["ids"] else []

    bm25_scores = bm25.get_scores(query.lower().split())
    bm25_ranked = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:top_k]
    bm25_ids = [all_ids[i] for i in bm25_ranked]

    rrf_scores = {}
    for rank, doc_id in enumerate(dense_ids, start=1):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    for rank, doc_id in enumerate(bm25_ids, start=1):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

    top_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]
    return [
        {**doc_lookup[doc_id], "rrf_score": round(rrf_scores[doc_id], 5), "rank": i + 1}
        for i, doc_id in enumerate(top_ids)
    ]
```

### 6. CrossEncoder Reranking (`rerank`)

Takes the top candidate chunks from `hybrid_retrieve(..., top_k=15)`, scores each `(query, content)` pair jointly with a Cross-Encoder, and keeps only the best `top_n=5` chunks for the LLM.

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank(query: str, docs: list[dict], top_n: int = 5):
    """Rerank candidate chunks with a CrossEncoder and return the top_n."""
    if not docs:
        return []
    pairs = [(query, d["content"]) for d in docs]
    scores = reranker.predict(pairs)
    for d, s in zip(docs, scores):
        d["rerank_score"] = round(float(s), 4)
    return sorted(docs, key=lambda d: d["rerank_score"], reverse=True)[:top_n]
```

### 7. Grounded Generation (`ChatPromptTemplate` + LLM)

Reference pattern (not yet executed in `rag.ipynb`):

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful AI assistant. Answer ONLY using the provided context below. "
        "If the context doesn't contain enough information, say so.\n\n"
        "Context:\n{context}",
    ),
    ("human", "{question}"),
])

context = "\n\n---\n\n".join(d["content"] for d in top_docs)
chain = prompt | model
response = chain.invoke({"context": context, "question": query})
print(response.content)
```

End-to-end example (sample — not yet executed in `rag.ipynb`):

```python
query = "What is the glacier mass balance loss in Alaska from 2019 to 2023?"

# 1. Hybrid retrieve top 15 candidates (Cosine + BM25 + RRF)
candidates = hybrid_retrieve(query, top_k=15)

# 2. Rerank to top 5 most relevant chunks
top_docs = rerank(query, candidates, top_n=5)

# 3. Inject context + query into the prompt and invoke the LLM
context = "\n\n---\n\n".join(d["content"] for d in top_docs)
response = chain.invoke({"context": context, "question": query})
print(response.content)
```

Expected sample output:

```text
From 2019 to 2023, Alaska's glaciers had a mass balance loss of approximately −57.11 ± 7.68 Gt/yr.
```

### 8. Loading `.docx` with Tables, Images & Equations (`DoclingLoader`)

- **Why not `TextLoader`?** `.docx` is a binary ZIP archive, so `TextLoader` throws `UnicodeDecodeError`.
- **Required packages:**

  ```powershell
  uv add langchain-docling python-docx pylatexenc
  ```

- **Loading `.txt` and `.docx` together (`process_all_docs`):**

  ```python
  from pathlib import Path
  from langchain_community.document_loaders import TextLoader
  from langchain_docling.loader import DoclingLoader, ExportType


  def process_all_docs(directory: str):
      """Process all TXT and DOCX files in a directory."""
      all_documents = []
      data_dir = Path(directory)

      files = list(data_dir.glob("**/*.txt")) + list(data_dir.glob("**/*.docx"))
      for file_path in files:
          ext = file_path.suffix.lower()
          if ext == ".txt":
              loader = TextLoader(str(file_path), encoding="utf-8")
          elif ext == ".docx":
              loader = DoclingLoader(
                  file_path=str(file_path),
                  export_type=ExportType.MARKDOWN,
              )
          else:
              continue

          documents = loader.load()
          for doc in documents:
              doc.metadata["source_file"] = file_path.name
              doc.metadata["file_type"] = ext.lstrip(".")
          all_documents.extend(documents)

      return all_documents
  ```

- **ChromaDB metadata fix (`sanitize_metadata`):** `DoclingLoader` attaches nested dicts (e.g., `dl_meta`) to `doc.metadata`, which ChromaDB rejects—serialize non-primitive values with `json.dumps(v)`:

  ```python
  import json


  def sanitize_metadata(meta: dict) -> dict:
      """Convert non-primitive metadata values (like Docling's dl_meta dict) to JSON strings for ChromaDB."""
      clean = {}
      for k, v in meta.items():
          if isinstance(v, (str, int, float, bool)) or v is None:
              clean[k] = v
          else:
              clean[k] = json.dumps(v)
      return clean
  ```

- **Observed table quirk (default export):** Docling flattened a multi-column author table using `=`:

  ```text
  **Swayam Gupta**... = **Taha Fatma**...
  **Roumo Kundu**... = **Piyush Jaiswal**...
  ```

  This caused the LLM to say *"Roumo Kundu is listed as equivalent to Piyush Jaiswal"* (and on an earlier run before indexing the `.docx` cleanly, it responded *"the provided context does not contain any information about Roumo Kundu"*).
  - **Fixes:** Pass `export_type=ExportType.MARKDOWN` to `DoclingLoader`, or clarify in the system prompt that `=` separates side-by-side table columns.

- **Verified Output (`"Who Is Roumo Kundu ?"`):**

  ```text
  Roumo Kundu (listed as R. Kundu in the references) is an author who co-authored two 2024 conference papers:

  1. "Image-Based Dimension Extraction of Flowers' and Classification with SFFFP Neural Network" (ICSCSS 2024)
  2. "Enhancing Transparency and Mitigating Bias in Large Language Models' Responses with Sophistication" (ICITEICS 2024)

  These references indicate that Roumo Kundu is a researcher involved in computer-vision and natural-language-processing research.
  ```

### 9. FAISS vs. ChromaDB Quick Note
- **FAISS** (Facebook AI Similarity Search): Ultra-fast local vector *index* (`Flat`, `IVF`, `HNSW`, `PQ`), no built-in metadata filtering or DB server.
- **ChromaDB**: Full lightweight local *vector database* (stores text, metadata, IDs, filters, and disk persistence out of the box).

### 10. Troubleshooting Summary

| Observed Issue | Cause | Fix |
| :--- | :--- | :--- |
| `ImportError: cannot import name 'Documemt'` | Typo in class name. | Use `Document`. |
| `ModuleNotFoundError` for `TextLoader` | Imported from `langchain.document_loaders`. | Import from `langchain_community.document_loaders`. |
| `FileNotFoundError: ../Agentic-RAG/src/RAG/data/page_1.txt` | Notebook is already inside `src/RAG/`. | Use `"data/page_1.txt"`. |
| `uv_build` expected `src\agentic_rag\__init__.py` | `src/` was renamed to `Lang_Agents` and `RAG`. | Added `[tool.uv] package = false` in `pyproject.toml`. |
| `langchain-text-splitter` not found | Missing plural `s`. | Use `langchain-text-splitters`. |
| ChromaDB `1 - distance` not true cosine | Default metric is Squared L2 (`"l2"`). | Set `metadata={"hnsw:space": "cosine"}` on collection creation. |
| `UnicodeDecodeError` loading `.docx` with `TextLoader` | `.docx` is a binary ZIP archive. | Use `DoclingLoader` (with `python-docx` + `pylatexenc`). |
| `NameError: name 'UnicodeToLatexEncoder' is not defined` | `.docx` contains math equations (`oMath`). | Run `uv add pylatexenc` and restart kernel. |

---

## Adding Citations (Page & Line Numbers)

To get **page number + line number** citations from the pipeline in `src/RAG/rag.ipynb`, address three gaps:

1. **Ingestion:** `.docx` files do not store real page numbers — `DoclingLoader` leaves `'prov': []` because DOCX is flow-based (pages depend on Word/LibreOffice rendering).
2. **Chunking + ChromaDB:** `RecursiveCharacterTextSplitter` does not record `line_start` / `line_end`, and ChromaDB only accepts primitive metadata values (`str`, `int`, `float`, `bool`) — not Docling's nested `dl_meta` dict.
3. **Prompting:** Cell 12 passes only `d["content"]` into `context`, so the LLM never sees the metadata to cite it.

### Page Numbers by File Type

| File Type | Loader / Approach | Page Numbers? | Notes |
| :--- | :--- | :--- | :--- |
| **`.pdf`** | `PyMuPDFLoader` (`pymupdf`) or `DoclingLoader` | Yes | `metadata["page"]` (0-indexed, add `+1`) or `dl_meta["doc_items"][0]["prov"][0]["page_no"]`. |
| **`.docx`** | Convert `.docx` → `.pdf` (LibreOffice headless), then load PDF | Yes (after conversion) | `soffice --headless --convert-to pdf file.docx` gives true rendered page numbers. |
| **`.docx`** *(no LibreOffice)* | `DoclingLoader` | No (`prov: []`) | Cite `heading` (`dl_meta["headings"]`) + paragraph/line instead. |
| **`.txt`** | `TextLoader` | No | Record `page=-1` (or omit) and cite line numbers within the file. |

### 1. Compute `line_start` / `line_end` While Chunking & Flatten Metadata

Enable `add_start_index=True` in `RecursiveCharacterTextSplitter` to get each chunk's character offset within its source `Document`, then map it to line numbers.

Reference pattern (not yet executed in `rag.ipynb`):

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True,
    separators=["\n\n", "\n", " ", ""],
)


def split_with_citations(documents):
    """Split documents while recording page, heading, and line_start/line_end metadata."""
    chunks = []
    for doc in documents:
        source_text = doc.page_content
        page = doc.metadata.get("page")
        page_num = (page + 1) if isinstance(page, int) else -1

        heading = ""
        dl_meta = doc.metadata.get("dl_meta") or {}
        if dl_meta.get("headings"):
            heading = dl_meta["headings"][-1]

        for chunk in text_splitter.split_documents([doc]):
            start = chunk.metadata.get("start_index", 0)
            end = start + len(chunk.page_content)
            line_start = source_text[:start].count("\n") + 1
            line_end = source_text[:end].count("\n") + 1

            # Keep only ChromaDB-safe primitive types
            chunk.metadata = {
                "source_file": str(doc.metadata.get("source_file", "")),
                "file_type": str(doc.metadata.get("file_type", "")),
                "page": page_num,
                "line_start": line_start,
                "line_end": line_end,
                "heading": heading,
            }
            chunks.append(chunk)
    return chunks
```

> **Note:** For `.pdf`, line numbers are **within that page** (matching `page_num`). For `.txt`, they are **within the file**. After changing metadata fields, recreate/clear the ChromaDB collection so older chunks without citation metadata don't mix in.

### 2. Inject Citation Headers Into Context & Prompt

Reference pattern (not yet executed in `rag.ipynb`):

```python
from langchain_core.prompts import ChatPromptTemplate


def format_context(docs):
    """Attach source file, page, line range, and section headers to each chunk."""
    parts = []
    for i, d in enumerate(docs, start=1):
        m = d["metadata"]
        loc = f"Page {m['page']}, " if m.get("page", -1) > 0 else ""
        loc += f"Lines {m.get('line_start')}-{m.get('line_end')}"
        if m.get("heading"):
            loc += f" | Section: {m['heading']}"
        parts.append(f"[{i}] {m.get('source_file')} ({loc})\n{d['content']}")
    return "\n\n---\n\n".join(parts)


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful AI assistant. Answer ONLY using the provided context. "
        "For every claim, include an inline citation using the exact source file, "
        "page number, and line numbers from the chunk header (e.g., [file.pdf, Page 3, Lines 12-18]). "
        "If the context doesn't contain enough information, say so.\n\n"
        "Context:\n{context}",
    ),
    ("human", "{question}"),
])

context = format_context(top_docs)
```

### 3. Tip for Exact Single-Line Citations

- With the chunk header above, the LLM cites the **chunk's** line range (e.g., `Lines 12-28`).
- To pinpoint an exact line (e.g., `Line 15`), prefix each line inside `format_context` with `[L12] ...`, `[L13] ...` starting from `m["line_start"]`, and instruct the model to cite the exact `[Lxx]` tag(s) it used.
- Return the raw `top_docs` metadata alongside `response.content` so your UI always shows verified citations even if the LLM misquotes one.
