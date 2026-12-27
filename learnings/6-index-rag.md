# Agentic RAG — Index RAG (PageIndex / Vectorless RAG) Notes

A structured reference covering tree-based, **vectorless retrieval (PageIndex)**, its theory, advantages, limitations, architecture diagram, and comparison with traditional Vector RAG.

---

## Table of Contents
1. [2026-12-28 — What Is Vectorless RAG (PageIndex)?](#2026-12-28--what-is-vectorless-rag-pageindex)
   - [How It Works](#how-it-works)
   - [Advantages of Vectorless RAG](#advantages-of-vectorless-rag)
   - [Limitations / Disadvantages](#limitations--disadvantages)
2. [Architecture Diagram — Vector RAG vs PageIndex](#architecture-diagram--vector-rag-vs-pageindex)
3. [Vector RAG vs PageIndex — Side-by-Side](#vector-rag-vs-pageindex--side-by-side)
   - [Architecture Comparison](#architecture-comparison)
   - [When to Use Which](#when-to-use-which)
4. [2026-12-28 — Hands-On Implementation (`src/Index_RAG/index-rag.ipynb`)](#2026-12-28--hands-on-implementation-srcindex_ragindex-ragipynb)
   - [1. Upload, Index & Hydrate Tree With `get_ocr`](#1-upload-index--hydrate-tree-with-get_ocr)
   - [2. Tree Helpers & Deduplicated Page Context](#2-tree-helpers--deduplicated-page-context)
   - [3. Option A — Agentic Search (`create_agent` + `@tool`)](#3-option-a--agentic-search-create_agent--tool)
   - [4. Option B — One-Shot Structured Search (`with_structured_output`)](#4-option-b--one-shot-structured-search-with_structured_output)
5. [Agentic Search vs One-Shot Search (Live Comparison)](#agentic-search-vs-one-shot-search-live-comparison)
6. [Troubleshooting Summary](#troubleshooting-summary)

---

## 2026-12-28 — What Is Vectorless RAG (PageIndex)?

**Vectorless RAG (Index RAG / PageIndex)** is a retrieval approach that **replaces chunking, embeddings, and vector databases with a hierarchical tree index** (stored as JSON) that an LLM **reasons over directly** at query time—much like a human reading a book's Table of Contents and flipping straight to the right section and page.

Instead of splitting a document into flat, anonymous pieces and relying on approximate nearest neighbor (ANN) vector similarity, PageIndex preserves the document's **natural structure** (chapters, sections, subsections, page ranges, and short summaries) so retrieval is **structure-aware, traceable, and explainable**.

### How It Works

1. **Indexing (Offline — Build the Tree):**
   - An LLM reads the document structure (headings, Table of Contents, page breaks) and builds a hierarchical **JSON tree**.
   - Each node typically stores a `title`, `node_id`, `start_index` / `end_index` (page range), a short `summary`, and nested `nodes` (children).
2. **Retrieval (Online — LLM Tree Search):**
   - At query time, the LLM reads the query and the tree index (titles + summaries + page refs).
   - It reasons through which branch/section is relevant—optionally guided by domain rules in the prompt—instead of computing cosine similarity.
3. **Context Loading & Generation:**
   - The system fetches the actual text for the selected **named sections / page ranges**.
   - The LLM generates a grounded answer **with explicit section and page citations**.

### Advantages of Vectorless RAG
- **Preserves document structure:** Never breaks tables, clauses, or multi-paragraph arguments across arbitrary chunk boundaries.
- **No vector DB infrastructure:** Stores the index as a lightweight **JSON file**—no Pinecone, FAISS, ChromaDB, or embedding pipeline to maintain.
- **Traceable & explainable retrieval:** You can see *which* section title, page range, and reasoning path the LLM chose (instead of an opaque similarity score).
- **Accurate citations out of the box:** Every retrieved node already carries its section name and page reference.
- **Easy domain adaptation:** Add domain-specific navigation rules directly in the prompt instead of fine-tuning an embedding model.
- **Strong on long, structured docs:** Excels on financial reports, technical manuals, legal contracts, and research papers where hierarchy matters.

### Limitations / Disadvantages
- **Higher query-time latency & token cost:** The LLM must reason over the tree on every query (potentially multi-step), which is slower and costlier than sub-second ANN search.
- **Indexing cost scales with document size:** Building the tree and generating node summaries requires LLM calls upfront.
- **Does not scale as easily to millions of small docs:** Built for deep navigation inside long, structured documents rather than massive collections of short FAQs or product listings.
- **Depends on clean document structure:** Works best when headings, sections, or page layouts are clear; messy or unstructured text loses much of the benefit.
- **Weaker for pure paraphrase / fuzzy matching:** If a query uses completely different wording that isn't reflected in section titles or summaries, the LLM can miss the right branch.
- **LLM reasoning errors:** Just like retrieval mistakes in Vector RAG, picking the wrong tree node ("wrong branch, wrong answer") degrades the final response.

---

## Architecture Diagram — Vector RAG vs PageIndex

```mermaid
flowchart TD
    subgraph VRAG["Traditional Vector RAG"]
        direction TB
        V_IN["PDF document\nAny long text"]
        V_CHK["Chunking\nSplit into pieces"]
        V_EMB["Embedding\nConvert to vectors"]
        V_DB["Vector database\nPinecone, FAISS, ChromaDB"]
        V_Q["User query"]
        V_QE["Embed query\nConvert to vector"]
        V_ANN["ANN search\nFind similar vectors"]
        V_OUT["Flat text chunks\nNo structural context"]
        V_GEN["LLM generates answer\n(From retrieved chunks)"]

        V_IN --> V_CHK --> V_EMB --> V_DB --> V_Q --> V_QE --> V_ANN --> V_OUT --> V_GEN
    end

    subgraph PIRAG["PageIndex (Vectorless RAG)"]
        direction TB
        P_IN["PDF document\nAny long text"]
        P_TREE["LLM tree builder\nGenerates hierarchy of sections"]
        P_JSON["JSON tree index\nNo vector DB needed"]
        P_Q["User query"]
        P_SRCH["LLM tree search\nReasons over tree structure"]
        P_OUT["Named sections\nTitle + page + summary"]
        P_GEN["LLM generates answer\n(With section + page citations)"]

        P_IN --> P_TREE --> P_JSON --> P_Q --> P_SRCH --> P_OUT --> P_GEN
    end

    classDef inputBox fill:#f2f0ea,stroke:#b8b4a8,color:#222
    classDef vecBox fill:#e8f2fc,stroke:#6c9bcf,color:#1a365d
    classDef idxBox fill:#e6f6ef,stroke:#58a883,color:#164230
    classDef vecGroup fill:#f7fbff,stroke:#c5d9ed,color:#1a365d
    classDef idxGroup fill:#f4fcf8,stroke:#b7dfc9,color:#164230

    class V_IN,V_Q,P_IN,P_Q inputBox
    class V_CHK,V_EMB,V_DB,V_QE,V_ANN,V_OUT,V_GEN vecBox
    class P_TREE,P_JSON,P_SRCH,P_OUT,P_GEN idxBox
    class VRAG vecGroup
    class PIRAG idxGroup
```

### Stage Mapping

| Stage | Traditional Vector RAG | PageIndex (Vectorless RAG) |
| :--- | :--- | :--- |
| **Input** | PDF document (any long text) | PDF document (any long text) |
| **Indexing** | Chunking → Embedding (convert to vectors) | LLM tree builder (hierarchy of sections) |
| **Storage** | Vector database (Pinecone, FAISS, ChromaDB) | JSON tree index (no vector DB needed) |
| **Query Time** | User query | User query |
| **Retrieval** | Embed query → ANN search (find similar vectors) | LLM tree search (reasons over tree structure) |
| **Retrieved Context** | Flat text chunks (no structural context) | Named sections (title + page + summary) |
| **Generation** | LLM generates answer from chunks | LLM generates answer with citations |

---

## Vector RAG vs PageIndex — Side-by-Side

### Architecture Comparison

| Aspect | Traditional Vector RAG | PageIndex (Vectorless RAG) |
| :--- | :--- | :--- |
| **Document prep** | Chunk into fixed pieces | Build hierarchical tree |
| **Indexing** | Embed each chunk | LLM reads structure |
| **Storage** | Vector database | JSON file |
| **Query processing** | Embed query → ANN search | LLM reasons over tree |
| **What's retrieved** | Flat anonymous chunks | Named sections + page refs |
| **Explainability** | ❌ Opaque similarity score | ✅ Traceable reasoning |
| **Domain expertise** | ❌ Needs embedding fine-tune | ✅ Add rules to prompt |
| **Infrastructure** | Pinecone / FAISS / ChromaDB | No vector DB needed |
| **Best for** | Short, diverse documents | Long, structured documents |
| **FinanceBench accuracy** | ~80% | 98.7% |

### When to Use Which

**Use Vector RAG when:**
- Documents are short and varied (FAQs, product descriptions)
- Semantic paraphrase matching is important
- You need sub-second retrieval on millions of documents

**Use PageIndex when:**
- Documents are long and professionally structured (reports, manuals, legal docs)
- You need traceable, cited answers
- Domain expertise should guide retrieval
- You want to avoid vector DB infrastructure

---

## 2026-12-28 — Hands-On Implementation (`src/Index_RAG/index-rag.ipynb`)

Implemented Vectorless RAG end-to-end with **PageIndex (`pageindex>=0.8.13`)** + **LangChain / Groq (`openai/gpt-oss-20b`)** on Windows (PowerShell, working directory `src/Index_RAG/`).

- **PDF used:** `data/Modelling Glacier Dynamics and Sea Level Rise for Future Projections in the Gulf of Alaska.pdf` (9 pages, 12 top-level sections)
- **Env vars required (`.env`):** `PAGEINDEX_API_KEY`, `GROQ_API_KEY` *(never hardcode keys in notebooks)*
- **Local cache:** `data/pageindex_cache.json` stores `{pdf_name, doc_id, tree, pages}` so re-runs skip uploading and OCR calls.

### 1. Upload, Index & Hydrate Tree With `get_ocr`

`pi_client.get_tree(doc_id, node_summary=True)` returned **only** `title`, `node_id`, `start_index`, and `end_index` (no `summary` and no `text`). Fetching `pi_client.get_ocr(doc_id, format="page")` and hydrating each node attaches `[Page X]`-marked markdown text for citations.

```python
FORCE_REINDEX = False


def hydrate_tree_with_pages(tree: list, page_map: dict[int, str]) -> list:
    """Attach page-marked text to each tree node if get_tree() didn't include text."""
    for node in tree:
        if not node.get("text"):
            start = node.get("start_index") or node.get("page_index")
            end = node.get("end_index") or start
            if start is not None:
                parts = []
                for p in range(int(start), int(end) + 1):
                    page_txt = page_map.get(p) or page_map.get(str(p))
                    if page_txt:
                        parts.append(f"[Page {p}]\n{page_txt}")
                node["text"] = "\n\n".join(parts)
        if node.get("nodes"):
            hydrate_tree_with_pages(node["nodes"], page_map)
    return tree


if not page_map:
    ocr_result = pi_client.get_ocr(doc_id, format="page")
    page_map = {int(p["page"]): p["text"] for p in ocr_result.get("result", [])}

pageindex_tree = hydrate_tree_with_pages(pageindex_tree, page_map)
```

Observed output:

```text
PageIndex key loaded: OK
Groq key loaded:      OK
PageIndex client ready
PDF found: Modelling Glacier Dynamics and Sea Level Rise for Future Projections in the Gulf of Alaska.pdf
Uploaded! Document ID: pi-cmy6b1a38000r0bpayt38rnkv
Building tree index...
  Status: completed
Tree index ready!
Fetching page text via pi_client.get_ocr(..., format='page')...
Loaded text for 9 page(s)
Saved hydrated tree + pages cache to data\pageindex_cache.json
Top-level sections: 12
Total nodes:        12

Document Structure:

[0000] Modelling Glacier Dynamics and Sea Level Rise for Future Projections in the Gulf of Alaska  (p.1)
[0001] I. INTRODUCTION  (p.1-2)
[0002] II. LITERATURE REVIEW  (p.2)
[0003] III. METHODOLOGY  (p.2-3)
[0004] IV. DATA ANALYSIS  (p.3-4)
[0005] V. MODELLING  (p.4-6)
[0006] VI. RESULTS AND DISCUSSION  (p.6-8)
[0007] VII. LIMTATIONS  (p.8)
[0008] VIII. FUTURE SCOPE  (p.8)
[0009] IX. CONCLUSION  (p.8)
[0010] ACKNOWLEDGMENTS  (p.8-9)
[0011] X. REFERENCES  (p.9)
```

### 2. Tree Helpers & Deduplicated Page Context

Because adjacent nodes share boundary pages (e.g., `0001` is `p.1-2` and `0002` is `p.2`), `format_nodes_context` tracks `seen_pages` to avoid sending duplicate page text to the LLM.

```python
def compress_tree(nodes: list, summary_chars: int = 220) -> list:
    """Compress tree to save tokens — only titles, page refs, and short previews/summaries."""
    out = []
    for n in nodes:
        raw_summary = n.get("summary") or n.get("text") or ""
        clean_summary = " ".join(raw_summary.split())[:summary_chars]
        entry = {
            "node_id": n["node_id"],
            "title": n["title"],
            "pages": format_page_ref(n),
            "summary": clean_summary,
        }
        if n.get("nodes"):
            entry["children"] = compress_tree(n["nodes"], summary_chars=summary_chars)
        out.append(entry)
    return out


def format_nodes_context(nodes: list[dict], page_map: dict[int, str] | None = None) -> str:
    """Format retrieved nodes with deduplicated page text and section/page headers."""
    if not nodes:
        return "No matching sections found."
    parts = []
    seen_pages = set()
    for node in nodes:
        start = node.get("start_index") or node.get("page_index")
        end = node.get("end_index") or start
        header = f"[Node: {node['node_id']} | Section: '{node['title']}' | Pages: {format_page_ref(node)}]"
        if page_map and start is not None:
            page_chunks = []
            for p in range(int(start), int(end) + 1):
                if p in seen_pages:
                    continue
                seen_pages.add(p)
                txt = page_map.get(p) or page_map.get(str(p))
                if txt:
                    page_chunks.append(f"[Page {p}]\n{txt}")
            if not page_chunks:
                continue
            body = "\n\n".join(page_chunks)
        else:
            body = node.get("text") or node.get("summary") or "Content not available."
        parts.append(f"{header}\n{body}")
    return "\n\n---\n\n".join(parts)
```

### 3. Option A — Agentic Search (`create_agent` + `@tool`)

Matches the repo's LangChain agent style (`1-langchain_intro.ipynb`). Gives the agent two tools so it can inspect the tree, fetch sections, verify whether the answer is there, and **retry on another node** if the first guess misses.

```python
from langchain.agents import create_agent
from langchain.tools import tool


@tool
def get_document_tree() -> str:
    """Get the compressed hierarchical tree index (table of contents + summaries + page ranges) of the PDF."""
    return json.dumps(compress_tree(pageindex_tree), indent=2)


@tool
def fetch_sections(node_ids: list[str]) -> str:
    """Fetch full page-marked text and page citations for one or more node_ids from the document tree."""
    nodes = find_nodes_by_ids(pageindex_tree, node_ids)
    return format_nodes_context(nodes, page_map=page_map)


SYSTEM_PROMPT = (
    "You are an expert document analyst answering questions over a PDF using its PageIndex tree.\n"
    "Follow these steps strictly:\n"
    "1. Call `get_document_tree` first to inspect the document structure.\n"
    "2. Reason over the section titles, summaries, and page ranges to pick the 1-3 most relevant `node_id`s "
    "(for background facts, study site stats, or prior work, check Introduction and Literature Review first).\n"
    "3. Call `fetch_sections` with those `node_id`s to read the actual content.\n"
    "4. Answer ONLY using the fetched content. For every claim, cite the exact section title and page number "
    "from the [Page X] marker (e.g., [Section: 'I. INTRODUCTION', Page 2]). "
    "If the fetched sections don't have the answer, call `fetch_sections` once on the next most likely node_id(s) before saying you couldn't find it."
)

rag_agent = create_agent(
    model="groq:openai/gpt-oss-20b",
    tools=[get_document_tree, fetch_sections],
    system_prompt=SYSTEM_PROMPT,
)
```

Observed output (agent self-corrected after first guess missed):

```text
============================================================
Query: How much area shrinkage did the Kenai Peninsula experience?
============================================================
  -> Tool call: get_document_tree({})
  -> Tool call: fetch_sections({'node_ids': ['0006']})
  -> Tool call: fetch_sections({'node_ids': ['0001']})

Answer:
The Kenai Peninsula in south-central Alaska experienced a **12 % area shrinkage between 1986 and 2016**. [Section: 'I. INTRODUCTION', Page 2]
```

### 4. Option B — One-Shot Structured Search (`with_structured_output`)

Uses `ChatGroq` + `load_dotenv()` (matching `src/RAG/rag.ipynb`) and `llm.with_structured_output(TreeSearchResult)` (matching `5-structured_output.ipynb`) instead of `create_agent(..., tools=[])`, avoiding Groq's `Tool choice is none` error.

```python
import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")


class TreeSearchResult(BaseModel):
    thinking: str = Field(description="Step-by-step reasoning about which tree sections answer the query")
    node_list: list[str] = Field(description="1-3 most likely node_id strings from the document tree")


llm = ChatGroq(model="openai/gpt-oss-20b")

tree_search_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are selecting sections from a document's tree (Table of Contents) that best answer the user's query.\n"
        "Rules:\n"
        "1. Do NOT call any tools — the full document tree is already provided in the user message.\n"
        "2. Each node's `summary` is only a SHORT truncated preview; the answer may appear later inside that section even if missing from the preview.\n"
        "3. NEVER return an empty `node_list`. Always pick the 1-3 most likely `node_id` strings so the answer step can read the full text.\n"
        "4. For background facts, prior-study stats, or study-area details, pick Introduction and Literature Review. "
        "For models/methods, pick Methodology and Modelling. For authors/title/abstract, pick the title node (page 1).",
    ),
    ("human", "Query: {query}\n\nDocument Tree:\n{tree}"),
])

tree_search_chain = tree_search_prompt | llm.with_structured_output(TreeSearchResult)

answer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert document analyst. Answer ONLY using the provided context below. "
        "For every claim, cite the exact section title and page reference from the header "
        "(e.g., [Section: 'I. INTRODUCTION', Page 2]) using the exact [Page X] marker. "
        "If the context doesn't contain enough information, say so.\n\n"
        "Context:\n{context}",
    ),
    ("human", "{question}"),
])

answer_chain = answer_prompt | llm


def llm_tree_search(query: str, tree: list) -> TreeSearchResult:
    compressed = json.dumps(compress_tree(tree), indent=2)
    return tree_search_chain.invoke({"query": query, "tree": compressed})


def vectorless_rag(query: str, tree: list, verbose: bool = True) -> str:
    """Full 3-step PageIndex RAG: Tree Search -> Retrieve Nodes -> Cited Generation."""
    search_res = llm_tree_search(query, tree)
    nodes = find_nodes_by_ids(tree, search_res.node_list)
    context = format_nodes_context(nodes, page_map=page_map)
    response = answer_chain.invoke({"context": context, "question": query})
    return response.content
```

Observed outputs from `test_queries`:

```text
Query: How much area shrinkage did the Kenai Peninsula experience?
Selected node IDs: ['0006']
Sections found: ['VI. RESULTS AND DISCUSSION']
Answer: The provided context does not contain any information about area shrinkage on the Kenai Peninsula.
------------------------------------------------------------
Query: What models are used and ensembled for forecasting glacier changes?
Selected node IDs: ['0005', '0006']
Sections found: ['V. MODELLING', 'VI. RESULTS AND DISCUSSION']
Answer: Hybrid LSTM + Hybrid RNN ensembled via inverse-RMSE weighted averaging
  - Hybrid LSTM: [Section: "V. MODELLING", Page 5]
  - Hybrid RNN:  [Section: "V. MODELLING", Page 6]
  - Ensemble metrics (RMSE 0.364, MAE 0.312, Precision 0.805): [Section: "VI. RESULTS AND DISCUSSION", Page 7]
------------------------------------------------------------
Query: Who are the authors of this paper?
Selected node IDs: ['0000', '0001']
Sections found: ['Modelling Glacier Dynamics and Sea Level Rise for Future Projections in the Gulf of Alaska', 'I. INTRODUCTION']
Answer: Harsh Mahanti, Roumo Kundu, Swayam Gupta, Tannisha Kundu, Taha Fatma, Piyush Jaiswal
  [Section: 'Modelling Glacier Dynamics and Sea Level Rise for Future Projections in the Gulf of Alaska', Page 1]
```

> **Note:** On an earlier run before updating the router prompt, Option B returned `Selected node IDs: []` because the truncated 220-char previews didn't mention `"Kenai Peninsula"`.

---

## Agentic Search vs One-Shot Search (Live Comparison)

Observed on the exact same query (*"How much area shrinkage did the Kenai Peninsula experience?"*):

| Aspect | One-Shot Search (Option B: `vectorless_rag`) | Agentic Search (Option A: `rag_agent`) |
| :--- | :--- | :--- |
| **Flow** | Tree → pick node(s) **once** → read → answer | Tree → pick node(s) → **read & verify** → if missing, **pick again** → answer |
| **Result on Kenai query** | Guessed `['0006']`, missed → **gave up** | Guessed `['0006']`, missed → **retried `['0001']`** → **12% (1986–2016)** |
| **Sensitivity to weak summaries** | High ("wrong branch = wrong answer") | Lower (self-corrects after reading actual text) |
| **Latency & token cost** | Predictable & cheaper (always 2 LLM calls) | Higher & variable (extra loop calls on misses) |
| **Best for** | Clean, well-summarized trees where the 1st pick usually hits | Ambiguous queries, weak/missing summaries, multi-section answers |

**Key takeaway:**
- **One-shot** depends heavily on strong, accurate node summaries (otherwise a single wrong pick fails).
- **Agentic** trades a little extra latency/tokens for **self-correction**.
- Next upgrade for Option B: generate real entity-rich node summaries once at index time (cached in `pageindex_cache.json`) and/or add a retry loop excluding already-tried `node_id`s.

---

## Troubleshooting Summary

| Observed Issue | Cause | Fix |
| :--- | :--- | :--- |
| Agent returned *"unable to retrieve"* after fetching all nodes | `pi_client.get_tree(doc_id, node_summary=True)` returned only `title`, `node_id`, `start_index`, `end_index` (no `summary` or `text`). | Fetch page text via `pi_client.get_ocr(doc_id, format="page")`, hydrate nodes with `[Page X]` markers, and cache in `data/pageindex_cache.json`. |
| `PageIndexAPIError: Document structure not found for this document.` | Called `get_ocr(doc_id, format="node")` on a cloud doc without a node-structure payload. | Use `format="page"` instead of `format="node"`. |
| `BadRequestError: Tool choice is none, but model called a tool` (`get_document_tree`) | `create_agent(..., tools=[], response_format=TreeSearchResult)` binds no tools on Groq, yet `openai/gpt-oss-20b` hallucinated a tool call. | Switch Step 1 to `tree_search_prompt \| llm.with_structured_output(TreeSearchResult)` and explicitly state *"Do NOT call any tools."* |
| One-shot router returned `node_list: []` or only `['0006']` | `summary[:220]` fallback only showed page headers/title text (missed Kenai Peninsula on p.2), and single-shot search has no retry. | Update router prompt to forbid `[]` and pick 1–3 candidate nodes; use Agentic Search (Option A) or cache real LLM node summaries. |
| External notebook edits didn't take effect / `SyntaxError: em_prompt=(` | VS Code kept the old open `.ipynb` buffer (overwriting external edits on run) plus a stray paste typo. | Reload/revert the notebook tab when modified on disk before re-running cells. |
