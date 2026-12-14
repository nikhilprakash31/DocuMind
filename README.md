# 🧠 DocuMind
### Ask Your Documents. Verify Every Answer.

<p align="center">
  A local-first document intelligence and conversational RAG application for asking questions across PDF libraries, exploring cited evidence, and inspecting the exact source pages behind generated answers.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/LangChain-RAG-1C3C3C?style=for-the-badge" alt="LangChain">
  <img src="https://img.shields.io/badge/Ollama-Local%20LLMs-black?style=for-the-badge" alt="Ollama">
  <img src="https://img.shields.io/badge/ChromaDB-Vector%20Store-5B4BDB?style=for-the-badge" alt="ChromaDB">
</p>

---

## 📌 Overview

**DocuMind** is a NotebookLM-inspired, local document intelligence assistant built around Retrieval-Augmented Generation (RAG).

It lets users upload PDF documents, ask questions across one or more documents, and explore answers with source citations and structured evidence cards. Rather than presenting a generated response on its own, DocuMind connects answer references to retrieved document passages and provides an embedded PDF viewer for inspecting cited pages.

The application uses locally served language and embedding models through **Ollama**, with **ChromaDB** for persistent vector storage and **SQLite** for document registry metadata.

**Core objective:** make document-based question answering easier to inspect, trace, and verify.

> DocuMind is designed for local execution. The language model and embedding model are served by Ollama on the machine running the application.

---

## ✨ Key Capabilities

### 📄 PDF ingestion and validation

- Upload and process PDF documents.
- Validate file type, PDF signature, readability, encryption status, page count, and extractable text.
- Extract text page by page.
- Normalize page numbering to one-based page numbers.
- Generate SHA-256 content hashes for deterministic document identification.
- Detect duplicate document content.
- Split extracted content into chunks while preserving document and page metadata.

### 🔎 Semantic search and retrieval

- Generate vector embeddings using `nomic-embed-text` through Ollama.
- Store document chunks in a persistent ChromaDB collection.
- Retrieve semantically relevant passages using cosine similarity.
- Scope retrieval using document-level filters.
- Preserve source metadata for downstream citation mapping.

### 💬 Grounded question answering

- Generate answers using the local `llama3.2:3b` model through Ollama.
- Provide retrieved passages as context to the generation chain.
- Use a grounding-oriented prompt to keep responses tied to supplied document context.
- Return a fallback response when retrieval does not provide usable context.
- Expose retrieval sources and response metadata through structured application models.

### 🔗 Citation verification and evidence cards

- Recognize page-based citation references in generated answers.
- Resolve references against the retrieved document chunks.
- Validate cited page numbers against document page metadata.
- Convert recognized references into normalized citation markers.
- Display evidence cards with source filename, page number, quoted snippet, and retrieval information.
- Identify references that cannot be verified against the retrieved context.

### 🧵 Conversational sessions

- Maintain separate conversation sessions.
- Persist conversation history between application runs.
- Reformulate follow-up questions into standalone retrieval queries using recent dialogue context.
- Fall back to the original question if query reformulation fails.
- Keep independent research threads isolated from one another.

### 🖥️ Streamlit workspace

- NotebookLM-inspired document and chat workspace.
- Multi-document upload and management.
- Multi-session conversation navigation.
- Document-scoped question answering.
- Embedded PDF viewing for source inspection.
- Light and dark themes with saved theme preference.
- Evidence cards and citation-oriented answer presentation.

---

## 🏛️ System Architecture

DocuMind separates the user interface, service orchestration, ingestion, retrieval, generation, conversation handling, and persistence into distinct modules.

```mermaid
flowchart TD
    A["Streamlit Workspace"] --> B["DocuMindService"]

    B --> C["PDF Ingestion Pipeline"]
    B --> D["Conversational RAG"]
    B --> E["Document Registry"]
    B --> F["Vector Store"]

    C --> C1["PDF Validation"]
    C1 --> C2["Text Extraction"]
    C2 --> C3["SHA-256 Duplicate Detection"]
    C3 --> C4["Recursive Chunking"]

    C4 --> G["Nomic Embeddings via Ollama"]
    G --> F

    D --> D1["Conversation Manager"]
    D1 --> D2["Query Reformulation"]
    D2 --> H["Semantic Retrieval"]
    F --> H

    H --> I["Local LLM Generation"]
    I --> J["Citation & Evidence Mapping"]
    J --> A

    E --> K[("SQLite")]
    F --> L[("ChromaDB")]
    D1 --> M[("Conversation Files")]
```

### Request lifecycle

1. A user uploads PDF files through the Streamlit interface.
2. The ingestion pipeline validates each PDF and extracts its page text.
3. SHA-256 hashing identifies document content and helps detect duplicates.
4. Extracted pages are split into chunks with document and page metadata.
5. The embedding adapter creates document vectors and stores them in ChromaDB.
6. A user question is optionally reformulated using recent conversation history.
7. The retriever searches the vector store for relevant passages.
8. The local language model generates an answer using the retrieved context.
9. The citation mapper resolves answer references against retrieved passages.
10. The interface presents the answer, evidence cards, and source-page inspection.

---

## 🧰 Technology Stack

| Technology | Role |
|---|---|
| Python 3.12 | Application language |
| Streamlit | Interactive web interface |
| LangChain Core | Document, prompt, message, and embedding abstractions |
| LangChain Community | PDF document loading |
| LangChain Ollama | Local chat model and embedding integration |
| Ollama | Local model runtime |
| Llama 3.2 3B | Answer generation and query reformulation |
| Nomic Embed Text | 768-dimensional text embeddings |
| ChromaDB | Persistent vector database and similarity search |
| SQLite | Persistent document registry |
| pypdf | PDF validation and text extraction |
| Pydantic | Structured data models and validation |
| Loguru | Application logging |
| pytest | Automated tests |
| Ruff | Linting and code-quality checks |
| uv | Dependency and environment management |

---

## 🧩 Important Engineering Details

### 1. Document identity and duplicate detection

DocuMind calculates a SHA-256 hash for each PDF's content and uses it to generate a deterministic document identifier. This allows the ingestion process to recognize previously processed document content rather than treating every upload as unrelated.

### 2. Page-aware chunking

PDF text is extracted page by page. Page numbering is normalized to one-based indexing, and metadata such as document ID, filename, page number, total pages, file hash, and upload timestamp is preserved for retrieval and citation workflows.

### 3. Asymmetric embedding prefixes

The Nomic embedding adapter applies task-specific prefixes:

| Operation | Prefix |
|---|---|
| Document embedding | `search_document: ` |
| Query embedding | `search_query: ` |

The adapter also validates the expected embedding dimension of **768** and translates connection or embedding failures into application-specific exceptions.

### 4. Persistent semantic retrieval

ChromaDB stores document chunks and their vectors in a persistent collection. Similarity search uses cosine distance, with lower distance representing a closer match. Retrieval results retain source metadata so the generation and citation layers can trace passages back to their documents.

### 5. Evidence mapping

The citation mapper resolves page references against the retrieved chunks. It checks page bounds, extracts a short evidence snippet, and builds structured evidence cards. References that cannot be matched are recorded as unverified rather than silently treated as confirmed.

### 6. Follow-up question reformulation

When a conversation contains prior assistant responses, the query reformulator uses recent dialogue context to turn a follow-up into a standalone search query. If reformulation fails, the system falls back to the original user question.

---

## 📂 Project Structure

```text
DocuMind/
│
├── .devcontainer/
│   └── devcontainer.json
│
├── src/
│   ├── citations/
│   │   ├── locator.py
│   │   └── mapper.py
│   │
│   ├── conversation/
│   │   ├── chain.py
│   │   ├── manager.py
│   │   └── reformulator.py
│   │
│   ├── core/
│   │   ├── exceptions.py
│   │   └── models.py
│   │
│   ├── document_qa_assistant/
│   │
│   ├── frontend/
│   │   ├── app.py
│   │   └── theme.py
│   │
│   ├── generation/
│   │   ├── chain.py
│   │   └── prompts.py
│   │
│   ├── ingestion/
│   │   ├── loader.py
│   │   ├── splitter.py
│   │   └── validator.py
│   │
│   ├── retrieval/
│   │   └── retriever.py
│   │
│   ├── service/
│   │   └── app_service.py
│   │
│   ├── storage/
│   │   ├── embeddings.py
│   │   ├── ingestion_pipeline.py
│   │   ├── registry.py
│   │   └── vector_store.py
│   │
│   └── utils/
│       └── hashing.py
│
├── tests/
│   ├── conftest.py
│   └── unit/
│       └── ... test modules
│
├── pyproject.toml
├── uv.lock
├── .gitignore
└── README.md
```

---

## ⚙️ Prerequisites

Before running DocuMind, install:

1. **Python 3.12** — the project specifies `>=3.12,<3.13`.
2. **uv** — Python package and environment manager.
3. **Ollama** — local model runtime.
4. Sufficient local memory and disk space for the selected models and indexed documents.

### Install uv

Follow the official installation instructions:

[https://docs.astral.sh/uv/getting-started/installation/](https://docs.astral.sh/uv/getting-started/installation/)

### Install Ollama

Download Ollama:

[https://ollama.com/download](https://ollama.com/download)

Start the Ollama service:

```bash
ollama serve
```

The application uses the default Ollama endpoint:

```text
http://localhost:11434
```

### Download the required models

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

The generation and embedding components expect these models to be available locally through Ollama.

---

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_DOCUMIND_REPOSITORY_URL>
cd DocuMind
```

Replace the repository URL with your actual GitHub repository URL.

### 2. Install dependencies

The repository includes `uv.lock` for reproducible dependency resolution.

```bash
uv sync --locked
```

### 3. Start Ollama

Make sure the Ollama service is running and both required models have been downloaded.

### 4. Launch DocuMind

```bash
uv run streamlit run src/frontend/app.py
```

Open the local application in your browser:

```text
http://localhost:8501
```

---

## 🧪 Running Tests

The project includes automated tests covering application services and core components such as ingestion, validation, retrieval, embeddings, generation, conversations, citations, storage, and UI-related behavior.

Run the test suite:

```bash
uv run pytest -q
```

Run Ruff lint checks:

```bash
uv run ruff check .
```

Run Ruff formatting checks:

```bash
uv run ruff format --check .
```

Apply formatting when needed:

```bash
uv run ruff format .
```

---

## 📖 Using DocuMind

1. Start the application and open the Streamlit workspace.
2. Upload one or more text-readable PDF documents.
3. Wait for document validation, extraction, chunking, embedding, and indexing to complete.
4. Start a conversation and ask a question about the uploaded material.
5. Ask follow-up questions using the context of the current conversation.
6. Inspect citations and evidence cards associated with the answer.
7. Open the cited PDF page in the embedded viewer to verify the source.
8. Create or switch conversation sessions to keep separate research threads organized.

**Note:** The current PDF validation flow requires extractable text. Scanned image-only PDFs are reported as requiring OCR; OCR processing is not implemented in the current ingestion flow.

---

## 🔐 Privacy and Data Handling

DocuMind is designed for local execution:

- Language generation is performed through a local Ollama service.
- Embeddings are generated through the local Ollama service.
- ChromaDB persists the vector index locally.
- SQLite stores document registry information locally.
- Conversation history is persisted by the application.

This architecture avoids depending on a hosted LLM API for the core generation and embedding workflow. However, users remain responsible for their machine, local storage, network configuration, and any external services they choose to use.

---

## ⚠️ Current Limitations

- The application currently processes PDFs with extractable text; OCR for scanned documents is not implemented.
- Ollama must be installed and running locally.
- The configured model names must be available in Ollama.
- Performance depends on the host machine and local model runtime.
- The application does not provide built-in cloud synchronization.
- Citation verification is performed against retrieved chunks; it should not be interpreted as a guarantee that every generated statement is correct.
- Local data directories should be backed up if indexed documents and conversation history need to be retained.

---

## 🔭 Potential Improvements

- [ ] OCR support for scanned PDFs.
- [ ] Support for additional document formats.
- [ ] Configurable model selection from the interface.
- [ ] Retrieval evaluation with benchmark question sets.
- [ ] More advanced reranking and hybrid search.
- [ ] Exportable conversations and evidence reports.
- [ ] Document-level access controls.
- [ ] More detailed ingestion and retrieval observability.
- [ ] Additional end-to-end tests for complete user workflows.

---

## 🤝 Contributing

Contributions and suggestions are welcome.

1. Fork the repository.
2. Create a feature branch:

   ```bash
   git checkout -b feature/your-feature
   ```

3. Implement and test your changes.
4. Run the test and lint commands.
5. Commit your changes:

   ```bash
   git add .
   git commit -m "Add: describe your change"
   ```

6. Push your branch:

   ```bash
   git push origin feature/your-feature
   ```

7. Open a Pull Request with a clear explanation of the change.

---

## 👨‍💻 Author

**Nikhil Prakash**

- GitHub: [@nikhilprakash31](https://github.com/nikhilprakash31)

---

<p align="center">
  <b>DocuMind — From documents to traceable answers.</b>
</p>
