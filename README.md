# 🔍 ClauseLens

**ClauseLens** is an advanced Retrieval-Augmented Generation (RAG) system designed for high-precision analysis of financial documents (10-K reports) and insurance policies. Built with LangChain and powered by local SLMs via Ollama, it combines semantic and keyword search to deliver accurate, citation-backed answers.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![LangChain](https://img.shields.io/badge/LangChain-1.2.7-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.53+-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## 🎯 Key Features

### 🔬 **Hybrid Search Architecture**
- **Semantic Search (FAISS)**: Understands meaning and context (e.g., "What happens if I get sick?")
- **Keyword Search (BM25)**: Finds exact terms and legal codes (e.g., "Section 404", "Clause 14.2")
- **Reciprocal Rank Fusion (RRF)**: Intelligently merges results from both systems

### 💾 **Persistent Session Management**
- Create multiple isolated sessions for different documents
- Vector embeddings and chat history automatically saved to disk
- Resume analysis anytime without re-uploading documents

### 🧠 **Context-Aware Conversations**
- Built-in chat memory maintains conversation context
- Ask follow-up questions naturally
- References previous exchanges within the same session

### 🏠 **Privacy-First & Cost-Effective**
- Runs 100% locally using Ollama (no cloud API costs)
- Small Language Models (SLMs) for fast inference
- Your sensitive financial data never leaves your machine

### 🐳 **Docker Ready**
- Containerized deployment for production environments
- Easy scaling and reproducibility

---

## 🏗️ System Architecture

### High-Level Architecture

```mermaid
graph TB
    subgraph "User Interface"
        UI[Streamlit UI<br/>Session Manager<br/>Chat Interface]
    end
    
    subgraph "ClauseLens Engine"
        direction TB
        SE[Session Manager<br/>UUID-based Isolation]
        
        subgraph "Ingestion Pipeline"
            PDF[PyPDF Loader] --> TS[Text Splitter<br/>1000 chars, 200 overlap]
            TS --> IDX[Dual Indexing]
        end
        
        subgraph "Storage Layer"
            FAISS[(FAISS Vector Store<br/>./vector_store/session_id/)]
            BM25[(BM25 Index<br/>bm25.pkl)]
            HIST[(Chat History<br/>In-Memory Store)]
        end
        
        subgraph "Query Pipeline"
            HYB[Hybrid Retriever<br/>BM25 + FAISS]
            RRF[Reciprocal Rank Fusion]
            LCEL[LCEL Chain<br/>Retrieve → Prompt → LLM → Parse]
        end
    end
    
    subgraph "Ollama Local Inference"
        LLM[Qwen 2.5 3B<br/>Temperature: 0]
        EMB[nomic-embed-text<br/>768-dim embeddings]
    end
    
    UI -->|Upload PDF| SE
    UI -->|Query| SE
    SE --> Ingestion
    PDF --> IDX
    IDX -->|Save| FAISS
    IDX -->|Save| BM25
    SE -->|Retrieve| HYB
    HYB -->|Query Both| FAISS
    HYB -->|Query Both| BM25
    HYB --> RRF
    RRF --> LCEL
    LCEL -->|Generate Embeddings| EMB
    LCEL -->|Generate Answer| LLM
    LCEL -->|Update| HIST
    LCEL -->|Response| UI
    
    style UI fill:#e1f5ff
    style FAISS fill:#fff4e1
    style BM25 fill:#fff4e1
    style HIST fill:#fff4e1
    style LLM fill:#e8f5e9
    style EMB fill:#e8f5e9
    style RRF fill:#f3e5f5
```

### Detailed Ingestion Flow

```mermaid
sequenceDiagram
    participant User
    participant Streamlit
    participant Engine
    participant PyPDF
    participant Splitter
    participant FAISS
    participant BM25
    participant Disk
    
    User->>Streamlit: Upload PDF
    Streamlit->>Engine: ingest_file(path)
    Engine->>PyPDF: Load PDF
    PyPDF-->>Engine: Document objects
    Engine->>Splitter: split_documents(docs)
    Splitter-->>Engine: Text chunks (1000 chars)
    
    par Parallel Indexing
        Engine->>FAISS: Create/Update vector index
        FAISS->>Ollama: Generate embeddings
        Ollama-->>FAISS: 768-dim vectors
    and
        Engine->>BM25: Build keyword index
        BM25-->>Engine: Inverted index
    end
    
    Engine->>Disk: Save FAISS index
    Engine->>Disk: Pickle BM25 retriever
    Engine-->>Streamlit: Success + chunk count
    Streamlit-->>User: "Indexed N chunks"
```

### Query Execution Flow

```mermaid
sequenceDiagram
    participant User
    participant Streamlit
    participant Engine
    participant History
    participant FAISS
    participant BM25
    participant RRF
    participant Ollama
    
    User->>Streamlit: Ask question
    Streamlit->>Engine: get_chain().stream(query)
    Engine->>History: Load chat history
    
    par Hybrid Retrieval
        Engine->>FAISS: similarity_search(query, k=4)
        FAISS-->>Engine: Top 4 semantic matches
    and
        Engine->>BM25: invoke(query, k=4)
        BM25-->>Engine: Top 4 keyword matches
    end
    
    Engine->>RRF: Fuse results
    RRF-->>Engine: Top 5 merged chunks
    Engine->>Ollama: Prompt with context + history
    Ollama-->>Engine: Stream tokens
    Engine-->>Streamlit: Stream response
    Streamlit-->>User: Display answer
    Engine->>History: Save user query + AI response
```

---

## 🚀 Quick Start

### Prerequisites

1. **Python 3.10+**
2. **Ollama** installed and running ([Installation Guide](https://ollama.ai))

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ClauseLens.git
cd ClauseLens

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Pull required Ollama models
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

### Run Locally

```bash
streamlit run app.py
```

Navigate to `http://localhost:8501` in your browser.

### Docker Deployment

```bash
# Build the image
docker build -t clauselens .

# Run the container
docker run -p 8501:8501 clauselens
```

**Note:** For Docker to access Ollama on your host machine, you may need to configure networking or set the `OLLAMA_HOST` environment variable.

---

## 📖 Usage Guide

### 1. Create a Session

In the sidebar, enter a session name (e.g., `apple-10k-2024`) to create or switch to a session.

### 2. Upload Documents

Click **"Upload PDF"** and select your financial document or insurance policy. Click **"Add to Knowledge Base"** to index it.

### 3. Ask Questions

Type your question in the chat input:
- ✅ "What is the total revenue for fiscal year 2024?"
- ✅ "List all exclusions for pre-existing conditions."
- ✅ "What does Section 404 say about internal controls?"

### 4. Manage Sessions

- **Switch Sessions**: Type a different name in "Session Name"
- **Clear Data**: Click **"🗑️ Clear Current Session Data"** to delete stored indexes and chat history

---

## 🧪 How It Works

### Hybrid Search: The Core Innovation

Traditional RAG systems rely solely on **semantic search** (vector similarity), which struggles with:
- Exact terminology (e.g., "401(k)" vs "retirement plan")
- Legal codes and section numbers
- Specific dates and numerical values

ClauseLens combines two complementary approaches:

| Search Type | Best For | Technology |
|-------------|----------|------------|
| **Semantic (FAISS)** | Conceptual questions, paraphrasing | 768-dim embeddings via `nomic-embed-text` |
| **Keyword (BM25)** | Exact terms, codes, numbers | TF-IDF with saturation + length normalization |

**Reciprocal Rank Fusion (RRF)** merges results by ranking position, not raw scores:

$$\text{score}(d) = \sum_{r \in \{FAISS, BM25\}} \frac{1}{60 + \text{rank}_r(d)}$$

Documents that rank highly in **both** systems get the highest final scores.

### Persistence Strategy

```
./vector_store/
├── session-1/
│   ├── index.faiss          # FAISS vector index
│   ├── index.pkl            # FAISS metadata
│   └── bm25.pkl             # Serialized BM25 retriever
├── session-2/
│   └── ...
```

- **FAISS Index**: Saved using `FAISS.save_local()`
- **BM25 Index**: Pickled Python object
- **Chat History**: Stored in-memory (can be extended to Redis/SQLite)

---

## 🛠️ Configuration

### Customize Models

Edit `rag_engine.py`:

```python
MODEL_NAME = "qwen2.5:7b"        
EMBEDDING_MODEL = "mxbai-embed-large"
```

### Adjust Chunking Strategy

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=300,
    separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
)
```

### Retrieval Parameters

```python
self.faiss_retriever = self.vector_store.as_retriever(
    search_kwargs={"k": 6}  # Return top 6 results from FAISS
)
self.bm25_retriever.k = 6
```

---

## 📁 Project Structure

```
ClauseLens/
├── app.py                  # Streamlit UI and session management
├── rag_engine.py           # Core RAG logic (ingestion, retrieval, chain)
├── requirements.txt        # Python dependencies
├── Dockerfile              # Container configuration
├── README.md               # This file
├── vector_store/           # Persisted indexes (auto-created)
│   └── {session_id}/
│       ├── index.faiss
│       ├── index.pkl
│       └── bm25.pkl
└── data/                   # Optional: Sample documents (not tracked)
```
