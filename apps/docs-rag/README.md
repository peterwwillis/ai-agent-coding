
## Local documentation RAG agent (`docs-rag.py`)

Ask natural-language questions about system tools and get accurate answers
sourced directly from locally installed man pages.  The agent uses
**Retrieval-Augmented Generation (RAG)**: man pages are split into chunks,
embedded into a local vector database (ChromaDB), and at query time the most
relevant chunks are retrieved and passed as context to a local LLM via
[Ollama](https://ollama.com/).  No internet connection or API keys are needed.

### Prerequisites

```bash
poetry install                # install dependencies (including chromadb)
ollama serve                  # start the Ollama daemon
ollama pull nomic-embed-text  # embedding model (used during ingest & query)
ollama pull llama3.2          # (or any other chat model you prefer)
```

Or to run without installing dependencies, use `poetry run`:
```bash
poetry run ./docs-rag.py ingest
poetry run ./docs-rag.py query "your question"
```

### Quick start

```bash
# 1. Index all installed man pages (runs once; may take several minutes for
#    large installations – progress is printed every 200 pages).
poetry run ./docs-rag.py ingest

# 2. Ask a question:
poetry run ./docs-rag.py query "How do I find all files modified in the last 24 hours?"

# 3. Interactive mode:
poetry run ./docs-rag.py query --interactive

# 4. Show which man-page sections were used to build the answer:
poetry run ./docs-rag.py query --show-sources "How do I change file ownership recursively?"
```

### Ingest options

| Flag | Default | Description |
|---|---|---|
| `--man-dirs DIR …` | platform-specific | Man page directories to scan (`/usr/share/man` plus common Homebrew paths on macOS) |
| `--doc-dirs DIR …` | platform-specific | Documentation directories to scan (`/usr/share/doc` plus common Homebrew doc paths on macOS) |
| `--info-dirs DIR …` | platform-specific | GNU info directories to scan (`/usr/share/info` plus common Homebrew info paths on macOS) |
| `--sections N …` | all | Only index specific sections (e.g. `--sections 1 8`) |
| `--force` | off | Re-embed already-indexed entries |
| `--embed-model MODEL` | `nomic-embed-text` | Ollama embedding model |
| `--ollama-url URL` | `http://localhost:11434` | Ollama base URL |
| `--db-path DIR` | Linux: `~/.local/share/docs-rag/chroma`; macOS: `~/Library/Application Support/docs-rag/chroma` | ChromaDB storage path |
| `--batch-size N` | `50` | Write batch size |
| `--workers N` | `4` | Parallel embedding workers |

### Query options

| Flag | Default | Description |
|---|---|---|
| `--interactive` / `-i` | off | Enter interactive Q&A loop |
| `--quality fast|balanced|best` | `balanced` | Preset: fast=2 chunks, balanced=4, best=8 |
| `--chat-model MODEL` | `llama3.2` | Ollama chat/completion model |
| `--top-k N` | `4` (balanced) | Number of context chunks to retrieve (overrides --quality) |
| `--show-sources` | off | Print the retrieved source chunks |
| `--embed-model MODEL` | `nomic-embed-text` | Ollama embedding model |
| `--ollama-url URL` | `http://localhost:11434` | Ollama base URL |
| `--db-path DIR` | Linux: `~/.local/share/docs-rag/chroma`; macOS: `~/Library/Application Support/docs-rag/chroma` | ChromaDB storage path |

### Ollama configuration

**Context size**: Ollama models default to 2048-8192 context tokens depending on the model. With 800-char chunks:
- `--quality fast` (2 chunks) → ~1600 chars → works with 2048 context
- `--quality balanced` (4 chunks) → ~3200 chars → needs 4096 context
- `--quality best` (8 chunks) → ~6400 chars → needs 8192 context

To increase context, set the environment variable before running:
```bash
export OLLAMA_NUM_CTX=4096
poetry run ./docs-rag.py query "your question"
```

Or pull a model that supports larger context (e.g., `ollama pull llama3.1:8b` supports up to 128k).

### Tips

* **Section filtering** dramatically reduces ingest time.  Sections 1 (user
  commands) and 8 (admin commands) cover the most useful material:
  ```bash
  poetry run ./docs-rag.py ingest --sections 1 8
  ```
* **Resume support**: re-running `ingest` skips already-indexed chunks, so
  you can safely interrupt and restart.
* **Multiple man trees**: pass several `--man-dirs` to combine the system
  tree with locale-specific or third-party trees.
* **/usr/share/doc**: add `--doc-dirs /usr/share/doc` to also index README
  and CHANGELOG files for installed packages (secondary to man pages).
