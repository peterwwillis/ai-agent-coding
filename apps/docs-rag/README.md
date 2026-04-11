# docs-rag.py

Local documentation RAG using ChromaDB and any OpenAI-compatible LLM server.

## Architecture

```
docs-rag.py       # CLI entry point
├── embed.py      # embedding backends (API / local CPU)
├── llm.py        # LLM generation
└── docs-rag.py   # RAG logic, document parsing, ChromaDB
```

## Design

```
┌─────────────┐      ┌─────────────┐      ┌─────────────┐      ┌─────────────┐
│   Ingest    │      │   Query     │      │   Server    │      │    MCP     │
├─────────────┤      ├─────────────┤      ├─────────────┤      ├─────────────┤
│ man pages  │      │ question   │      │ HTTP server │      │ stdio server│
│ doc files │      │ → embed    │      │ for agents │      │ for local  │
│ info pages│      │ → chromadb│      │            │      │ agents    │
│           │      │ → chunks   │      │            │      │           │
│ → chromadb│      │ → (LLM opt)│      │            │      │           │
└─────────────┘      └─────────────┘      └─────────────┘      └─────────────┘
```

- **Ingest**: Parses man pages, doc files, info pages → chunks → embeds → stores in ChromaDB
- **Query**: Embeds question → retrieves similar chunks from ChromaDB → (optionally) sends to LLM
- **Server**: HTTP server for other AI agents to query RAG directly
- **MCP**: Model Context Protocol stdio server for local agents (Claude Desktop, LocalAI, etc.)

## Prerequisites

```bash
poetry install                # install dependencies (chromadb, mcp)
# LLM server with OpenAI-compatible API (LM Studio, Ollama, LocalAI, etc.)
```

## Running Tests

```bash
make test
# OR:
poetry run pytest tests/ -v
# OR (activates venv first):
poetry shell && pytest tests/ -v
```

**Important:** Do NOT run `python -m pytest` directly — it uses system Python, not the Poetry venv.

Optional embedding backends:
- `local`: sentence-transformers (CPU) - `pip install sentence-transformers`
- `fastembed`: FastEmbed (lighter, CPU-first, optional GPU) - `pip install fastembed`

## Quick Start

```bash
# 1. Index all installed man pages (run once; may take several minutes)
poetry run ./docs-rag.py ingest

# 2. Retrieve chunks only (for other tools to use)
poetry run ./docs-rag.py query "How do I find files modified in the last 24 hours?"

# 3. Get LLM answer
poetry run ./docs-rag.py query "question" --llm

# 4. JSON output for programmatic use
poetry run ./docs-rag.py query "question" --json

# 5. Start MCP HTTP server for other agents
poetry run ./docs-rag.py server --port 8080

# 6. Run MCP stdio server (for Claude Desktop, LocalAI, etc.)
poetry run ./docs-rag.py mcp
```

## Embedding Backends

Three embedding backends are available:

| Backend | Description | Use case |
|---------|-------------|----------|
| `api` (default) | OpenAI-compatible API via HTTP | Use with Ollama, LM Studio, LocalAI |
| `local` | sentence-transformers (CPU-only) | No server needed, works offline |
| `fastembed` | FastEmbed (lightweight, CPU-first) | Fast, smaller models, optional GPU support |

```bash
# Use API backend (default)
poetry run ./docs-rag.py query "question"

# Use local CPU backend
poetry run ./docs-rag.py query "question" --embed-backend local

# Use fastembed backend
poetry run ./docs-rag.py query "question" --embed-backend fastembed
```

## Options

### Shared (all subcommands)

| Flag | Default | Description |
|---|---|---|
| `--db-path DIR` | `~/.local/share/docs-rag/chroma` | ChromaDB directory |
| `--embed-backend api\|local` | `api` | Embedding backend |
| `--embed-model MODEL` | `nomic-embed-text` | Embedding model |
| `--llm-url URL` | `http://localhost:11434/v1` | LLM API base URL |
| `--collection NAME` | `docs-pages` | ChromaDB collection |
| `--verbose`, `-v` | off | Verbose output |

### Ingest

| Flag | Default | Description |
|---|---|---|
| `--man-dirs DIR …` | platform-specific | Man page directories |
| `--doc-dirs DIR …` | platform-specific | Doc directories to index |
| `--info-dirs DIR …` | platform-specific | GNU info directories |
| `--sections N …` | all | Only index specific sections (e.g. `--sections 1 8`) |
| `--force` | off | Re-embed already-indexed entries |
| `--batch-size N` | `50` | Write batch size |
| `--workers N` | `4` | Parallel embedding workers |

### Query

| Flag | Default | Description |
|---|---|---|
| `question` | (required) | Question to ask |
| `--interactive`, `-i` | off | Interactive Q&A loop |
| `--quality fast\|balanced\|best` | `balanced` | fast=2, balanced=4, best=8 chunks |
| `--top-k N` | 4 | Number of chunks to retrieve |
| `--chat-model MODEL` | `llama3.2` | Chat model for LLM |
| `--json` | off | JSON output |
| `--llm` | off | Enable LLM query (off by default) |

### Server

| Flag | Default | Description |
|---|---|---|
| `--host HOST` | `127.0.0.1` | Host to bind to |
| `--port PORT` | `8080` | Port to bind to |
| `--top-k N` | `4` | Default chunks to retrieve |

### MCP (stdio server)

| Flag | Default | Description |
|---|---|---|
| `--top-k N` | `4` | Default chunks to retrieve |
| `--chunk-threshold N` | `0.5` | Chunk distance threshold for filtering |

#### Chunk Threshold Explained

The `--chunk-threshold` option filters retrieved chunks based on their semantic similarity distance (0 to 1, where 0 = identical meaning, 1 = completely unrelated).

- **Lower values (0.0 - 0.3)**: Strict filtering - returns only highly similar chunks
- **Medium values (0.4 - 0.6)**: Balanced - returns relevant but diverse chunks (recommended default)
- **Higher values (0.7 - 1.0)**: Loose filtering - returns more chunks, including borderline ones

**How it affects results:**
- **Too strict (< 0.3)**: May miss relevant information, answers can be incomplete
- **Too loose (> 0.7)**: Can include noise, incorrect chunks can mislead the LLM
- **Balanced (0.4 - 0.6)**: Best for most queries, provides relevant chunks without excessive noise

**Tips for improving LLM results:**
1. **Start with balanced (0.5)**: Good default for general queries
2. **Lower threshold for complex questions**: Use 0.3-0.4 when you need multiple perspectives on a topic
3. **Raise threshold for narrow questions**: Use 0.6-0.7 when your question is very specific
4. **Adjust based on distance scores**: Check `--show-sources` output to see actual distance values
5. **Iterate**: If answers are off-topic, raise threshold; if answers are too narrow, lower it

## MCP Mode

docs-rag.py supports [Model Context Protocol](https://modelcontextprotocol.info/) for local agents. This allows AI assistants like Claude Desktop or LocalAI to call the RAG system directly as an MCP tool.

```bash
# 6. Run MCP stdio server
poetry run ./docs_rag.py mcp
```

### Claude Desktop Configuration

Add to `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "docs-rag": {
      "command": "poetry",
      "args": ["run", "./docs-rag.py", "mcp"],
      "env": {}
    }
  }
}
```

Or with absolute path:

```json
{
  "mcpServers": {
    "docs-rag": {
      "command": "python",
      "args": ["/absolute/path/to/docs_rag.py", "mcp"]
    }
  }
}
```

### LocalAI Configuration

Add to your model configuration:

```yaml
mcp:
  stdio: |
    {
      "mcpServers": {
        "docs-rag": {
          "command": "poetry",
          "args": ["run", "./docs_rag.py", "mcp"]
        }
      }
    }
```

### Available Tools

When connected via MCP, the following tools are available:

| Tool | Description |
|---|---|
| `query_docs` | Query documentation RAG system, returns relevant chunks as JSON |

**query_docs arguments:**
- `question` (string, required): The question to ask
- `n` (integer, optional): Number of chunks to retrieve (default: 4)

## HTTP API

```bash
# Health check
curl http://127.0.0.1:8080/health

# List tools
curl http://127.0.0.1:8080/tools

# Query (returns chunks only, no LLM)
curl -X POST http://127.0.0.1:8080/query \
  -H "Content-Type: application/json" \
  -d '{"question": "how to switch TLP mode?", "n": 4}'
```

## Config file

Create `~/.config/docs-rag/config.yaml`:

```yaml
db_path: /data/docs-rag/chroma
embed_backend: local
embed_model: all-MiniLM-L6-v2
llm_url: http://192.168.1.10:11434/v1
collection: docs-pages

ingest:
  man_dirs:
    - /usr/share/man
  sections: ["1", "8"]
  batch_size: 100

query:
  chat_model: llama3.2
  top_k: 8
```
