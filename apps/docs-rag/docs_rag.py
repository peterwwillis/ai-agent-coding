#!/usr/bin/env python3
"""docs-rag.py – RAG for local system documentation.

Ingest man/info/doc pages into a local ChromaDB vector store, then retrieve
relevant chunks or answer questions using a local LLM via OpenAI-compatible API.

MCP mode
────────
  Supports Model Context Protocol for local agents (e.g., Claude Desktop,
  LocalAI). Run as: python docs-rag.py mcp

Prerequisites
────────────
  pip install chromadb            # vector database
  pip install mcp              # MCP SDK (for stdio mode)
  LLM server (LM Studio, Ollama, LocalAI, etc.) running with OpenAI-compatible API

Global options
────────────
  --config FILE      YAML config file (default: ~/.config/docs-rag/config.yaml)

Shared options (all subcommands)
───────────────────────────────
  --db-path DIR       ChromaDB directory (default: ~/.local/share/docs-rag/chroma)
  --embed-model MODEL  Embedding model (default: nomic-embed-text)
  --llm-url URL       LLM API base URL (default: http://localhost:11434/v1)
  --collection NAME   ChromaDB collection name (default: docs-pages)
  --verbose, -v       Verbose output

Ingest subcommand
────────────────
  python docs-rag.py ingest [options]

  --man-dirs DIR     Man page directories to scan (default: /usr/share/man)
  --doc-dirs DIR     Doc directories to index (default: /usr/share/doc)
  --info-dirs DIR    GNU info page directories to index (default: /usr/share/info)
  --sections N       Man-page sections to include, e.g. --sections 1 8 (default: all)
  --force            Re-embed and overwrite already-indexed entries
  --batch-size N     ChromaDB write batch size (default: 50)
  --workers N        Number of parallel embedding workers (default: 4)

Query subcommand
───────────────
  python docs-rag.py query "question" [options]
  python docs-rag.py query --interactive [options]

  question            Question to ask (positional, joined into one string)
  --interactive, -i   Start an interactive question-answer session
  --quality PRESET    Query quality: fast (2), balanced (default, 4), best (8)
  --top-k N           Number of chunks to retrieve (default: based on --quality)
  --chat-model MODEL  Chat model (default: llama3.2)
  --json              Output as JSON for other tools
  --llm               Enable LLM query (off by default - retrieves chunks only)

Server subcommand
────────────────
  python docs-rag.py server [options]

  --host HOST         Host to bind to (default: 127.0.0.1)
  --port PORT         Port to bind to (default: 8080)
  --top-k N           Default number of chunks (default: 4)

  Endpoints:
    GET  /health       Health check
    GET  /tools        List available tools (MCP-style)
    POST /query        Query RAG (JSON: {question: str, n: int})

Usage examples
─────────────
  # Index all installed man pages (first run, may take several minutes):
  python docs-rag.py ingest

  # Index only specific man-page sections:
  python docs-rag.py ingest --sections 1 8

  # Retrieve chunks only (for other tools to use):
  python docs-rag.py query "how to switch TLP mode?"
  python docs-rag.py query "question" --json

  # Get LLM answer:
  python docs-rag.py query "question" --llm
  python docs-rag.py query "question" --llm --json

  # Start HTTP server for other agents:
  python docs-rag.py server --port 8080

# Query via HTTP:
  curl -X POST http://127.0.0.1:8080/query \
    -H "Content-Type: application/json" \
    -d '{"question": "how to switch TLP mode?", "n": 4}'

  # Run MCP stdio server (for Claude Desktop, LocalAI, etc.):
  python docs_rag.py mcp

  # Configure in Claude Desktop (claude_desktop_config.json):
  # {"mcpServers": {"docs-rag": {"command": "python", "args": ["/path/to/docs_rag.py", "mcp"]}}}
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from embed import get_embedding_backend
from llm import llm_generate

try:
    from mcp.server.fastmcp import FastMCP
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────────────────
# Defaults
# ─────────────────────────────────────────────────────────────────────────────

APP_NAME = "docs-rag"
APP_DISPLAY_NAME = "Docs RAG"


def _is_macos(platform_name: Optional[str] = None) -> bool:
    return (platform_name or sys.platform) == "darwin"


def default_db_path(
    platform_name: Optional[str] = None,
    xdg_data_home: Optional[str] = None,
) -> Path:
    if _is_macos(platform_name):
        return Path.home() / "Library" / "Application Support" / APP_NAME / "chroma"
    data_home = Path(
        xdg_data_home or os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))
    )
    return data_home / APP_NAME / "chroma"


def default_config_path(
    platform_name: Optional[str] = None,
    xdg_config_home: Optional[str] = None,
) -> Path:
    if _is_macos(platform_name):
        return Path.home() / "Library" / "Application Support" / APP_NAME / "config.yaml"
    config_home = Path(
        xdg_config_home or os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))
    )
    return config_home / APP_NAME / "config.yaml"


def default_man_dirs(platform_name: Optional[str] = None) -> List[str]:
    if _is_macos(platform_name):
        return ["/usr/share/man", "/opt/homebrew/share/man", "/usr/local/share/man"]
    return ["/usr/share/man"]


def default_doc_dirs(platform_name: Optional[str] = None) -> List[str]:
    if _is_macos(platform_name):
        return ["/usr/share/doc", "/opt/homebrew/share/doc", "/usr/local/share/doc"]
    return ["/usr/share/doc"]


def default_info_dirs(platform_name: Optional[str] = None) -> List[str]:
    if _is_macos(platform_name):
        return ["/opt/homebrew/share/info", "/usr/local/share/info", "/usr/share/info"]
    return ["/usr/share/info"]


DEFAULT_DB_PATH = default_db_path()
DEFAULT_MAN_DIRS: List[str] = default_man_dirs()
DEFAULT_DOC_DIRS: List[str] = default_doc_dirs()
DEFAULT_INFO_DIRS: List[str] = default_info_dirs()
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_LOCAL_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHAT_MODEL = "llama3.2"
DEFAULT_LLM_URL = "http://localhost:11434/v1"
DEFAULT_COLLECTION = "docs-pages"
DEFAULT_CONFIG_PATH = default_config_path()

if MCP_AVAILABLE:
    _mcp = FastMCP("docs-rag")

CHUNK_SIZE = 800       # characters per chunk
CHUNK_OVERLAP = 150    # overlap between consecutive chunks
DEFAULT_TOP_K = 6      # number of context chunks to retrieve
MAX_CONTEXT_CHARS = 8000  # truncate total context if very large

SYSTEM_PROMPT = (
    "You are an expert Unix system administrator and developer. "
    "You have access to local man pages and official documentation. "
    "When answering questions, use the provided documentation excerpts to give "
    "accurate, concrete answers with command examples where appropriate. "
    "If the documentation does not cover a specific point, say so clearly. "
    "Always prefer showing actual commands over abstract descriptions."
)

# ─────────────────────────────────────────────────────────────────────────────
# Config file
# ─────────────────────────────────────────────────────────────────────────────


def load_config(path: Path) -> Dict:
    """Load a YAML config file and return it as a dict.

    Returns an empty dict if the file does not exist, is empty, or cannot be
    parsed.  Top-level keys hold shared settings; the optional ``ingest`` and
    ``query`` sub-dicts hold subcommand-specific overrides.

    Example config (``~/.config/docs-rag/config.yaml``)::

        db_path: /data/docs-rag/chroma
        embed_model: mxbai-embed-large
        llm_url: http://192.168.1.10:11434/v1
        collection: docs-pages

        ingest:
          man_dirs:
            - /usr/share/man
          doc_dirs:
            - /usr/share/doc
          info_dirs:
            - /usr/share/info
          sections: ["1", "8"]
          batch_size: 100

        query:
          chat_model: mistral
          top_k: 8
    """
    if not path.is_file():
        return {}
    try:
        import yaml

        with path.open() as fh:
            data = yaml.safe_load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# Embedding backends (imported from embed.py)
# ─────────────────────────────────────────────────────────────────────────────

from embed import (
    EmbeddingBackend,
    APIEmbeddingBackend,
    LocalEmbeddingBackend,
    TFIDFEmbeddingBackend,
    get_embedding_backend,
)


# ─────────────────────────────────────────────────────────────────────────────
# Document parsing
# ─────────────────────────────────────────────────────────────────────────────

# Strip ANSI colour codes and backspace-based bold/underline sequences
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_BS_RE = re.compile(r".\x08")  # any char followed by backspace


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape codes and groff backspace-bold artifacts from *text*."""
    text = _ANSI_RE.sub("", text)
    text = _BS_RE.sub("", text)
    return text


def render_man_page(path: Path) -> Optional[str]:
    """Render a man page file (.gz or plain troff) to plain ASCII text.

    Returns ``None`` if the file cannot be rendered.
    """
    try:
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as fh:
                raw = fh.read()
        else:
            raw = path.read_bytes()
    except OSError:
        return None

    # Prefer groff for accurate rendering (strips all troff markup)
    try:
        result = subprocess.run(
            ["groff", "-man", "-T", "ascii", "-"],
            input=raw,
            capture_output=True,
            timeout=30,
        )
        if result.returncode == 0:
            text = result.stdout.decode("utf-8", errors="replace")
            return _strip_ansi(text).strip() or None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # On macOS, `mandoc` is commonly available even when `groff` is not.
    try:
        result = subprocess.run(
            ["mandoc", "-T", "ascii", "-"],
            input=raw,
            capture_output=True,
            timeout=30,
        )
        if result.returncode == 0 and result.stdout:
            text = result.stdout.decode("utf-8", errors="replace")
            return _strip_ansi(text).strip() or None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Fallback: strip troff macros with a simple regex (less accurate but works
    # on systems where groff is unavailable)
    text = raw.decode("utf-8", errors="replace")
    # Remove troff macro lines (.TH, .SH, .PP, etc.)
    text = re.sub(r"^\.[A-Za-z]{1,6}.*$", "", text, flags=re.MULTILINE)
    # Remove inline font/size escapes like \fB, \fR, \s+1, etc.
    text = re.sub(r"\\[a-zA-Z](\[.*?\])?", " ", text)
    text = re.sub(r"\\[*\"nN&(]+", "", text)
    return _strip_ansi(text).strip() or None


# All-caps section headings produced by groff -T ascii
_SECTION_HEADING_RE = re.compile(r"^([A-Z][A-Z0-9 _/():-]+)\s*$", re.MULTILINE)


def split_man_sections(text: str) -> List[Tuple[str, str]]:
    """Split a rendered man page into ``(section_name, content)`` pairs.

    Section names are the all-caps headings such as NAME, SYNOPSIS,
    DESCRIPTION, OPTIONS, EXAMPLES, FILES, etc.  If no headings are
    detected the entire text is returned as a single "FULL" section.
    """
    matches = list(_SECTION_HEADING_RE.finditer(text))
    if not matches:
        return [("FULL", text.strip())]

    sections: List[Tuple[str, str]] = []
    for i, m in enumerate(matches):
        title = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        if content:
            sections.append((title, content))
    return sections


def chunk_text(
    text: str,
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """Split *text* into overlapping chunks of at most *size* characters."""
    if len(text) <= size:
        return [text]
    chunks: List[str] = []
    start = 0
    while start < len(text):
        chunk = text[start : start + size]
        chunks.append(chunk)
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def iter_man_pages(
    man_dirs: List[str],
    sections: Optional[List[str]] = None,
) -> Iterator[Tuple[Path, str, str]]:
    """Yield ``(path, page_name, section)`` for every man page under *man_dirs*.

    *sections* is an optional allowlist of man-page section numbers
    (e.g. ``["1", "8"]``).  When ``None`` all sections are included.
    """
    allowed = set(sections) if sections else None
    for man_dir in man_dirs:
        base = Path(man_dir)
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            name = path.name
            stem = name[:-3] if name.endswith(".gz") else name
            # man pages: <name>.<section>[ext]   e.g. find.1.gz, ls.1, groff.1.gz
            parts = stem.rsplit(".", 1)
            if len(parts) != 2:
                continue
            page_name, section = parts
            # Section field must start with a digit (1-9) or be "n" / "l"
            if not re.fullmatch(r"[0-9nl][a-z]*", section):
                continue
            sec_num = section[0]
            if allowed and sec_num not in allowed:
                continue
            yield path, page_name, section


def iter_doc_files(doc_dirs: List[str]) -> Iterator[Tuple[Path, str]]:
    """Yield ``(path, package_name)`` for indexable doc files under *doc_dirs*.

    Scans **all** regular files that are:

    * ≤ 256 KB
    * Not binary (no null bytes in the first 512 bytes)
    * Not matching the denylist patterns (changelog / copyright)
    """
    for doc_dir in doc_dirs:
        base = Path(doc_dir)
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if path.stat().st_size > 256 * 1024:
                continue
            if _DOC_IGNORE_RE.search(path.name):
                continue
            if _is_binary(path):
                continue
            pkg = path.relative_to(base).parts[0] if path.relative_to(base).parts else "unknown"
            yield path, pkg


# Denylist for /usr/share/doc file names (case-insensitive full-name match)
_DOC_IGNORE_RE = re.compile(r"changelog|copyright", re.IGNORECASE)


def _is_binary(path: Path, check_bytes: int = 512) -> bool:
    """Return True if *path* appears to be a binary file (contains null bytes)."""
    try:
        chunk = path.read_bytes()[:check_bytes]
        return b"\x00" in chunk
    except OSError:
        return True


# ─────────────────────────────────────────────────────────────────────────────
# Info-page helpers
# ─────────────────────────────────────────────────────────────────────────────

# Matches node-header lines produced by `makeinfo`/`info`:
#   File: coreutils.info,  Node: Top,  Next: Introduction,  Up: (dir)
_INFO_NODE_HEADER_RE = re.compile(
    r"^File:[ \t]+\S+,[ \t]+Node:.*$", re.MULTILINE | re.IGNORECASE
)
# Matches INFO-DIR boilerplate blocks
_INFO_DIR_BLOCK_RE = re.compile(
    r"START-INFO-DIR-ENTRY.*?END-INFO-DIR-ENTRY", re.DOTALL
)
# Matches the "Indirect:" table produced by `makeinfo` for large manuals
_INFO_INDIRECT_RE = re.compile(r"^Indirect:\n(?:[ \t]+\S+:[ \t]+\d+\n)+", re.MULTILINE)


def _strip_info_markup(text: str) -> str:
    """Strip GNU info format markup and return plain text."""
    # Remove form-feed (0x1f) record separators used as node delimiters
    text = text.replace("\x1f", "")
    # Remove INFO-DIR-ENTRY boilerplate
    text = _INFO_DIR_BLOCK_RE.sub("", text)
    # Remove Indirect: tables
    text = _INFO_INDIRECT_RE.sub("", text)
    # Remove node header lines
    text = _INFO_NODE_HEADER_RE.sub("", text)
    # Collapse runs of blank lines left behind
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def render_info_page(path: Path) -> Optional[str]:
    """Render a GNU info page file to plain text.

    First tries the ``info`` command (produces clean output); falls back to
    stripping info markup with regex.  Returns ``None`` if the file cannot be
    read or yields no meaningful content.
    """
    try:
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as fh:
                raw = fh.read()
        else:
            raw = path.read_bytes()
    except OSError:
        return None

    # Try the `info` command — it renders to clean plain text
    try:
        result = subprocess.run(
            ["info", "--subnodes", "--output=-", f"--file={path}"],
            capture_output=True,
            timeout=60,
        )
        if result.returncode == 0 and result.stdout:
            text = result.stdout.decode("utf-8", errors="replace")
            text = _strip_ansi(text).strip()
            return text or None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Fallback: strip raw info markup
    text = raw.decode("utf-8", errors="replace")
    return _strip_info_markup(text) or None


def iter_info_files(info_dirs: List[str]) -> Iterator[Tuple[Path, str]]:
    """Yield ``(path, page_name)`` for GNU info pages under *info_dirs*.

    Handles ``.info`` and ``.info.gz`` files.  Skips the ``dir`` index and
    multi-part sub-files (e.g. ``find.info-1.gz``).
    """
    for info_dir in info_dirs:
        base = Path(info_dir)
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            name = path.name
            # Skip the info directory index
            if name in {"dir", "dir.old"}:
                continue
            stem = name[:-3] if name.endswith(".gz") else name
            # Only index primary .info files, not sub-files (.info-1, .info-2, …)
            if not stem.endswith(".info"):
                continue
            page_name = stem[:-5]  # strip ".info"
            yield path, page_name


# ─────────────────────────────────────────────────────────────────────────────
# ChromaDB helpers
# ─────────────────────────────────────────────────────────────────────────────


def _require_chromadb():
    """Import chromadb or raise a helpful SystemExit."""
    try:
        import chromadb  # noqa: F401
        return chromadb
    except ImportError:
        raise SystemExit(
            "ERROR: chromadb is not installed.\n"
            "  Install it with:  pip install chromadb"
        )


def get_chroma_client(db_path: Path):
    """Return a persistent ChromaDB client rooted at *db_path*."""
    chromadb = _require_chromadb()
    db_path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(db_path))


def get_or_create_collection(client, collection: str):
    """Get or create a ChromaDB collection using cosine distance."""
    return client.get_or_create_collection(
        name=collection,
        metadata={"hnsw:space": "cosine"},
    )


# ─────────────────────────────────────────────────────────────────────────────
# ingest command
# ─────────────────────────────────────────────────────────────────────────────


def _flush_batch(
    coll,
    ids: List[str],
    docs: List[str],
    metas: List[dict],
    embeds: List[List[float]],
) -> None:
    """Write a batch to ChromaDB and clear the lists in-place."""
    if ids:
        coll.add(ids=ids, documents=docs, metadatas=metas, embeddings=embeds)
        ids.clear()
        docs.clear()
        metas.clear()
        embeds.clear()


def cmd_ingest(args) -> None:
    """Index man pages, doc files, and info pages into ChromaDB."""
    db_path = Path(args.db_path)
    man_dirs: List[str] = args.man_dirs or DEFAULT_MAN_DIRS
    doc_dirs: List[str] = args.doc_dirs or []
    info_dirs: List[str] = args.info_dirs or []
    sections: Optional[List[str]] = args.sections or None
    embed_backend: str = args.embed_backend
    embed_model: str = args.embed_model
    llm_url: str = args.llm_url.rstrip("/")
    collection_name: str = args.collection
    batch_size: int = args.batch_size
    workers: int = args.workers
    verbose: bool = args.verbose

    embed = get_embedding_backend(embed_backend, embed_model, llm_url)

    print(f"[ingest] DB path       : {db_path}", file=sys.stderr)
    print(f"[ingest] Embed backend: {embed_backend}", file=sys.stderr)
    print(f"[ingest] Embed model   : {embed_model}", file=sys.stderr)
    print(f"[ingest] Man dirs      : {man_dirs}", file=sys.stderr)
    if doc_dirs:
        print(f"[ingest] Doc dirs     : {doc_dirs}", file=sys.stderr)
    if info_dirs:
        print(f"[ingest] Info dirs    : {info_dirs}", file=sys.stderr)
    if sections:
        print(f"[ingest] Sections     : {sections}", file=sys.stderr)
    print(f"[ingest] Embed model  : {embed_model}", file=sys.stderr)
    print(f"[ingest] LLM URL     : {llm_url}", file=sys.stderr)
    print(f"[ingest] Workers     : {workers}", file=sys.stderr)

    client = get_chroma_client(db_path)
    coll = get_or_create_collection(client, collection_name)

    existing_ids: set = set(coll.get(include=[])["ids"])
    print(f"[ingest] Existing docs: {len(existing_ids)}", file=sys.stderr)

    pages = list(iter_man_pages(man_dirs, sections))
    print(f"[ingest] Found {len(pages)} man page files", file=sys.stderr)

    ids_b: List[str] = []
    docs_b: List[str] = []
    metas_b: List[dict] = []
    embeds_b: List[List[float]] = []

    pending_ids: List[str] = []
    pending_docs: List[str] = []
    pending_metas: List[dict] = []

    def flush_pending():
        nonlocal ids_b, docs_b, metas_b, embeds_b, pending_ids, pending_docs, pending_metas, errors
        if not pending_ids:
            return
        embeddings = embed.embed_batch(pending_docs, workers=workers)
        for i, emb in enumerate(embeddings):
            if emb is None:
                errors += 1
                continue
            ids_b.append(pending_ids[i])
            docs_b.append(pending_docs[i])
            metas_b.append(pending_metas[i])
            embeds_b.append(emb)
        pending_ids.clear()
        pending_docs.clear()
        pending_metas.clear()
        if len(ids_b) >= batch_size:
            _flush_batch(coll, ids_b, docs_b, metas_b, embeds_b)

    processed = skipped = errors = 0

    # ── Man pages ────────────────────────────────────────────────────────────
    for idx, (path, page_name, section) in enumerate(pages):
        if verbose:
            print(f"[ingest] {idx + 1}/{len(pages)} {path}", file=sys.stderr)
        elif (idx + 1) % 200 == 0:
            print(
                f"[ingest] Progress: {idx + 1}/{len(pages)}"
                f"  (processed={processed}, skipped={skipped}, errors={errors})",
                file=sys.stderr,
            )

        text = render_man_page(path)
        if not text or len(text) < 10:
            skipped += 1
            continue

        sections_parsed = split_man_sections(text)
        for sec_name, sec_content in sections_parsed:
            for ci, chunk in enumerate(chunk_text(sec_content)):
                chunk = chunk.strip()
                if len(chunk) < 20:
                    continue
                doc_id = f"man:{page_name}.{section}/{sec_name}/{ci}"
                if doc_id in existing_ids and not args.force:
                    continue
                if doc_id in ids_b or doc_id in pending_ids:
                    continue
                pending_ids.append(doc_id)
                pending_docs.append(chunk)
                pending_metas.append(
                    {
                        "source": "man",
                        "page": page_name,
                        "section": section,
                        "section_name": sec_name,
                        "path": str(path),
                    }
                )
                processed += 1
                if len(pending_ids) >= batch_size:
                    flush_pending()

    flush_pending()
    _flush_batch(coll, ids_b, docs_b, metas_b, embeds_b)

    ids_b.clear()
    docs_b.clear()
    metas_b.clear()
    embeds_b.clear()
    pending_ids.clear()
    pending_docs.clear()
    pending_metas.clear()

    # ── Extra doc files (/usr/share/doc) ─────────────────────────────────────
    if doc_dirs:
        doc_files = list(iter_doc_files(doc_dirs))
        print(f"[ingest] Found {len(doc_files)} doc files", file=sys.stderr)
        for idx, (path, pkg) in enumerate(doc_files):
            if verbose:
                print(f"[ingest] doc {idx + 1}/{len(doc_files)} {path}", file=sys.stderr)
            try:
                text = path.read_text(errors="replace")
            except OSError:
                skipped += 1
                continue
            for ci, chunk in enumerate(chunk_text(text)):
                chunk = chunk.strip()
                if len(chunk) < 20:
                    continue
                doc_id = f"doc:{pkg}/{path.name}/{ci}"
                if doc_id in existing_ids and not args.force:
                    continue
                if doc_id in ids_b or doc_id in pending_ids:
                    continue
                pending_ids.append(doc_id)
                pending_docs.append(chunk)
                pending_metas.append(
                    {
                        "source": "doc",
                        "page": pkg,
                        "section": "",
                        "section_name": path.name,
                        "path": str(path),
                    }
                )
                processed += 1
                if len(pending_ids) >= batch_size:
                    flush_pending()

        flush_pending()
        _flush_batch(coll, ids_b, docs_b, metas_b, embeds_b)

        ids_b.clear()
        docs_b.clear()
        metas_b.clear()
        embeds_b.clear()
        pending_ids.clear()
        pending_docs.clear()
        pending_metas.clear()

    # ── Info pages (/usr/share/info) ─────────────────────────────────────────
    if info_dirs:
        info_files = list(iter_info_files(info_dirs))
        print(f"[ingest] Found {len(info_files)} info page files", file=sys.stderr)
        for idx, (path, page_name) in enumerate(info_files):
            if verbose:
                print(f"[ingest] info {idx + 1}/{len(info_files)} {path}", file=sys.stderr)
            text = render_info_page(path)
            if not text or len(text) < 10:
                skipped += 1
                continue
            for ci, chunk in enumerate(chunk_text(text)):
                chunk = chunk.strip()
                if len(chunk) < 20:
                    continue
                doc_id = f"info:{page_name}/{ci}"
                if doc_id in existing_ids and not args.force:
                    continue
                if doc_id in ids_b or doc_id in pending_ids:
                    continue
                pending_ids.append(doc_id)
                pending_docs.append(chunk)
                pending_metas.append(
                    {
                        "source": "info",
                        "page": page_name,
                        "section": "",
                        "section_name": page_name,
                        "path": str(path),
                    }
                )
                processed += 1
                if len(pending_ids) >= batch_size:
                    flush_pending()

        flush_pending()
        _flush_batch(coll, ids_b, docs_b, metas_b, embeds_b)

    print(
        f"\n[ingest] Done.  processed={processed}  skipped={skipped}  errors={errors}",
        file=sys.stderr,
    )


# ─────────────────────────────────────────────────────────────────────────────
# query command
# ─────────────────────────────────────────────────────────────────────────────


def build_rag_prompt(question: str, chunks: List[Dict]) -> str:
    """Build a RAG prompt from *question* and retrieved *chunks*.

    Each chunk dict must have keys ``"document"`` and ``"metadata"``.
    """
    context_parts: List[str] = []
    total_chars = 0
    for c in chunks:
        doc = c["document"]
        meta = c["metadata"]
        source = meta.get("source", "man")
        if source == "man":
            header = f"[man {meta.get('page', '?')}({meta.get('section', '?')}) – {meta.get('section_name', '?')}]"
        elif source == "info":
            header = f"[info {meta.get('page', '?')}]"
        else:
            header = f"[doc {meta.get('page', '?')} / {meta.get('section_name', '?')}]"
        entry = f"{header}\n{doc}"
        if total_chars + len(entry) > MAX_CONTEXT_CHARS:
            break
        context_parts.append(entry)
        total_chars += len(entry)

    context = "\n\n---\n\n".join(context_parts) if context_parts else "(no relevant documentation found)"
    return (
        f"Documentation excerpts:\n\n{context}\n\n"
        f"---\n\nQuestion: {question}\n\nAnswer:"
    )


def cmd_query(args) -> None:
    """Query the indexed man pages using a local LLM."""
    db_path = Path(args.db_path)
    embed_backend: str = args.embed_backend
    embed_model: str = args.embed_model
    chat_model: str = args.chat_model
    llm_url: str = args.llm_url.rstrip("/")
    collection_name: str = args.collection
    quality: str = args.quality
    top_k: int = args.top_k
    verbose: bool = args.verbose
    show_sources: bool = args.show_sources
    json_output: bool = args.json
    use_llm: bool = args.llm

    embed = get_embedding_backend(embed_backend, embed_model, llm_url)

    quality_presets = {
        "fast": 2,
        "balanced": 4,
        "best": 8,
    }
    if top_k is None:
        top_k = quality_presets.get(quality, 4)

    client = get_chroma_client(db_path)
    try:
        coll = client.get_collection(name=collection_name)
    except Exception:
        raise SystemExit(
            f"ERROR: Collection '{collection_name}' not found in {db_path}.\n"
            "  Run 'docs-rag.py ingest' first."
        )

    def answer(question: str) -> None:
        if verbose:
            print("[query] Embedding question …", file=sys.stderr)
        q_embed = embed.embed(question)

        if verbose:
            print(f"[query] Searching vector DB (top-{top_k}) …", file=sys.stderr)
        results = coll.query(
            query_embeddings=[q_embed],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        chunks: List[Dict] = [
            {"document": doc, "metadata": meta, "distance": dist}
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]

        seen_sources: set = set()
        unique_chunks: List[Dict] = []
        for c in chunks:
            src_key = (c["metadata"].get("page"), c["metadata"].get("section_name"))
            if src_key in seen_sources:
                continue
            seen_sources.add(src_key)
            unique_chunks.append(c)
        chunks = unique_chunks

        if show_sources or verbose:
            print("\nSources:", file=sys.stderr)
            for c in chunks:
                meta = c["metadata"]
                dist = c["distance"]
                src = meta.get("source", "man")
                if src == "man":
                    label = f"  man {meta.get('page')}({meta.get('section')}) – {meta.get('section_name')}"
                elif src == "info":
                    label = f"  info {meta.get('page')}"
                else:
                    label = f"  doc {meta.get('page')} / {meta.get('section_name')}"
                print(f"  [{dist:.3f}] {label}", file=sys.stderr)
            print(file=sys.stderr)

        if json_output:
            if use_llm:
                prompt = build_rag_prompt(question, chunks)
                if verbose:
                    print(f"[query] Generating answer with {chat_model} …", file=sys.stderr)
                answer_text = llm_generate(prompt, chat_model, llm_url, system=SYSTEM_PROMPT)
                output = {
                    "question": question,
                    "answer": answer_text,
                    "sources": [
                        {
                            "document": c["document"],
                            "metadata": c["metadata"],
                            "distance": c["distance"],
                        }
                        for c in chunks
                    ],
                }
            else:
                output = {
                    "question": question,
                    "chunks": [
                        {
                            "document": c["document"],
                            "metadata": c["metadata"],
                            "distance": c["distance"],
                        }
                        for c in chunks
                    ],
                }
            print(json.dumps(output))
        elif use_llm:
            prompt = build_rag_prompt(question, chunks)
            if verbose:
                print(f"[query] Generating answer with {chat_model} …", file=sys.stderr)
            answer_text = llm_generate(prompt, chat_model, llm_url, system=SYSTEM_PROMPT)
            print(answer_text)
        else:
            for c in chunks:
                meta = c["metadata"]
                dist = c["distance"]
                src = meta.get("source", "man")
                if src == "man":
                    label = f"man {meta.get('page')}({meta.get('section')}) – {meta.get('section_name')}"
                elif src == "info":
                    label = f"info {meta.get('page')}"
                else:
                    label = f"doc {meta.get('page')} / {meta.get('section_name')}"
                print(f"[{dist:.3f}] {label}", file=sys.stderr)
                print(c["document"])
                print()

    if args.question:
        answer(" ".join(args.question))
    elif args.interactive:
        print(f"{APP_DISPLAY_NAME} – type your question, or 'exit' / Ctrl-D to quit.\n")
        while True:
            try:
                question = input("Question: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if question.lower() in {"exit", "quit", "q"}:
                break
            if question:
                answer(question)
    else:
        raise SystemExit(
            "ERROR: Provide a question (positional args) or use --interactive."
        )


def cmd_server(args) -> None:
    """Run an HTTP server exposing RAG tools for other agents."""
    db_path = Path(args.db_path)
    embed_backend: str = args.embed_backend
    embed_model: str = args.embed_model
    llm_url: str = args.llm_url.rstrip("/")
    collection_name: str = args.collection
    host: str = args.host
    port: int = args.port
    top_k: int = args.top_k

    embed = get_embedding_backend(embed_backend, embed_model, llm_url)

    try:
        from http.server import HTTPServer, BaseHTTPRequestHandler
    except ImportError:
        raise SystemExit("ERROR: http.server module not available")

    client = get_chroma_client(db_path)
    try:
        coll = client.get_collection(name=collection_name)
    except Exception:
        raise SystemExit(
            f"ERROR: Collection '{collection_name}' not found in {db_path}.\n"
            "  Run 'docs-rag.py ingest' first."
        )

    def query_rag(question: str, n: int = top_k) -> Dict:
        q_embed = embed.embed(question)
        results = coll.query(
            query_embeddings=[q_embed],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )

        chunks = [
            {"document": doc, "metadata": meta, "distance": dist}
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]

        seen_sources: set = set()
        unique_chunks: List[Dict] = []
        for c in chunks:
            src_key = (c["metadata"].get("page"), c["metadata"].get("section_name"))
            if src_key in seen_sources:
                continue
            seen_sources.add(src_key)
            unique_chunks.append(c)

        return {"chunks": unique_chunks, "question": question}

    class RAGHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            if self.path != "/query":
                self.send_error(404, "Not Found")
                return

            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)

            try:
                request = json.loads(body)
            except json.JSONDecodeError:
                self.send_error(400, "Invalid JSON")
                return

            question = request.get("question", "")
            if not question:
                self.send_error(400, "Missing question")
                return

            n = request.get("n", top_k)
            result = query_rag(question, n)

            response = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"OK")
            elif self.path == "/tools":
                response = json.dumps([
                    {
                        "name": "query",
                        "description": "Query the documentation RAG system",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "question": {"type": "string"},
                                "n": {"type": "integer", "description": "number of results"},
                            },
                            "required": ["question"],
                        },
                    }
                ]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(response)
            else:
                self.send_error(404, "Not Found")

    addr = (host, port)
    server = HTTPServer(addr, RAGHandler)
    print(f"[server] RAG server running on http://{host}:{port}", file=sys.stderr)
    print(f"[server] Endpoints:", file=sys.stderr)
    print(f"[server]   GET  /health   - health check", file=sys.stderr)
    print(f"[server]   GET  /tools     - list available tools", file=sys.stderr)
    print(f"[server]   POST /query    - query RAG (JSON body: {{question: str, n: int}})", file=sys.stderr)
    server.serve_forever()


def cmd_mcp(args) -> None:
    """Run the MCP server with stdio transport."""
    if not MCP_AVAILABLE:
        raise SystemExit(
            "ERROR: MCP SDK is not installed.\n"
            "  Install it with:  pip install mcp"
        )

    db_path = Path(args.db_path)
    embed_backend: str = args.embed_backend
    embed_model: str = args.embed_model
    llm_url: str = args.llm_url.rstrip("/")
    collection_name: str = args.collection
    top_k: int = args.top_k
    chunk_threshold: float = args.chunk_threshold

    embed = get_embedding_backend(embed_backend, embed_model, llm_url)

    client = get_chroma_client(db_path)
    try:
        coll = client.get_collection(name=collection_name)
    except Exception:
        raise SystemExit(
            f"ERROR: Collection '{collection_name}' not found in {db_path}.\n"
            "  Run 'docs-rag.py ingest' first."
        )

    @_mcp.tool()
    async def query_docs(question: str, n: int = top_k) -> str:
        """Query the documentation RAG system.

        Args:
            question: The question to ask about system documentation
            n: Number of documentation chunks to retrieve (default: 4)

        Returns:
            JSON string with documentation chunks and sources
        """
        q_embed = embed.embed(question)
        results = coll.query(
            query_embeddings=[q_embed],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )

        chunks = [
            {
                "document": doc,
                "metadata": meta,
                "distance": dist,
            }
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]

        seen_sources: set = set()
        unique_chunks: List[Dict] = []
        for c in chunks:
            src_key = (c["metadata"].get("page"), c["metadata"].get("section_name"))
            if src_key in seen_sources:
                continue
            seen_sources.add(src_key)
            unique_chunks.append(c)

        return json.dumps({"chunks": unique_chunks, "question": question})

    _mcp.run(transport="stdio")


# ─────────────────────────────────────────────────────────────────────────────
# CLI parser
# ─────────────────────────────────────────────────────────────────────────────


def _shared_parser(cfg: Optional[Dict] = None) -> argparse.ArgumentParser:
    """Return an ArgumentParser with flags shared by both subcommands."""
    cfg = cfg or {}
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument(
        "--db-path",
        default=cfg.get("db_path", str(DEFAULT_DB_PATH)),
        metavar="DIR",
        help=f"ChromaDB directory (default: {DEFAULT_DB_PATH})",
    )
    p.add_argument(
        "--embed-backend",
        choices=["api", "local", "fastembed"],
        default="api",
        help="Embedding backend: api (HTTP), local (sentence-transformers), fastembed (lightweight)",
    )
    p.add_argument(
        "--embed-model",
        default=cfg.get("embed_model", DEFAULT_EMBED_MODEL),
        metavar="MODEL",
        help=f"Embedding model (default: {DEFAULT_EMBED_MODEL}, use sentence-transformers/* for --embed-backend local)",
    )
    p.add_argument(
        "--llm-url",
        default=cfg.get("llm_url", DEFAULT_LLM_URL),
        metavar="URL",
        help=f"LLM API base URL (default: {DEFAULT_LLM_URL})",
    )
    p.add_argument(
        "--collection",
        default=cfg.get("collection", DEFAULT_COLLECTION),
        metavar="NAME",
        help=f"ChromaDB collection name (default: {DEFAULT_COLLECTION})",
    )
    p.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    return p


def make_parser(config: Optional[Dict] = None) -> argparse.ArgumentParser:
    """Build and return the top-level argument parser."""
    cfg = config or {}
    ingest_cfg: Dict = cfg.get("ingest", {}) if isinstance(cfg.get("ingest"), dict) else {}
    query_cfg: Dict = cfg.get("query", {}) if isinstance(cfg.get("query"), dict) else {}

    parser = argparse.ArgumentParser(
        prog="docs_rag.py",
        description="RAG agent for local man/info/doc documentation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        metavar="FILE",
        help=f"YAML config file (default: {DEFAULT_CONFIG_PATH})",
    )
    shared = _shared_parser(cfg)
    subs = parser.add_subparsers(dest="command", required=True)

    # ── ingest ───────────────────────────────────────────────────────────────
    ingest_p = subs.add_parser(
        "ingest",
        parents=[shared],
        help="Index man pages, doc files, and info pages into the vector store",
        description="Parse, chunk, embed, and index documentation into ChromaDB.",
    )
    ingest_p.add_argument(
        "--man-dirs",
        nargs="+",
        default=ingest_cfg.get("man_dirs") or None,
        metavar="DIR",
        help=f"Man page directories to scan (default: {DEFAULT_MAN_DIRS})",
    )
    ingest_p.add_argument(
        "--doc-dirs",
        nargs="+",
        default=ingest_cfg.get("doc_dirs", DEFAULT_DOC_DIRS),
        metavar="DIR",
        help=(
            "Doc directories to index (default: %(default)s). "
            "Files matching changelog or copyright patterns are ignored."
        ),
    )
    ingest_p.add_argument(
        "--info-dirs",
        nargs="+",
        default=ingest_cfg.get("info_dirs", DEFAULT_INFO_DIRS),
        metavar="DIR",
        help=f"GNU info page directories to index (default: {DEFAULT_INFO_DIRS})",
    )
    ingest_p.add_argument(
        "--sections",
        nargs="+",
        default=ingest_cfg.get("sections") or None,
        metavar="N",
        help=(
            "Man-page sections to include, e.g. --sections 1 8 "
            "(default: all sections)"
        ),
    )
    ingest_p.add_argument(
        "--force",
        action="store_true",
        help="Re-embed and overwrite already-indexed entries",
    )
    ingest_p.add_argument(
        "--batch-size",
        type=int,
        default=ingest_cfg.get("batch_size", 50),
        metavar="N",
        help="ChromaDB write batch size (default: 50)",
    )
    ingest_p.add_argument(
        "--workers",
        type=int,
        default=ingest_cfg.get("workers", 4),
        metavar="N",
        help="Number of parallel embedding workers (default: 4)",
    )
    ingest_p.set_defaults(func=cmd_ingest)

    # ── query ────────────────────────────────────────────────────────────────
    query_p = subs.add_parser(
        "query",
        parents=[shared],
        help="Ask a question about system tools",
        description="Retrieve relevant documentation excerpts and answer with a local LLM.",
    )
    query_p.add_argument(
        "question",
        nargs="*",
        help="Question to ask (all remaining arguments are joined into one question)",
    )
    query_p.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Start an interactive question-answer session",
    )
    query_p.add_argument(
        "--quality",
        choices=["fast", "balanced", "best"],
        default="balanced",
        help="Query quality preset: fast (low RAM, 2 chunks), balanced (default, 4 chunks), best (more RAM, 8 chunks)",
    )
    query_p.add_argument(
        "--top-k",
        type=int,
        default=query_cfg.get("top_k", None),
        metavar="N",
        help=f"Number of context chunks to retrieve (default: based on --quality)",
    )
    query_p.add_argument(
        "--chat-model",
        default=query_cfg.get("chat_model", DEFAULT_CHAT_MODEL),
        metavar="MODEL",
        help=f"Chat/completion model (default: {DEFAULT_CHAT_MODEL})",
    )
    query_p.add_argument(
        "--show-sources",
        action="store_true",
        help="Print the retrieved source chunks used to build the answer",
    )
    query_p.add_argument(
        "--json",
        action="store_true",
        help="Output as JSON for consumption by other tools",
    )
    query_p.add_argument(
        "--llm",
        action="store_true",
        help="Enable LLM query (off by default; explicitly enable to get AI answer)",
    )
    query_p.set_defaults(func=cmd_query)

    server_p = subs.add_parser(
        "server",
        parents=[shared],
        help="Run an HTTP server exposing RAG tools for other agents",
        description="Start an HTTP server that exposes /query and /health endpoints.",
    )
    server_p.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind to (default: 127.0.0.1)",
    )
    server_p.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port to bind to (default: 8080)",
    )
    server_p.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Default number of chunks to retrieve (default: 4)",
    )
    server_p.set_defaults(func=cmd_server)

    # ── mcp (MCP stdio server) ─────────────────────────────────────────────
    mcp_p = subs.add_parser(
        "mcp",
        parents=[shared],
        help="Run MCP stdio server for local agents",
        description="Run the Model Context Protocol server with stdio transport.",
    )
    mcp_p.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Default number of chunks to retrieve (default: 4)",
    )
    mcp_p.add_argument(
        "--chunk-threshold",
        type=float,
        default=0.5,
        help="Chunk distance threshold for filtering (default: 0.5)",
    )
    mcp_p.set_defaults(func=cmd_mcp)

    return parser


def main() -> None:
    # Pre-parse to find --config before building the full parser with defaults
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    pre_args, _ = pre.parse_known_args()

    config = load_config(Path(pre_args.config))
    parser = make_parser(config=config)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
