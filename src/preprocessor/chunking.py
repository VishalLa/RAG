#!/usr/bin/env python3
"""Chunk extraction logic for PDF-derived JSON documents.

This script follows the structure produced by the extractor in
``data_extractor.py`` and converts each section into
embedding-ready chunks using these rules:

- one paragraph is the base unit
- small paragraphs (< 64 tokens) are merged with neighbors
- large paragraphs (> 256 tokens) are split with a 20-token overlap
- section titles are prepended as context, not emitted as separate chunks
- tables remain standalone chunks serialized as key:value pairs
- code blocks are split by function boundaries

The target embedding model is sentence-transformers/all-MiniLM-L6-v2,
which produces 384-d vectors and accepts roughly 256 tokens at a time.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence

from ..config import Config


def token_count(text: str) -> int:
    """Estimate token count using a whitespace-based approximation.

    This is intentionally lightweight and dependency-free: the chunker uses
    it to decide when a paragraph is too short to embed alone and when a
    paragraph is too long for the model's effective context window. The goal is
    to keep the logic robust without requiring a tokenizer import at runtime.

    Args:
        text: Candidate text to score.

    Returns:
        int: Approximate number of whitespace-delimited tokens.
    """
    return len(re.findall(r"\S+", text or ""))


def clean_text(value: Any) -> str:
    """Normalize extracted text before chunking.

    The PDF extractor emits text with inconsistent spacing, escaped newlines,
    and occasional zero-width noise. This helper standardizes that content so
    later chunking and token analysis behave predictably.

    Args:
        value: Raw text-like object from the document JSON.

    Returns:
        str: Normalized text with repeated whitespace collapsed and surrounding
            spaces removed.
    """
    if value is None:
        return ""

    text = str(value).replace("\r", "\n")
    text = re.sub(r"\n\s*\n+", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def choose_section_title(
    doc_title: str,
    section_title: str
) -> str:
    """Build a compact section path used as embedding context.

    The section title is intentionally prepended to each chunk rather than
    treated as a standalone chunk. This keeps the retrieval signal focused on
    the actual content while still preserving topical context.

    Args:
        doc_title: Title of the document being indexed.
        section_title: Heading extracted for the current section.

    Returns:
        str: A readable title hierarchy such as "Paper > Related Works".
    """
    if doc_title and section_title:
        return f"{doc_title} > {section_title}"
    return section_title or doc_title or "Document"


def with_section_context(
    doc_title: str,
    section_title: str,
    chunk_text: str
) -> str:
    """Prepend the document/section heading to a chunk before embedding.

    This avoids a separate late-chunking stage while still injecting useful
    topical context into the embedding model. The resulting strings look like:
    "[Document > Section]\n<chunk content>".

    Args:
        doc_title: Document title from the extractor.
        section_title: Section heading from the current content block.
        chunk_text: Text content of the candidate chunk.

    Returns:
        str: Section-aware text ready for embedding.
    """
    title = choose_section_title(
        doc_title=doc_title,
        section_title=section_title
    )
    return f"[{title}]\n{chunk_text.strip()}".strip()


def merge_small_paragraphs(
    paragraphs: Sequence[str],
    threshold: int
) -> List[str]:
    """Merge undersized paragraphs with their adjacent neighbor.

    Some extracted paragraphs are essentially labels such as "goal",
    "clauses", or a short heading fragment. Those are poor retrieval units on
    their own and should be folded into neighboring prose rather than embedded
    as a standalone chunk.

    Args:
        paragraphs: Paragraph strings in original section order.
        threshold: Maximum token count for a paragraph that should be merged.

    Returns:
        List[str]: Paragraphs after upward-merging short fragments.
    """
    if not paragraphs:
        return []

    cleaned = [clean_text(p) for p in paragraphs if clean_text(p)]
    if not cleaned:
        return []

    merged: List[str] = []
    i = 0
    while i < len(cleaned):
        current = cleaned[i]
        while token_count(current) < threshold and i + 1 < len(cleaned):
            i += 1
            current = f"{current}\n{cleaned[i]}"
        merged.append(current)
        i += 1

    if len(merged) >= 2 and token_count(merged[-1]) < threshold:
        tail = merged.pop()
        merged[-1] = f"{merged[-1]}\n{tail}"

    return merged


def split_into_sentences(text: str) -> List[str]:
    """Split prose into sentence-like units for downstream analysis.

    This helper is used primarily for any future sentence-aware splitting or
    debugging, and it preserves line breaks when a paragraph contains code-like
    or list-style content.

    Args:
        text: Input paragraph or section text.

    Returns:
        List[str]: Sentence fragments in sequence order.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []

    parts = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    return [part.strip() for part in parts if part.strip()]


def split_text_with_overlap(
    text: str,
    max_token: int,
    overlap: int
) -> List[str]:
    """Split oversized text into multiple chunks with a small token overlap.

    This protects long paragraphs from exceeding the model's effective input
    size, while keeping neighboring chunks adjacent enough to preserve context.
    For the current embedding stack, the operational limit is 256 tokens and the
    default overlap is 20 tokens.

    Args:
        text: Paragraph or generated block to split.
        max_token: Maximum tokens allowed per chunk.
        overlap: Number of tokens reused between adjacent chunk windows.

    Returns:
        List[str]: Text chunks in original reading order.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []

    tokens = re.findall(r"\S+", cleaned)
    if len(tokens) <= max_token:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + max_token, len(tokens))
        piece = " ".join(tokens[start:end]).strip()
        if piece:
            chunks.append(piece)
        if end == len(tokens):
            break
        start = max(start + max_token - overlap, start + 1)

    return chunks


def split_python_functions(text: str) -> List[str]:
    """Split Python-like code by function definition blocks.

    This targets document sections containing executable code or class-like
    snippets, where chunking at the function level is more informative than
    slicing on arbitrary token windows.

    Args:
        text: Raw code block text.

    Returns:
        List[str]: Function-level code chunks.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return [cleaned]

    matches = list(re.finditer(
        r"(?ms)^\s*def\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s*:\s*(?:\n|\r\n)"
        r".*?(?=^\s*def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(|\Z)",
        cleaned,
    ))
    if not matches:
        return [cleaned]

    blocks: List[str] = []
    for match in matches:
        block = match.group(0).strip()
        if block:
            blocks.append(block)

    return blocks if blocks else [cleaned]


def split_c_like_functions(text: str) -> List[str]:
    """Split code blocks by brace-delimited functions in C/Java-style syntax.

    This is a heuristic splitter used for language families that declare a
    function signature, open a block with "{", and close with "}". It keeps
    each function self-contained rather than pushing a large method body into a
    generic token-window chunk.

    Args:
        text: Raw C/Java-like code snippet.

    Returns:
        List[str]: Function-scoped code chunks.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []

    pattern = re.compile(
        r"(?ms)([A-Za-z_][A-Za-z0-9_\s\*<>]*\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s*\{)"
    )
    matches = list(pattern.finditer(cleaned))
    if not matches:
        return [cleaned]

    blocks: List[str] = []
    for i, match in enumerate(matches):
        start = match.start()
        brace_index = cleaned.find("{", match.start())
        if brace_index == -1:
            continue

        depth = 0
        j = brace_index
        while j < len(cleaned):
            ch = cleaned[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = j + 1
                    block = cleaned[start:end].strip()
                    if block:
                        blocks.append(block)
                    break
            j += 1

        if i == len(matches) - 1 and not blocks:
            blocks.append(cleaned)

    return blocks if blocks else [cleaned]


def look_like_code(text: str) -> bool:
    """Detect whether a paragraph contains code-like syntax.

    A paragraph with multiple code markers such as "if (", "def ", or "{" is
    usually more readable and retrievable at function-level granularity than as
    plain prose. This is used to route such blocks into the code-aware splitter.

    Args:
        text: Candidate paragraph or snippet.

    Returns:
        bool: True when the text appears to be code or a code-heavy listing.
    """
    markers = [
        "def ",
        "class ",
        "public ",
        "private ",
        "static ",
        "if (",
        "for (",
        "while (",
        "return ",
        "=>",
        "{",
        "}",
        "&&",
        "||",
        "::",
        ":-",
    ]

    lower = text.lower()
    hits = sum(1 for marker in markers if marker in lower)
    return hits >= 2


def split_function_chunks(text: str) -> List[str]:
    """Choose the correct function-level split strategy for a code block.

    Args:
        text: Code-like paragraph produced by the extractor.

    Returns:
        List[str]: Chunks split either by Python def blocks or brace-delimited
            functions depending on the syntax detected.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []

    if re.search(r"(?m)^\s*def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", cleaned):
        return split_python_functions(cleaned)

    if "{" in cleaned or re.search(r"[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s*\{", cleaned):
        return split_c_like_functions(cleaned)

    return [cleaned]


def serialize_table(table: Any) -> str:
    """Convert table payloads into readable text for embedding.

    Tables are preserved as standalone chunks rather than merged with nearby
    paragraphs. The serialized result favors a compact "key: value" shape that
    still remains human-readable and recoverable in downstream retrieval.

    Args:
        table: Table payload as a dict/list/row structure from the extractor.

    Returns:
        str: Human-readable table text suitable for embedding.
    """
    if not table:
        return ""

    if isinstance(table, dict):
        lines = [f"{key}: {value}" for key, value in table.items()]
        return "\n".join(lines)

    rows: List[str] = []
    if isinstance(table, list):
        for row in table:
            if isinstance(row, dict):
                items = [f"{k}: {v}" for k, v in row.items()]
                rows.append("; ".join(items))
            elif isinstance(row, (list, tuple)):
                clean = [clean_text(item) for item in row if clean_text(item)]
                if len(clean) == 2:
                    rows.append(f"{clean[0]}: {clean[1]}")
                elif clean:
                    rows.append(" | ".join(clean))
            else:
                txt = clean_text(row)
                if txt:
                    rows.append(txt)

    return "\n".join(rows).strip()


def chunk_paragraph_text(
    config: Config,
    doc_title: str,
    section_title: str,
    paragraph: str,
    page: int | None = None,
) -> List[Dict[str, Any]]:
    """Produce embedding-ready chunks from a single paragraph.

    The routine applies the project's chunking policy in order:
    1) detect code-heavy paragraphs and split by function boundary when needed,
    2) otherwise keep prose as a single candidate,
    3) enforce the embedding token budget with overlap if the chunk is too long.

    Args:
        config: Runtime configuration containing model, dimensions, and chunking
            thresholds.
        doc_title: Document-level title used for context prefixing.
        section_title: Section heading to prefix on the output chunk.
        paragraph: Raw paragraph body from the extractor.
        page: Page number used in metadata.

    Returns:
        List[Dict[str, Any]]: Final chunk payloads with metadata and text.
    """
    clean_paragraph = clean_text(paragraph)
    if not clean_paragraph:
        return []

    if look_like_code(clean_paragraph):
        candidates = split_function_chunks(clean_paragraph)
    else:
        candidates = [clean_paragraph]

    chunks: List[Dict[str, Any]] = []
    for candidate in candidates:
        candidate = clean_text(candidate)
        if not candidate:
            continue

        if look_like_code(candidate) and token_count(candidate) <= config.EMBEDDING_MAX_TOKENS:
            chunk_text = with_section_context(
                doc_title=doc_title,
                section_title=section_title,
                chunk_text=candidate
            )
            chunks.append(
                {
                    "text": chunk_text,
                    "chunk_type": "paragraph",
                    "section_title": section_title,
                    "page": page,
                    "embedding_model": config.EMBEDDING_MODEL,
                    "embedding_dim": config.EMBEDDING_DIM,
                    "token_budget": config.EMBEDDING_MAX_TOKENS,
                    "overlap_tokens": config.OVERLAP_TOKENS,
                }
            )
            continue

        for subchunk in split_text_with_overlap(
            text=candidate,
            max_token=config.EMBEDDING_MAX_TOKENS,
            overlap=config.OVERLAP_TOKENS
        ):
            chunk_text = with_section_context(
                doc_title=doc_title,
                section_title=section_title,
                chunk_text=subchunk
            )
            chunks.append(
                {
                    "text": chunk_text,
                    "chunk_type": "paragraph",
                    "section_title": section_title,
                    "page": page,
                    "embedding_model": config.EMBEDDING_MODEL,
                    "embedding_dim": config.EMBEDDING_DIM,
                    "token_budget": config.EMBEDDING_MAX_TOKENS,
                    "overlap_tokens": config.OVERLAP_TOKENS,
                }
            )

    return chunks


def chunk_table_text(
    config: Config,
    doc_title: str,
    section_title: str,
    table: Any,
    page: int | None = None,
) -> List[Dict[str, Any]]:
    """Convert table data into a standalone embedding chunk.

    Tables are intentionally kept separate from surrounding prose so they do not
    get diluted by paragraph context or merged into neighboring narrative text.

    Args:
        config: Runtime configuration with embedding defaults.
        doc_title: Document title used to set retrieval context.
        section_title: Section heading used as context prefix.
        table: Extracted table payload.
        page: Page number for metadata.

    Returns:
        List[Dict[str, Any]]: One table chunk with a serialized key/value payload.
    """
    serialized = serialize_table(table=table)
    if not serialized:
        return []

    chunk_text = with_section_context(
        doc_title=doc_title,
        section_title=section_title,
        chunk_text=serialized
    )
    return [
        {
            "text": chunk_text,
            "chunk_type": "table",
            "section_title": section_title,
            "page": page,
            "embedding_model": config.EMBEDDING_MODEL,
            "embedding_dim": config.EMBEDDING_DIM,
            "token_budget": config.EMBEDDING_MAX_TOKENS,
            "overlap_tokens": config.OVERLAP_TOKENS,
        }
    ]


def chunk_document(
    document: Dict[str, Any],
    config: Config | None = None,
) -> List[Dict[str, Any]]:
    """Turn a structured PDF document into embedding-ready chunks.

    This is the top-level orchestration method for the chapter-aware chunker.
    It walks the document's sections in order, merges undersized paragraphs,
    preserves section titles as context, keeps tables isolated, and emits final
    chunk payloads that can be indexed directly in a vector store.

    Args:
        document: JSON object produced by the extractor with a "content"
            field containing ordered sections.
        config: Optional runtime configuration override. Falls back to
            environment-derived settings when omitted.

    Returns:
        List[Dict[str, Any]]: Chunk records including the final text and chunk
            metadata required by retrieval/indexing layers.
    """
    config = config or Config.from_env()
    doc_title = str(document.get("title") or "Document")
    content = document.get("content") or {}
    chunks: List[Dict[str, Any]] = []

    for _, section in content.items():
        section_title = str(section.get("title") or "Untitled Section")
        page = section.get("page")

        raw_paragraphs: List[str] = []
        paragraphs = section.get("paragraphs") or {}
        for _, paragraph in sorted(
            paragraphs.items(), key=lambda item: item[0]
        ):
            raw_paragraphs.append(str(paragraph or ""))

        merged_paragraphs = merge_small_paragraphs(
            paragraphs=raw_paragraphs,
            threshold=config.SMALL_PARAGRAPH_THRESHOLD,
        )
        for index, paragraph in enumerate(merged_paragraphs):
            paragraph_chunks = chunk_paragraph_text(
                config=config,
                doc_title=doc_title,
                section_title=section_title,
                paragraph=paragraph,
                page=page,
            )
            for chunk in paragraph_chunks:
                chunk["chunk_index"] = len(chunks)
            chunks.extend(paragraph_chunks)

        table_rows = section.get("tables") or []
        if table_rows:
            table_chunks = chunk_table_text(
                config=config,
                doc_title=doc_title,
                section_title=section_title,
                table=table_rows,
                page=page,
            )
            for chunk in table_chunks:
                chunk["chunk_index"] = len(chunks)
            chunks.extend(table_chunks)

    return chunks
