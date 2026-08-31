#!/usr/bin/env python3
"""Chunk Markdown documents produced by either extraction tier.

Both StandardExtractor (pymupdf4llm) and PremiumExtractor (Unlimited-OCR)
emit plain Markdown, so this single chunker replaces the earlier
JSON-schema-specific chunker (which expected the custom
paragraphs/tables dict structure that no longer exists).

Rules mirror the previous chunker's intent, adapted to Markdown syntax:
- split into sections by heading level (# / ## / ### ...)
- fenced code blocks (```...```) are kept as standalone chunks, never
  split mid-block, and tagged chunk_type="code"
- Markdown tables (lines starting with |) are kept as standalone chunks,
  tagged chunk_type="table"
- ordinary paragraphs are merged if small, split with overlap if large
- section heading (with its ancestor path) is prepended as context on
  every chunk, not emitted as its own chunk
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..config import Config


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_CODE_FENCE_RE = re.compile(r"^```")
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")


@dataclass
class _Block:
    kind: str
    text: str
    heading_path: List[str] = field(default_factory=list)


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


def clean_text(text: str) -> str:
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
    if not text:
        return ""

    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _parse_markdown_blocks(markdown: str) -> List[_Block]:
    """Walk the Markdown line by line, tracking the current heading
    stack, and emit paragraph/code/table blocks tagged with the
    heading path active at that point in the document.
    """
    lines = markdown.replace("\r\n", "\n").split("\n")
    blocks: List[_Block] = []
    
    heading_stack: List[str] = []
    paragraph_buffer: List[str] = []
    table_buffer: List[str] = []
    in_code_block = False
    code_buffer: List[str] = []
    
    def flush_paragraph() -> None:
        if paragraph_buffer:
            text = clean_text("\n".join(paragraph_buffer))
            if text:
                blocks.append(
                    _Block(
                        kind="paragraph",
                        text=text,
                        heading_path=list(heading_stack)
                    )
                )
            paragraph_buffer.clear()
            
            
    def flush_table() -> None:
        if table_buffer:
            text = "\n".join(line.strip() for line in table_buffer)
            blocks.append(
                _Block(
                    kind="table",
                    text=text,
                    heading_path=list(heading_stack)
                )
            )
            table_buffer.clear()
            
    for raw_line in lines:
        line = raw_line.rstrip()
        
        if _CODE_FENCE_RE.match(line.strip()):
            if in_code_block:
                code_buffer.append(line)
                blocks.append(
                    _Block(
                        kind="code",
                        text="\n".join(code_buffer),
                        heading_path=list(heading_stack)
                    )
                )
                code_buffer.clear()
                in_code_block = False
            else:
                flush_paragraph()
                flush_table()
                in_code_block = True
                code_buffer.append(line)
            continue
        
        if in_code_block:
            code_buffer.append(line)
            continue
        
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            flush_paragraph()
            flush_table()
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            # Truncate/extend the stack to this heading's level, then set it.
            heading_stack[:] = heading_stack[: level - 1]
            
            while len(heading_stack) < level:
                heading_stack.append("")
                
            if len(heading_stack) < level:
                heading_stack.append(title)
            else:
                heading_stack[level - 1] = title
            continue
        
        if _TABLE_ROW_RE.match(line):
            flush_paragraph()
            table_buffer.append(line)
            continue
        
        if _TABLE_SEPARATOR_RE.match(line) and table_buffer:
            # The "| --- | --- |" alignment row - keep it with the table
            # but don't let it count as a break in table detection.
            table_buffer.append(line)
            continue
        
        if table_buffer and not line.strip():
            flush_table()
            continue
        
        if not line.strip():
            flush_paragraph()
            continue
        
        if table_buffer:
            # A non-table line ends the table even without a blank line
            # separating them.
            flush_table()

        paragraph_buffer.append(line)
            
    flush_paragraph()
    flush_table()
    if code_buffer:
        blocks.append(
            _Block(
                kind="code",
                text="\n".join(code_buffer),
                heading_path=list(heading_stack)
            )
        )
        
    return blocks


def _heading_path_str(
    doc_title: str,
    heading_path: List[str]
) -> str:
    parts = [p for p in heading_path if p] or []
    
    if doc_title and parts:
        return f"{doc_title} > " + " > ".join(parts)
    if parts:
        return " > ".join(parts)
    return doc_title or "Document"


def _with_context(
    doc_title: str, 
    heading_path: List[str],
    text: str 
) -> str:
    header = _heading_path_str(
        doc_title=doc_title,
        heading_path=heading_path
    )
    return f"[{header}]\n{text.strip()}".strip()


def _split_text_with_overlap(
    text: str,
    max_tokens: int,
    overlap: str
)-> List[str]:
    tokens = re.findall(r"\S+", text)
    if len(tokens) <= max_tokens:
        return [text]
    
    chunks: List[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        piece = " ".join(tokens[start:end]).strip()
        if piece:
            chunks.append(piece)
        if end == len(tokens):
            break
        start = max(start + max_tokens - overlap, start + 1)
    return chunks


def _merge_small_paragraph_blocks(
    blocks: List[_Block],
    threshold: int
) -> List[_Block]:
    merged: List[_Block] = []
    i = 0
    while i < len(blocks):
        current = blocks[i]
        if current.kind != "paragraph":
            merged.append(current)
            i += 1
            continue
        
        text = current.text
        heading_path = current.heading_path
        j = i + 1
        while (
            token_count(text) < threshold
            and j < len(blocks) 
            and blocks[j].kind == "paragraph"
            and blocks[j].heading_path == heading_path
        ):
            text = f"{text}\n{blocks[j].text}"
            j += 1
        
        merged.append(
            _Block(
                kind="paragraph",
                text=text,
                heading_path=heading_path
            )
        )
        i = j
        
    return merged
    
    
def chunk_markdown(
    markdown: str,
    doc_title: str,
    doc_id: Optional[str] = None,
    config: Optional[Config] = None
) -> List[Dict[str, Any]]:
    
    config = config if config is not None else Config.from_env()
    doc_id = doc_id or doc_title
    
    def build_data(
        kind: str, 
        text: str, 
        section_title: str,
        index: int
    ) -> Dict[str, Any]:
        return {
            "text": text,
            "chunk_type": kind,
            "doc_id": doc_id,
            "doc_title": doc_title,
            "section_title": section_title,
            "page": None,
            "embedding_model": config.EMBEDDING_MODEL,
            "embedding_dim": config.EMBEDDING_DIM,
            "token_budget": config.EMBEDDING_MAX_TOKENS,
            "overlap_tokens": config.OVERLAP_TOKENS,
            "chunk_index": index,
        }
        
        
    blocks = _parse_markdown_blocks(markdown=markdown)
    blocks = _merge_small_paragraph_blocks(
        blocks=blocks,
        threshold=config.SMALL_PARAGRAPH_THRESHOLD
    )
    
    chunks: List[Dict[str, Any]] = []
    
    for block in blocks:
        heading_path = block.heading_path
        section_title = " > ".join([p for p in heading_path if p]) or "Document"
        
        if block.kind == "code":
            text = _with_context(
                doc_title=doc_title,
                heading_path=heading_path,
                text=block.text
            )
            chunks.append(
                build_data(
                    kind="code", 
                    text=text, 
                    section_title=section_title,
                    index=len(chunks)
                )
            )
            continue
        
        if block.kind == "table":
            text = _with_context(
                doc_title=doc_title,
                heading_path=heading_path,
                text=block.text
            )
            chunks.append(
                build_data(
                    kind="table",
                    text=text,
                    section_title=section_title,
                    index=len(chunks)
                )
            )
            continue

        clean_paragraph = clean_text(block.text)
        if not clean_paragraph:
            continue
        
        for piece in _split_text_with_overlap(
            text=clean_paragraph,
            max_tokens=config.EMBEDDING_MAX_TOKENS,
            overlap=config.OVERLAP_TOKENS
        ):
            text = _with_context(
                doc_title=doc_title,
                heading_path=heading_path,
                text=piece
            )
            chunks.append(
                build_data(
                    kind="paragraph",
                    text=text,
                    section_title=section_title,
                    index=len(chunks)
                )
            )
            
    return chunks

