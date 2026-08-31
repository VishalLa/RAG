#!/usr/bin/env python3
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from .tables import DocumentChunk, QAInteraction, QARetrievedChunk
from .session import get_session_factory


class VectorDBService:
    def __init__(self) -> None:
        self.session: Session = get_session_factory()
        
    def save_embedded_chunks(
        self,
        embedded_chunks: List[Dict[str, Any]]
    ) -> List[int]:
        chunk_records = []
        for chunk in embedded_chunks:
            record = DocumentChunk(
                doc_id=chunk["doc_id"],
                doc_title=chunk["doc_title"],
                section_title=chunk["section_title"],
                chunk_index=chunk["chunk_index"],
                chunk_type=chunk["chunk_type"],
                text=chunk["text"],
                page=chunk.get("page"),
                embedding=chunk["embedding"],
                embedding_model=chunk.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
                embedding_dim=chunk.get("embedding_dim", 384),
                token_budget=chunk.get("token_budget"),
                overlap_tokens=chunk.get("overlap_tokens"),
            )
            chunk_records.append(record)
            
        self.session.add_all(chunk_records)
        self.session.flush()
        return [rec.id for rec in chunk_records]
        
