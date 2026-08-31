#!/usr/bin/env python3
from __future__ import annotations

import os
import uuid
from typing import Any, Dict, List, Optional

from .chunking import chunk_markdown
from .data_extractor import get_extractor

from ..config import Config
from ..embedder import Embedder
from ..storage.service import VectorDBService
from ..storage.session import DatabaseManager


class DocumentUploadPipeline:
    """Run extraction -> chunking -> embedding -> persistence for a document."""

    def __init__(
        self,
        extractor_type: str = "small",
        config: Optional[Config] = None,
    ) -> None:
        self.config = config if config is not None else Config.from_env()
        self.extractor_type = extractor_type


    @staticmethod
    def _default_doc_id(
        pdf_path: str, 
        doc_title: Optional[str] = None
    ) -> str:
        title = (
            doc_title or os.path.splitext(os.path.basename(pdf_path))[0] or "document"
        ).strip()
        return f"{title}-{uuid.uuid4().hex[:8]}"

    def process_document(
        self,
        pdf_path: str,
        doc_title: Optional[str] = None,
        doc_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"Document not found: {pdf_path}")

        DatabaseManager(self.config).init_db()

        extractor = get_extractor(
            _type=self.extractor_type, 
            allow_fallback=True
        )
        markdown = extractor.extract(pdf_path)

        resolved_title = doc_title or os.path.splitext(os.path.basename(pdf_path))[0] or "Document"
        resolved_doc_id = doc_id or self._default_doc_id(
            pdf_path=pdf_path, 
            doc_title=resolved_title
        )

        chunks = chunk_markdown(
            markdown=markdown,
            doc_title=resolved_title,
            doc_id=resolved_doc_id,
            config=self.config,
        )

        if not chunks:
            return {
                "doc_id": resolved_doc_id,
                "doc_title": resolved_title,
                "chunk_count": 0,
                "saved_ids": [],
                "chunks": [],
            }

        embedded_chunks = Embedder(self.config).embed_chunks(chunks)
        saved_ids = VectorDBService().save_embedded_chunks(embedded_chunks)

        return {
            "doc_id": resolved_doc_id,
            "doc_title": resolved_title,
            "chunk_count": len(chunks),
            "saved_ids": saved_ids,
            "chunks": embedded_chunks,
        }
