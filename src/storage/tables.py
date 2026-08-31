#!/usr/bin/env python3
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    func
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship
)


class Base(DeclarativeBase):
    pass


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    
    id:            Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_id:        Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    doc_title:     Mapped[str] = mapped_column(String(512), nullable=False)
    section_title: Mapped[str] = mapped_column(String(512), nullable=False)
    chunk_index:   Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_type:    Mapped[str] = mapped_column(String(50), nullable=False)
    text:          Mapped[str] = mapped_column(Text, nullable=False)
    page:          Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    
    # Embedding and model metadata
    embedding:       Mapped[List[float]] = mapped_column(JSON, nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(128), nullable=False)
    embedding_dim:   Mapped[int] = mapped_column(Integer, nullable=False)
    token_budget:    Mapped[int] = mapped_column(Integer, nullable=True)
    overlap_tokens:  Mapped[int] = mapped_column(Integer, nullable=True)
    
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    
    retrieval_references: Mapped[List[QARetrievedChunk]] = relationship(
        "QARetrievedChunk", back_populates="chunk", cascade="all, delete-orphan"
    )
    
    __table_args__ = (
        Index("idx_doc_chunk_lookup", "doc_id", "chunk_index"),
    )
    
    
class QAInteraction(Base):
    __tablename__ = "qa_interactions"
    
    id:                 Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id:         Mapped[Optional[str]] = mapped_column(String(128), index=True, nullable=True)
    question:           Mapped[str] = mapped_column(Text, nullable=False)
    question_embedding: Mapped[Optional[List[float]]] = mapped_column(JSON, nullable=True)
    answer:             Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    
    retrieved_chunks: Mapped[List[QARetrievedChunk]] = relationship(
        "QARetrievedChunk",
        back_populates="qa_interaction",
        cascade="all, delete-orphan",
        order_by="QARetrievedChunk.rank",
    )


class QARetrievedChunk(Base):
    __tablename__ = "qa_retrieved_chunks"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    qa_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("qa_interactions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    chunk_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("document_chunks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    similarity_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Relationships
    qa_interaction: Mapped[QAInteraction] = relationship(
        "QAInteraction", back_populates="retrieved_chunks"
    )
    chunk: Mapped[DocumentChunk] = relationship(
        "DocumentChunk", back_populates="retrieval_references"
    )
