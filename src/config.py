#!/usr/bin/env python3
from __future__ import annotations

import os
from typing import Optional, Union, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    SecretStr,
    Field,
    field_validator,
)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class Config(BaseModel):
    model_config = ConfigDict(extra="ignore")
    EMBEDDING_MODEL: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="embedding model",
    )
    EMBEDDING_DIM: int = Field(
        default=384,
        description="output embedding dimensions",
    )
    EMBEDDING_MAX_TOKENS: int = Field(
        default=256,
        description="Input token limit for embedding model",
    )
    OVERLAP_TOKENS: int = Field(
        default=20,
        description="token overlap if chunk exceeds max token and needs further chunking",
    )
    SMALL_PARAGRAPH_THRESHOLD: int = Field(
        default=64,
        description=(
            "threshold for combining 2 chunks together: if a paragraph or "
            "chunk is less than this then combine with nearby chunks"
        ),
    )
    
    DB_URL: str = Field(
        default="sqlite:///rag.db",
        description="Url to sqlite database"
    )

    @classmethod
    def from_env(
        cls,
        environ: dict[str, str] | None = None
    ) -> "Config":
        environment = os.environ if environ is None else environ
        values = {
            field_name: environment[field_name]
            for field_name in cls.model_fields if field_name in environment
        }
        return cls.model_validate(values)
