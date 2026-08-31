#!/usr/bin/env python3
from __future__ import annotations

from typing import Any, Dict, List, Union

import numpy as np
import torch
import torch.nn.functional as F

from transformers import AutoModel, AutoTokenizer

from ..config import Config


class Embedder:
    def __init__(
        self,
        config: Config | None = None,
        device: str | None = None,
        batch_size: int = 32,
        normalize: bool = True
    ) -> None:
        self.batch_size = batch_size
        self.normalize = normalize
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.config = config if config else Config.from_env()

        self.tokenizer = AutoTokenizer.from_pretrained(self.config.EMBEDDING_MODEL)
        self.model = AutoModel.from_pretrained(self.config.EMBEDDING_MODEL).to(self.device)
        self.model.eval()


    @staticmethod
    def _mean_pooling(
        model_output: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        token_embeddings = model_output[0]  # 1st element contains token embeddings
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)

        return sum_embeddings / sum_mask


    @torch.no_grad()
    def embed_texts(
        self,
        texts: List[str],
        return_numpy: bool = True,
        show_progress: bool = False
    ) -> Union[np.ndarray, torch.Tensor]:
        """Embed a list of raw strings in batches.

        Returns an (N, EMBEDDING_DIM) array/tensor, one row per input text,
        in the same order as ``texts``.
        """
        if not texts:
            return (
                np.empty((0, self.config.EMBEDDING_DIM))
                if return_numpy
                else torch.empty((0, self.config.EMBEDDING_DIM))
            )

        all_embeddings: List[torch.Tensor] = []

        batch_ranges = range(0, len(texts), self.batch_size)
        if show_progress:
            try:
                from tqdm import tqdm
                batch_ranges = tqdm(
                    batch_ranges,
                    total=(len(texts) + self.batch_size - 1) // self.batch_size,
                    desc="Embedding chunks",
                )
            except ImportError:
                pass

        for i in batch_ranges:
            batch_texts = texts[i: i + self.batch_size]

            encoded_inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.config.EMBEDDING_MAX_TOKENS,
                return_tensors="pt",
            ).to(self.device)

            model_outputs = self.model(**encoded_inputs)

            batch_embeddings = self._mean_pooling(
                model_outputs, encoded_inputs["attention_mask"]
            )

            if self.normalize:
                batch_embeddings = F.normalize(batch_embeddings, p=2, dim=1)

            all_embeddings.append(batch_embeddings.detach().cpu())

        embeddings = torch.cat(all_embeddings, dim=0)

        return embeddings.numpy() if return_numpy else embeddings


    def embed_chunks(
        self,
        chunks: List[Dict[str, Any]],
        text_key: str = "text",
        embedding_key: str = "embedding",
        show_progress: bool = False,
    ) -> List[Dict[str, Any]]:
        """Embed chunk dicts (as produced by ``chunking.chunk_document``) in
        batches, then extract each chunk's embedding back out of the batch
        output and attach it to the chunk dict under ``embedding_key``.

        Chunks are embedded and returned in the same order they were
        given, so row ``i`` of the batched output always corresponds to
        ``chunks[i]``. The embedding is stored as a plain Python list
        (not a numpy array or tensor) so the chunk dict stays directly
        JSON-serializable / upsertable into a vector store as-is.

        Args:
            chunks: Chunk dicts, each expected to have a ``text_key``
                field containing the string to embed.
            text_key: Key in each chunk dict holding the text to embed.
            embedding_key: Key under which the resulting embedding is
                written back into each chunk dict.
            show_progress: Forwarded to the underlying batched embed call.

        Returns:
            The same list of chunk dicts, mutated in place (and also
            returned) with ``embedding_key`` populated on each one.
        """
        if not chunks:
            return chunks

        texts = [str(chunk.get(text_key, "")) for chunk in chunks]
        embeddings = self.embed_texts(
            texts, return_numpy=True, show_progress=show_progress
        )

        for chunk, embedding in zip(chunks, embeddings):
            chunk[embedding_key] = embedding.tolist()
            chunk["embedding_model"] = self.config.EMBEDDING_MODEL
            chunk["embedding_dim"] = int(embedding.shape[0])

        return chunks
