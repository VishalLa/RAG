#!/usr/bin/env python3
from __future__ import annotations

import os
import logging
import tempfile
from abc import ABC, abstractmethod
from enum import Enum
from typing import Optional, List

logger = logging.getLogger(__name__)

class Extractor(str, Enum):
    small = "small"
    large = "large"

    # Backwards-compatible aliases for older code paths and CLI strings.
    pymupdf4llm = "small"
    unlimited_ocr = "large"

    @classmethod
    def parse(cls, value: "Extractor | str") -> "Extractor":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower().replace("-", "_")
            aliases = {
                "small": cls.small,
                "fast": cls.small,
                "default": cls.small,
                "pymupdf4llm": cls.small,
                "large": cls.large,
                "largs": cls.large,
                "premium": cls.large,
                "unlimited_ocr": cls.large,
                "unlimitedocr": cls.large,
            }
            if normalized in aliases:
                return aliases[normalized]
            try:
                return cls(normalized)
            except ValueError as exc:
                raise ValueError(f"{value!r} is not a valid Extractor") from exc
        raise ValueError(f"Unsupported extractor value: {value!r}")


class ExtractionError(RuntimeError):
    """Raised when a tier fails outright (not just "produced weaker output")."""
        

class DocumentExtractor(ABC):
    @abstractmethod 
    def extract(self, pdf_path: str) -> str: ...


class Pymupdf4llmExtractor(DocumentExtractor):
    def __init__(self, ocr_language: str = "eng") -> None:
        self.ocr_language = ocr_language
        self._to_markdown = None
        
        
    def _ensure_loaded(self) -> None:
        if self._to_markdown is not None:
            return 
        try:
            import pymupdf.layout
            import pymupdf4llm
        except ImportError as exc:
            raise ExtractionError(
                "pymupdf4llm is not installed. Run: pip install pymupdf4llm"
            ) from exc
        self._to_markdown = pymupdf4llm.to_markdown
        
        
    def extract(self, pdf_path: str) -> str:
        self._ensure_loaded()
        try:
            return self._to_markdown(pdf_path, ocr_language=self.ocr_language)
        except Exception as exc:
            raise ExtractionError(
                f"pymupdf4llm failed on {pdf_path}: {exc}"
            ) from exc


class UnlimitedExtractor(DocumentExtractor):
    def __init__(
        self,
        model_name: str = "baidu/Unlimited-OCR",
        render_dpi: int = 200,
        max_length: int = 32768,
    ) -> None:
        self.model_name = model_name
        self.render_dpi = render_dpi
        self.max_length = max_length
        self._model = None
        self._tokenizer = None
        
        
    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ExtractionError(
                "torch/transformers not installed. Premium tier requires: "
                "pip install torch transformers"
            ) from exc
            
        device = "cuda" if torch.cuda.is_available() else "cpu"
            
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        model = AutoModel.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=torch.bfloat16,
        )
        
        self._model = model.eval().to(device)
        
        
    def _render_pages_to_images(
        self,
        pdf_path: str,
        out_dir: str
    ) -> List[str]:
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz
            
            
        doc = fitz.open(pdf_path)
        zoom = self.render_dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        image_paths: list[str] = []
        for i, page in enumerate(doc):
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            out_path = os.path.join(out_dir, f"page_{i + 1}.png")
            pix.save(out_path)
            image_paths.append(out_path)
        return image_paths
    
    
    def extract(self, pdf_path: str) -> str:
        self._ensure_loaded()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            image_paths = self._render_pages_to_images(
                pdf_path=pdf_path, 
                out_dir=temp_dir
            )
            
            output_dir = os.path.join(temp_dir, "output")
            os.makedirs(output_dir, exist_ok=True)
            
            try:
                result = self._model.infer_multi(
                    self._tokenizer,
                    prompt="<image>Multi page parsing.",
                    image_files=image_paths,
                    output_path=output_dir,
                    base_size=1024,
                    image_size=1024,
                    max_length=self.max_length,
                    save_results=True,
                )
            except Exception as exc:
                raise ExtractionError(
                    f"Unlimited-OCR inference failed on {pdf_path}: {exc}"
                ) from exc
                
            if isinstance(result, str) and result.strip():
                return result
            
            markdown_parts = []
            for name in sorted(os.listdir(output_dir)):
                if name.endswith(".md"):
                    with open(os.path.join(output_dir, name), "r", encoding="utf-8") as f:
                        markdown_parts.append(f.read())
            if not markdown_parts:
                raise ExtractionError(
                    "Unlimited-OCR produced no Markdown output - verify infer_multi's "
                    "current I/O contract against the latest model card."
                )
            return "\n\n".join(markdown_parts)


def get_extractor(
    _type: Extractor | str = Extractor.small,
    allow_fallback: bool = True
) -> DocumentExtractor:
    _type = Extractor.parse(_type)
    if _type is Extractor.small:
        return Pymupdf4llmExtractor()

    extractor = UnlimitedExtractor()
    
    try:
        extractor._ensure_loaded()
    except ExtractionError as exc:
        if not allow_fallback:
            raise
        logger.warning(
            "Unlimited-OCR extraction unavailable (%s); falling back to Pymupdf4llm.",
            exc,
        )
        return Pymupdf4llmExtractor()
    return extractor


# if __name__ == "__main__":
#     import sys
#     if len(sys.argv) < 2:
#         sys.exit(1)
        
#     path = sys.argv[1]
#     _type = sys.argv[2] if len(sys.argv) > 2 else "small"
    
#     extractor = get_extractor(
#         _type=_type
#     )
    
#     markdown = extractor.extract(pdf_path=path)
#     print(markdown)
    
