from src.preprocessor.document_uploader import DocumentUploadPipeline


def test_document_upload_pipeline_runs_all_steps(monkeypatch, tmp_path):
    calls = []
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"fake pdf")

    class FakeExtractor:
        def extract(self, pdf_path):
            calls.append("extract")
            assert pdf_path == str(pdf_path)
            return "# Title\n\nThis is a paragraph."

    class FakeEmbedder:
        def __init__(self, config=None, *args, **kwargs):
            self.config = config

        def embed_chunks(self, chunks):
            calls.append("embed")
            for chunk in chunks:
                chunk["embedding"] = [0.1, 0.2]
                chunk["embedding_dim"] = 2
                chunk["embedding_model"] = "fake-model"
            return chunks

    class FakeStorage:
        def save_embedded_chunks(self, chunks):
            calls.append("storage")
            assert chunks and all("embedding" in chunk for chunk in chunks)
            return [101, 102]

    monkeypatch.setattr(
        "src.preprocessor.document_uploader.get_extractor",
        lambda _type="small", allow_fallback=True: FakeExtractor(),
    )
    monkeypatch.setattr(
        "src.preprocessor.document_uploader.chunk_markdown",
        lambda markdown, doc_title, doc_id=None, config=None: [
            {
                "text": markdown,
                "chunk_type": "paragraph",
                "doc_id": doc_id or "doc-123",
                "doc_title": doc_title,
                "section_title": "Document",
                "page": None,
                "chunk_index": 0,
            }
        ],
    )
    monkeypatch.setattr("src.preprocessor.document_uploader.Embedder", FakeEmbedder)
    monkeypatch.setattr(
        "src.preprocessor.document_uploader.DatabaseManager",
        lambda config=None: type("DB", (), {"init_db": lambda self: None})(),
    )
    monkeypatch.setattr("src.preprocessor.document_uploader.VectorDBService", FakeStorage)

    pipeline = DocumentUploadPipeline(extractor_type="small")
    result = pipeline.process_document(str(pdf_path), doc_title="Sample", doc_id="doc-123")

    assert result["doc_id"] == "doc-123"
    assert result["saved_ids"] == [101, 102]
    assert calls == ["extract", "embed", "storage"]
