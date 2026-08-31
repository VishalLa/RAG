import sys

from gen.src.preprocessor.document_uploader import DocumentUploadPipeline


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <path-to-pdf> [extractor-type]")
        sys.exit(1)

    pdf_path = sys.argv[1]
    extractor_type = sys.argv[2] if len(sys.argv) > 2 else "small"

    pipeline = DocumentUploadPipeline(extractor_type=extractor_type)
    result = pipeline.process_document(pdf_path)

    print(f"Document ID: {result['doc_id']}")
    print(f"Title: {result['doc_title']}")
    print(f"Chunks saved: {result['chunk_count']}")
    if result["saved_ids"]:
        print(f"Saved IDs: {result['saved_ids'][:5]}")


if __name__ == "__main__":
    main()
