import sys
import json

from src.preprocessor.data_extractor import Pdf_To_Json
from src.preprocessor.chunking import chunk_document


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <path-to-pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    # output_path = sys.argv[2] if len(sys.argv) > 2 else "output"

    extractor = Pdf_To_Json()
    print("Extracting data")
    data = extractor.scan_pdf(pdf_path)
    print(data)

    print("Chunking")
    chunks = chunk_document(document=data)
    print("total number of chunks" + str(len(chunks)))

    for index, chunk in enumerate(chunks[:5], start=1):
        print(f"\n--- chunk {index} ({chunk['chunk_type']}) ---")
        print(chunk["text"][:350])


if __name__ == "__main__":
    main()
    