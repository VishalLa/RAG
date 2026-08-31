import sys
import json

from src.preprocessor.data_extractor import get_extractor
from src.preprocessor.chunking import chunk_markdown


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <path-to-pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    _type = sys.argv[2] if len(sys.argv) > 2 else "small"

    extractor = get_extractor(_type=_type)
    print("Extracting data")
    data = extractor.extract(pdf_path)
    print(data)

    print("Chunking")
    chunks = chunk_markdown(markdown=data, doc_title=pdf_path)
    print("total number of chunks" + str(len(chunks)))
    print(chunks)

    # for index, chunk in enumerate(chunks[:5], start=1):
    #     print(f"\n--- chunk {index} ({chunk['chunk_type']}) ---")
    #     print(chunk["text"][:350])


if __name__ == "__main__":
    main()
