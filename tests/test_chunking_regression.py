from src.preprocessor.chunking import chunk_markdown


def test_table_blocks_are_not_repeated_as_paragraphs():
    markdown = '''# Title

|A|B|
|---|---|
|1|2|

Paragraph one.

Paragraph two.
'''

    chunks = chunk_markdown(markdown, doc_title="doc")

    assert sum(1 for chunk in chunks if chunk["chunk_type"] == "table") == 1
    assert all(
        "|A|B|" not in chunk["text"] or chunk["chunk_type"] == "table"
        for chunk in chunks
    )
    paragraph_text = "\n".join(
        chunk["text"] for chunk in chunks if chunk["chunk_type"] == "paragraph"
    )
    assert "Paragraph one." in paragraph_text
    assert "Paragraph two." in paragraph_text
