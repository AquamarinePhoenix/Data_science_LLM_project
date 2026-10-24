from raglib.chunking import make_chunks

def test__():
    doc = {
        "document_id": "doc1",
        "document": "Test law",
        "source": "https://example.test/law",
        "language": "lt",
        "retrieved_at": "2026-01-01T00:00:00+00:00",
        "text": "1 straipsnis. Bendrosios nuostatos\nPirmas tekstas.\n\n2 straipsnis. Kitos nuostatos\nAntras tekstas."
    }
    chunks = make_chunks(doc, max_chars=100, overlap=10)
    assert len(chunks) >= 2
    assert all(c["source"] == doc["source"] for c in chunks)
    assert any(c["article_number"] == "1" for c in chunks)
    assert any(c["article_number"] == "2" for c in chunks)

if __name__ == "__main__":
    test__()
    print("Chunking test passed")