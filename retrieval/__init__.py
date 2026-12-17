def retrieve(query: str, top_k: int = 5, doc_types: list[str] | None = None):
    from .hybrid import retrieve as search

    return search(query, top_k, doc_types)
