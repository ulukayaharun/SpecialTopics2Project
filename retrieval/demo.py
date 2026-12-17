"""Inspect programmatic retrieval output from the terminal."""
import argparse

from . import retrieve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--doc-type", action="append",
                        choices=("career_guide", "sector_guide", "job_posting"))
    parser.add_argument("--lexical", action="store_true")
    args = parser.parse_args()
    if args.lexical:
        from .chunking import DEFAULT_PROFILE, chunk_documents, load_documents
        from .lexical import LexicalRetriever

        index = LexicalRetriever(chunk_documents(load_documents()), DEFAULT_PROFILE)
        result = index.search(args.query, args.top_k, args.doc_type)
    else:
        result = retrieve(args.query, args.top_k, args.doc_type)
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
