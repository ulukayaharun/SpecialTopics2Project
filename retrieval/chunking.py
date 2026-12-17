import re
import unicodedata

from .io import DATA, read_jsonl

PROFILES = {"short": (90, 15), "medium": (140, 30), "long": (220, 45)}
DEFAULT_PROFILE = "medium"


def chunk_documents(documents, profile=DEFAULT_PROFILE):
    size, overlap = PROFILES[profile]
    if len({document["doc_id"] for document in documents}) != len(documents):
        raise ValueError("Duplicate document IDs")
    chunks = []
    for document in documents:
        for section_number, section in enumerate(document["sections"]):
            text = unicodedata.normalize("NFKC", section["text"])
            words = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text).split()
            for start in range(0, len(words), size - overlap):
                stop = min(start + size, len(words))
                chunks.append({
                    "chunk_id": f"{document['doc_id']}_{profile}_{section_number:02}_{start:04}",
                    "doc_id": document["doc_id"], "title": document["title"],
                    "source": document["source"], "doc_type": document["doc_type"],
                    "sector": document["sector"], "section": section["section"],
                    "license": document["license"], "text": " ".join(words[start:stop]),
                    "start_word": start, "end_word": stop,
                })
                if stop == len(words):
                    break
    return chunks


def load_documents():
    return read_jsonl(DATA / "raw" / "guides.jsonl") + read_jsonl(DATA / "raw" / "jobs.jsonl")
