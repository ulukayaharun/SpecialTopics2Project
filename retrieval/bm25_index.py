"""Small reproducible BM25 index used by the lexical and hybrid stages."""
from collections import Counter
from math import log
import re


def tokenize(text):
    return re.findall(r"[^\W_]+(?:[+#]+)?", text.casefold())


class BM25Index:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunk_ids = [chunk["chunk_id"] for chunk in chunks]
        self.doc_freqs = [Counter(tokenize(chunk["text"])) for chunk in chunks]
        self.doc_len = [sum(counts.values()) for counts in self.doc_freqs]
        self.avgdl = sum(self.doc_len) / len(self.doc_len)
        self.k1, self.b = k1, b
        occurrences = Counter(term for counts in self.doc_freqs for term in counts)
        count = len(chunks)
        self.idf = {term: log(1 + (count - df + 0.5) / (df + 0.5))
                    for term, df in occurrences.items()}

    def get_scores(self, query):
        terms = [(term, count * self.idf[term]) for term, count in Counter(tokenize(query)).items()
                 if term in self.idf]
        scores = []
        for counts, length in zip(self.doc_freqs, self.doc_len, strict=True):
            normalization = self.k1 * (1 - self.b + self.b * length / self.avgdl)
            score = sum(weight * counts[term] * (self.k1 + 1) / (counts[term] + normalization)
                        for term, weight in terms)
            scores.append(score)
        return scores

    def save(self, path):
        import json

        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".part")
            temporary.write_text(json.dumps(self.__dict__), encoding="utf-8")
            temporary.replace(path)
