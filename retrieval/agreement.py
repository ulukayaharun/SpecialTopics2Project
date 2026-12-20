"""Inter-annotator agreement for the gold set and retrieval metrics under each label set (plan section 3).

Annotator A: data/gold_set.jsonl (rule-derived, single pass). Annotator B: data/gold_set-second_annotator.jsonl,
judged blind on a pool of the top-5 chunks of every retrieval method. Agreement is measured on the judged pool:
percent agreement and Cohen's kappa over (query, chunk) pairs, plus per-query Jaccard of the relevant sets.
Metrics are recomputed from outputs/rankings-medium.jsonl (top-20 rankings) with A, B, A∩B and A∪B labels.

Usage: python -m retrieval.agreement
"""
import csv
import json
from statistics import mean

from .io import DATA, OUTPUT, read_jsonl
from .metrics import K_VALUES, metrics


def cohen_kappa(a, b):
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0, observed


def main():
    first = {row["query_id"]: set(row["relevant_chunk_ids"]) for row in read_jsonl(DATA / "gold_set.jsonl")}
    second_rows = read_jsonl(DATA / "gold_set-second_annotator.jsonl")
    second = {row["query_id"]: set(row["relevant_chunk_ids"]) for row in second_rows}
    a_labels, b_labels, jaccards, disagreements = [], [], [], []
    for row in second_rows:
        qid = row["query_id"]
        for chunk in row["judged_pool"]:
            a, b = chunk in first[qid], chunk in second[qid]
            a_labels.append(int(a)), b_labels.append(int(b))
            if a != b:
                disagreements.append({"query_id": qid, "chunk_id": chunk, "first": int(a), "second": int(b)})
        union = first[qid] | second[qid]
        jaccards.append(len(first[qid] & second[qid]) / len(union) if union else 1.0)
    kappa, observed = cohen_kappa(a_labels, b_labels)
    label_sets = {"A (ilk)": first, "B (ikinci)": second,
                  "A∩B (uzlaşı)": {q: first[q] & second[q] for q in first},
                  "A∪B (birleşim)": {q: first[q] | second[q] for q in first}}
    rankings = read_jsonl(OUTPUT / "rankings-medium.jsonl")
    table = []
    for name, labels in label_sets.items():
        for method in ("bm25", "faiss", "rrf", "weighted", "rerank"):
            scores = [metrics(row["ranked_chunk_ids"], labels[row["query_id"]]) for row in rankings
                      if row["method"] == method and labels[row["query_id"]]]
            table.append({"labels": name, "method": method, "queries": len(scores),
                          **{f"recall@{k}": round(mean(s[f"recall@{k}"] for s in scores), 3) for k in K_VALUES},
                          "mrr": round(mean(s["mrr"] for s in scores), 3)})
    summary = {"pairs": len(a_labels), "first_relevant_in_pool": sum(a_labels), "second_relevant": sum(b_labels),
               "first_relevant_total": sum(len(v) for v in first.values()),
               "first_relevant_outside_pool": sum(len(first[q] - set(r["judged_pool"])) for q, r in
                                                  ((r["query_id"], r) for r in second_rows)),
               "percent_agreement": round(observed, 3), "cohen_kappa": round(kappa, 3),
               "mean_jaccard": round(mean(jaccards), 3), "disagreements": len(disagreements),
               "second_only": sum(d["second"] for d in disagreements),
               "first_only": sum(d["first"] for d in disagreements),
               "queries_without_second_relevant": [q for q, v in second.items() if not v]}
    (OUTPUT / "gold_agreement.json").write_text(json.dumps({"summary": summary, "disagreements": disagreements},
                                                           ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUTPUT / "retrieval_metrics-by_annotator.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for row in table:
        print(row["labels"], row["method"], row["queries"], "R@5", row["recall@5"], "MRR", row["mrr"])


if __name__ == "__main__":
    main()
