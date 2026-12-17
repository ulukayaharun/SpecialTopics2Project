"""Evaluate all retrieval methods with identical ranked queries per profile."""
import argparse
import csv
from statistics import mean

from .chunking import DEFAULT_PROFILE, PROFILES
from .hybrid import METHODS, get_retriever
from .io import DATA, OUTPUT, read_jsonl, write_jsonl

from .metrics import K_VALUES, metrics
ABLATION = ("bm25", "faiss", "rrf", "rerank")
LABELS = {"bm25": "BM25", "faiss": "FAISS + E5", "rrf": "Hybrid RRF", "rerank": "Hybrid + BGE"}


def evaluate(profile):
    retriever = get_retriever(profile)
    name = "gold_set.jsonl" if profile == DEFAULT_PROFILE else f"gold_set-{profile}.jsonl"
    gold = read_jsonl(DATA / name)
    corpus_ids = {chunk["chunk_id"] for chunk in retriever.chunks}
    details = []
    for row in gold:
        relevant = set(row["relevant_chunk_ids"])
        if not relevant or not relevant <= corpus_ids:
            raise ValueError(f"Unknown gold chunk: {row['query_id']}")
        for method in METHODS:
            result = retriever.search(row["query"], top_k=len(corpus_ids), method=method)
            ranked = [chunk.chunk_id for chunk in result.chunks]
            details.append({"profile": profile, "query_id": row["query_id"], "method": method,
                            "ranked_chunk_ids": ranked[:20], **metrics(ranked, relevant)})
    write_jsonl(OUTPUT / f"rankings-{profile}.jsonl", details)
    keys = [*map(lambda k: f"recall@{k}", K_VALUES), "mrr"]
    summary = []
    for method in METHODS:
        subset = [row for row in details if row["method"] == method]
        summary.append({"profile": profile, "method": method, "queries": len(gold),
                        "chunks": len(corpus_ids), **{key: mean(row[key] for row in subset) for key in keys}})
    return summary


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_ablation(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [2, 1]})
    colors = ("#226568", "#b56544", "#475587", "#1c2634")
    for row, color in zip(rows, colors, strict=True):
        axes[0].plot(K_VALUES, [row[f"recall@{k}"] for k in K_VALUES], marker="o",
                     label=LABELS[row["method"]], color=color)
    axes[0].set(xticks=K_VALUES, ylim=(0, 1.05), xlabel="Cutoff k", ylabel="Mean Recall@k")
    axes[0].legend(loc="lower right", frameon=False)
    bars = axes[1].barh([LABELS[row["method"]] for row in rows], [row["mrr"] for row in rows], color=colors)
    axes[1].bar_label(bars, fmt="%.3f", padding=4)
    axes[1].set(xlim=(0, 1.13), xlabel="MRR")
    axes[1].invert_yaxis()
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(f"Jobwise retrieval | {rows[0]['queries']} provisional queries")
    figure.tight_layout()
    figure.savefig(OUTPUT / "retrieval_ablation.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=(*PROFILES, "all"), default=DEFAULT_PROFILE)
    args = parser.parse_args()
    profiles = (DEFAULT_PROFILE, "short", "long") if args.profile == "all" else (args.profile,)
    for profile in profiles:
        rows = evaluate(profile)
        write_csv(OUTPUT / f"retrieval_metrics-{profile}.csv", rows)
        if profile == DEFAULT_PROFILE:
            ablation = [next(row for row in rows if row["method"] == method) for method in ABLATION]
            write_csv(OUTPUT / "retrieval_ablation.csv", ablation)
            plot_ablation(ablation)
        print(profile, [(row["method"], round(row["recall@5"], 3), round(row["mrr"], 3))
                        for row in rows], flush=True)


if __name__ == "__main__":
    main()
