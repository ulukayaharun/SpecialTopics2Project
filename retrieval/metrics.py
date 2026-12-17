K_VALUES = (1, 3, 5, 10)


def metrics(ranked, relevant):
    ranks = [rank for rank, chunk_id in enumerate(ranked, start=1) if chunk_id in relevant]
    return {
        **{f"recall@{k}": sum(rank <= k for rank in ranks) / len(relevant) for k in K_VALUES},
        "mrr": 1 / ranks[0] if ranks else 0.0,
    }
