"""Evaluate topic retrieval against hand-labeled study queries."""

import argparse
import json

from learning import DATA, load_data, relevance


def evaluate(topics, cases, score_query):
    """Measure first relevant rank, counting unsupported queries as misses."""
    topic_ids = {topic["id"] for topic in topics}
    if not cases:
        raise ValueError("At least one labeled case is required")
    ranks = []
    for case in cases:
        relevant = set(case["relevant"])
        if not relevant or not relevant <= topic_ids:
            raise ValueError(f"Invalid topic labels for {case['query']}")
        scores = score_query(case["query"])
        ranked = sorted((topic for topic in topic_ids if scores.get(topic, 0) > 0),
                        key=lambda topic: (-scores[topic], topic))
        rank = next((i for i, topic in enumerate(ranked, 1) if topic in relevant), None)
        ranks.append(rank)
    return {
        "queries": len(ranks),
        "hit_at_1": sum(rank == 1 for rank in ranks) / len(ranks),
        "hit_at_3": sum(rank is not None and rank <= 3 for rank in ranks) / len(ranks),
        "mrr": sum(1 / rank for rank in ranks if rank is not None) / len(ranks),
        "missed_at_3": [case["query"] for case, rank in zip(cases, ranks) if rank is None or rank > 3],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Optional local Sentence Transformers model directory")
    args = parser.parse_args()
    topics, _ = load_data()
    cases = json.loads((DATA / "ranking_cases.json").read_text(encoding="utf-8"))
    results = {"lexical": evaluate(topics, cases, lambda query: relevance(topics, query))}
    if args.model:
        from functools import lru_cache

        from semantic import semantic_scores

        @lru_cache(maxsize=len(cases))
        def embeddings(query):
            return semantic_scores(topics, query, args.model)

        results["semantic"] = evaluate(topics, cases, embeddings)
        results["hybrid"] = evaluate(topics, cases, lambda query: relevance(topics, query, embeddings(query)))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
