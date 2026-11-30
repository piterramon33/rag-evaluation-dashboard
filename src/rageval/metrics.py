"""Per-question metrics that need no model: retrieval quality and rule-based answer checks."""

from __future__ import annotations

from .adapters import RagResponse, RetrievedPassage
from .golden import GoldenItem, GoldPassage, key_fact_coverage, normalize

# Cut-offs reported for hit rate and recall. A pipeline that retrieves fewer than k
# passages is scored on what it returned: a small top_k caps its recall, as it should.
KS = (1, 3, 5)


def gold_ranks(gold: list[GoldPassage], passages: list[RetrievedPassage]) -> list[int | None]:
    """For each gold passage, the 1-based rank of the first retrieved passage containing it.

    A retrieved passage contains a gold passage when it comes from the same document and
    includes the quote verbatim (ignoring case and whitespace). A quote that chunking cut
    in two is found by neither half, which is the failure it should register.
    """
    texts = [(passage.doc_id, normalize(passage.text)) for passage in passages]
    ranks: list[int | None] = []
    for target in gold:
        quote = normalize(target.quote)
        ranks.append(
            next(
                (
                    rank
                    for rank, (doc_id, text) in enumerate(texts, start=1)
                    if doc_id == target.doc_id and quote in text
                ),
                None,
            )
        )
    return ranks


def retrieval_metrics(ranks: list[int | None]) -> dict[str, float]:
    """Hit rate, recall and reciprocal rank at each cut-off, from the gold ranks."""
    found = [rank for rank in ranks if rank is not None]
    metrics: dict[str, float] = {}
    for k in KS:
        within = [rank for rank in found if rank <= k]
        metrics[f"hit@{k}"] = 1.0 if within else 0.0
        metrics[f"recall@{k}"] = len(within) / len(ranks)
    metrics["mrr"] = 1.0 / min(found) if found else 0.0
    return metrics


def score_item(item: GoldenItem, response: RagResponse) -> dict[str, float | None]:
    """All model-free metrics for one question.

    Retrieval metrics are None for unanswerable questions (there is nothing to find).
    ``pass_retrieval`` and ``pass_answer`` are the two per-question verdicts the
    comparison view uses to say which questions a change broke or fixed.
    """
    metrics: dict[str, float | None] = {}
    abstained = response.abstained
    metrics["abstained"] = float(abstained)
    metrics["abstention_correct"] = float(abstained != item.answerable)

    if not item.answerable:
        metrics["pass_retrieval"] = None
        metrics["pass_answer"] = float(abstained)
        metrics["passed"] = float(abstained)
        return metrics

    ranks = gold_ranks(item.gold, response.passages)
    metrics.update(retrieval_metrics(ranks))
    found = [rank for rank in ranks if rank is not None]
    metrics["first_gold_rank"] = float(min(found)) if found else None

    coverage = None if abstained else key_fact_coverage(item.key_facts, response.answer)
    # An abstention on an answerable question states none of the facts.
    metrics["key_fact_coverage"] = 0.0 if abstained and item.key_facts else coverage
    if response.cited_doc_ids is not None and not abstained:
        gold_docs = {passage.doc_id for passage in item.gold}
        metrics["cited_gold_doc"] = float(bool(gold_docs & set(response.cited_doc_ids)))

    metrics["pass_retrieval"] = metrics[f"hit@{KS[-1]}"]
    answered_fully = not abstained and (coverage is None or coverage == 1.0)
    metrics["pass_answer"] = float(answered_fully)
    metrics["passed"] = float(bool(metrics["pass_retrieval"]) and answered_fully)
    return metrics
