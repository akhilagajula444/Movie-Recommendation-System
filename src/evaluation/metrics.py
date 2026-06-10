from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Type aliases
UserId = Any
RecommendFn = Callable[[UserId, pd.DataFrame, int], List[int]]

# Core metric functions (operate on a single user's ranked list)


def _precision_at_k(ranked: List[int], relevant: set, k: int) -> float:
    top_k = ranked[:k]
    return sum(1 for m in top_k if m in relevant) / k


def _recall_at_k(ranked: List[int], relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    top_k = ranked[:k]
    return sum(1 for m in top_k if m in relevant) / len(relevant)


def _ndcg_at_k(ranked: List[int], relevant: set, k: int) -> float:
    """
    NDCG with binary relevance.
    Ideal DCG assumes all relevant items are ranked at the top.
    """
    top_k = ranked[:k]
    dcg = sum(
        1.0 / np.log2(rank + 2)
        for rank, movie in enumerate(top_k)
        if movie in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(rank + 2) for rank in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def _average_precision_at_k(ranked: List[int], relevant: set, k: int) -> float:
    """AP@K: average of precision values at positions of hits."""
    hits = 0
    score = 0.0
    for rank, movie in enumerate(ranked[:k], start=1):
        if movie in relevant:
            hits += 1
            score += hits / rank
    return score / min(len(relevant), k) if relevant else 0.0


def _hit_rate_at_k(ranked: List[int], relevant: set, k: int) -> float:
    return float(any(m in relevant for m in ranked[:k]))


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class RankingEvaluator:

    def __init__(
        self,
        test: pd.DataFrame,
        k_values: List[int] = None,
        min_test_positives: int = 1,
        relevance_threshold: float = 3.5,
    ) -> None:
        self.test = test
        self.k_values = sorted(k_values or [5, 10, 20])
        self.max_k = max(self.k_values)
        self.min_test_positives = min_test_positives
        self.relevance_threshold = relevance_threshold

        # Build user → set of relevant movieIds from test set
        self._user_relevants: Dict[Any, set] = (
            test[test["rating"] >= relevance_threshold]
            .groupby("userId")["movieId"]
            .apply(set)
            .to_dict()
        )
        logger.info(
            "Evaluator: %d test users, relevance threshold ≥%.1f",
            len(self._user_relevants), relevance_threshold,
        )

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def evaluate(
        self,
        recommend_fn: RecommendFn,
        train: pd.DataFrame,
        verbose: bool = True,
    ) -> Dict[str, float]:
        
        metric_accumulators: Dict[str, List[float]] = {
            f"{m}@{k}": []
            for k in self.k_values
            for m in ("P", "R", "F1", "NDCG", "AP", "HR")
        }

        skipped = 0
        evaluated = 0

        for user, relevant in self._user_relevants.items():
            if len(relevant) < self.min_test_positives:
                skipped += 1
                continue

            try:
                ranked = recommend_fn(user, train, self.max_k)
            except Exception as exc:
                logger.debug("Error recommending for user %s: %s", user, exc)
                skipped += 1
                continue

            if not ranked:
                skipped += 1
                continue

            for k in self.k_values:
                p = _precision_at_k(ranked, relevant, k)
                r = _recall_at_k(ranked, relevant, k)
                f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
                metric_accumulators[f"P@{k}"].append(p)
                metric_accumulators[f"R@{k}"].append(r)
                metric_accumulators[f"F1@{k}"].append(f1)
                metric_accumulators[f"NDCG@{k}"].append(_ndcg_at_k(ranked, relevant, k))
                metric_accumulators[f"AP@{k}"].append(_average_precision_at_k(ranked, relevant, k))
                metric_accumulators[f"HR@{k}"].append(_hit_rate_at_k(ranked, relevant, k))

            evaluated += 1

        if verbose:
            logger.info("Evaluated %d users, skipped %d.", evaluated, skipped)

        # Return means; rename AP→MAP
        results = {}
        for key, vals in metric_accumulators.items():
            name = key.replace("AP@", "MAP@") if key.startswith("AP@") else key
            results[name] = float(np.mean(vals)) if vals else 0.0

        results["n_evaluated"] = float(evaluated)
        return results

    # ------------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------------

    @staticmethod
    def format_results(
        results_dict: Dict[str, Dict[str, float]],
        k: int = 10,
    ) -> str:
        """
        Format a dict of ``{model_name: metrics_dict}`` as a table.
        """
        models = list(results_dict.keys())
        metric_keys = [m for m in ["P", "R", "F1", "NDCG", "MAP", "HR"] ]
        columns = [f"{m}@{k}" for m in metric_keys]

        col_w = 12
        header = f"{'Model':<22}" + "".join(f"{c:>{col_w}}" for c in columns)
        sep = "-" * len(header)
        lines = ["", sep, header, sep]

        for model in models:
            m = results_dict[model]
            row = f"{model:<22}" + "".join(
                f"{m.get(c, 0.0):>{col_w}.4f}" for c in columns
            )
            lines.append(row)

        lines.append(sep)
        return "\n".join(lines)

    @staticmethod
    def to_dataframe(
        results_dict: Dict[str, Dict[str, float]],
        k_values: List[int] = None,
    ) -> pd.DataFrame:
        """Return results as a tidy DataFrame."""
        k_values = k_values or [5, 10, 20]
        rows = []
        for model, metrics in results_dict.items():
            for k in k_values:
                rows.append({
                    "model": model,
                    "k": k,
                    "Precision": metrics.get(f"P@{k}", 0.0),
                    "Recall": metrics.get(f"R@{k}", 0.0),
                    "F1": metrics.get(f"F1@{k}", 0.0),
                    "NDCG": metrics.get(f"NDCG@{k}", 0.0),
                    "MAP": metrics.get(f"MAP@{k}", 0.0),
                    "HitRate": metrics.get(f"HR@{k}", 0.0),
                })
        return pd.DataFrame(rows)
