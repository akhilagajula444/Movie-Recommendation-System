from __future__ import annotations

import logging
from typing import Any, List

import numpy as np
import pandas as pd

from .base import BaseRecommender

logger = logging.getLogger(__name__)


class PopularityRecommender(BaseRecommender):
    
    def __init__(
        self,
        confidence: float | None = None,
        name: str = "Popularity",
    ) -> None:
        super().__init__(name)
        self.confidence = confidence
        self._scores: pd.Series = None   # movieId → bayesian score

    # ------------------------------------------------------------------
    # BaseRecommender interface
    # ------------------------------------------------------------------

    def fit(self, train: pd.DataFrame, **kwargs) -> "PopularityRecommender":
        """Compute Bayesian average scores for all items in *train*."""
        global_mean = train["rating"].mean()
        stats = train.groupby("movieId")["rating"].agg(["sum", "count"]).rename(
            columns={"sum": "total", "count": "n"}
        )

        C = self.confidence
        if C is None:
            C = float(np.percentile(stats["n"], 50))
            logger.info("PopularityRecommender: auto-set C = %.1f", C)

        stats["score"] = (C * global_mean + stats["total"]) / (C + stats["n"])
        self._scores = stats["score"].sort_values(ascending=False)
        self._fitted = True
        logger.info(
            "PopularityRecommender fitted on %d items. Top item score: %.3f",
            len(self._scores), self._scores.iloc[0],
        )
        return self

    def recommend(
        self,
        user_id: Any,
        train: pd.DataFrame,
        n: int = 10,
        exclude_seen: bool = True,
    ) -> List[int]:
        self._assert_fitted()

        candidates = self._scores.copy()
        if exclude_seen:
            seen = self._seen_items(user_id, train)
            candidates = candidates.drop(index=list(seen & set(candidates.index)), errors="ignore")

        return candidates.head(n).index.tolist()

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    def top_items(self) -> pd.Series:
        """Ranked series of (movieId → bayesian score)."""
        self._assert_fitted()
        return self._scores
