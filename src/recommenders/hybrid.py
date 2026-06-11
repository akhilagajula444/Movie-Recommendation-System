from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .base import BaseRecommender
from .collaborative import ItemItemCF, SVDRecommender
from .content_based import ContentBasedRecommender

logger = logging.getLogger(__name__)


class HybridRecommender(BaseRecommender):
    """
    Linear blend of a collaborative and a content-based recommender.

    Parameters
    ----------
    cf_model : ItemItemCF | SVDRecommender
        A fitted (or unfitted) collaborative-filtering model.
    cb_model : ContentBasedRecommender
        A fitted (or unfitted) content-based model.
    alpha : float
        Weight on CF score (0 = pure CB, 1 = pure CF).  Default 0.7.
    name : str
    """

    def __init__(
        self,
        cf_model: BaseRecommender,
        cb_model: ContentBasedRecommender,
        alpha: float = 0.7,
        name: str = "Hybrid",
    ) -> None:
        super().__init__(name)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self._cf = cf_model
        self._cb = cb_model
        self.alpha = alpha

    # ------------------------------------------------------------------

    def fit(self, train: pd.DataFrame, **kwargs) -> "HybridRecommender":
        """Fit both sub-models if they have not been fitted already."""
        if not self._cf._fitted:
            self._cf.fit(train, **kwargs)
        if not self._cb._fitted:
            self._cb.fit(train, **kwargs)
        self._fitted = True
        logger.info(
            "HybridRecommender fitted (α=%.2f: %.0f%% CF + %.0f%% CB).",
            self.alpha, self.alpha * 100, (1 - self.alpha) * 100,
        )
        return self

    # ------------------------------------------------------------------

    def recommend(
        self,
        user_id: Any,
        train: pd.DataFrame,
        n: int = 10,
        exclude_seen: bool = True,
    ) -> List[int]:
        self._assert_fitted()

        # Gather a wide candidate pool (2x size) from both models
        pool_size = max(n * 5, 50)

        cf_recs = self._cf.recommend(user_id, train, pool_size, exclude_seen)
        cb_recs = self._cb.recommend(user_id, train, pool_size, exclude_seen)

        # Union of candidates
        all_candidates = list(dict.fromkeys(cf_recs + cb_recs))
        if not all_candidates:
            return []

        # Position-based scores (higher rank = higher score)
        cf_rank = {mid: i for i, mid in enumerate(cf_recs)}
        cb_rank = {mid: i for i, mid in enumerate(cb_recs)}
        max_rank = pool_size

        scores: Dict[int, float] = {}
        for mid in all_candidates:
            cf_s = 1.0 - cf_rank.get(mid, max_rank) / max_rank
            cb_s = 1.0 - cb_rank.get(mid, max_rank) / max_rank

            # Adaptive alpha: if CF didn't recommend this item at all, trust CB more
            if mid not in cf_rank:
                effective_alpha = 0.0
            elif mid not in cb_rank:
                effective_alpha = 1.0
            else:
                effective_alpha = self.alpha

            scores[mid] = effective_alpha * cf_s + (1 - effective_alpha) * cb_s

        ranked = sorted(scores.keys(), key=lambda m: -scores[m])
        return ranked[:n]
