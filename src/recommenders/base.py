from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import pandas as pd


class BaseRecommender(ABC):
    

    def __init__(self, name: str) -> None:
        self.name = name
        self._fitted = False

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def fit(self, train: pd.DataFrame, **kwargs) -> "BaseRecommender":
        """
        Train the model on *train* ratings.
        Must set ``self._fitted = True`` before returning.
        """

    @abstractmethod
    def recommend(
        self,
        user_id: Any,
        train: pd.DataFrame,
        n: int = 10,
        exclude_seen: bool = True,
    ) -> List[int]:
        """
        Return a ranked list of up to *n* movieId recommendations for *user_id*.

        Parameters
        ----------
        user_id
            The target user.
        train : pd.DataFrame
            The full training ratings (used to look up the user's history).
        n : int
            Number of recommendations to return.
        exclude_seen : bool
            If True, items already rated by the user in *train* are excluded.

        Returns
        -------
        List[int]
            movieIds ranked from most to least recommended.
        """

    # ------------------------------------------------------------------
    # Convenience wrappers
    # ------------------------------------------------------------------

    def recommend_batch(
        self,
        user_ids: List[Any],
        train: pd.DataFrame,
        n: int = 10,
    ) -> Dict[Any, List[int]]:
        """Recommend for a list of users."""
        self._assert_fitted()
        return {uid: self.recommend(uid, train, n) for uid in user_ids}

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "unfitted"
        return f"{self.__class__.__name__}(name='{self.name}', status={status})"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _assert_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(
                f"{self.name} has not been fitted. Call .fit(train) first."
            )

    def _seen_items(self, user_id: Any, train: pd.DataFrame) -> set:
        """Return the set of movieIds already rated by *user_id* in *train*."""
        return set(train.loc[train["userId"] == user_id, "movieId"].tolist())
