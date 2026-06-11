from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class SplitResult:
    """Container returned by every splitter."""

    train: pd.DataFrame
    test: pd.DataFrame
    protocol: str

    def __post_init__(self) -> None:
        train_users = set(self.train["userId"].unique())
        test_users = set(self.test["userId"].unique())
        unseen_users = test_users - train_users
        if unseen_users:
            logger.warning(
                "%d test users have zero training interactions — "
                "they will be skipped during evaluation.",
                len(unseen_users),
            )

    def summary(self) -> str:
        return (
            f"=== Split: {self.protocol} ===\n"
            f"  Train : {len(self.train):,} ratings "
            f"({self.train['userId'].nunique():,} users, "
            f"{self.train['movieId'].nunique():,} items)\n"
            f"  Test  : {len(self.test):,} ratings "
            f"({self.test['userId'].nunique():,} users, "
            f"{self.test['movieId'].nunique():,} items)"
        )


def leave_last_out(ratings: pd.DataFrame, min_interactions: int = 5) -> SplitResult:
    
    df = ratings.copy()

    # Keep only users with enough history
    counts = df.groupby("userId").size()
    eligible = counts[counts >= min_interactions].index
    df = df[df["userId"].isin(eligible)].copy()
    logger.info("LLO split: %d eligible users.", len(eligible))

    # Shuffle to break ties before sort (deterministic)
    rng = np.random.default_rng(42)
    df = df.iloc[rng.permutation(len(df))].copy()
    df = df.sort_values(["userId", "timestamp"])

    test_idx = df.groupby("userId").tail(1).index
    test = df.loc[test_idx].copy()
    train = df.drop(index=test_idx).copy()

    return SplitResult(train=train, test=test, protocol="leave_last_out")


def temporal_split(
    ratings: pd.DataFrame,
    test_frac: float = 0.2,
) -> SplitResult:
    
    if not 0.0 < test_frac < 1.0:
        raise ValueError(f"test_frac must be in (0, 1), got {test_frac}")

    cut = ratings["timestamp"].quantile(1.0 - test_frac)
    logger.info("Temporal split: cut timestamp = %d.", int(cut))

    train = ratings[ratings["timestamp"] <= cut].copy()
    test = ratings[ratings["timestamp"] > cut].copy()

    # Restrict test to users that appear in training
    train_users = set(train["userId"].unique())
    test = test[test["userId"].isin(train_users)]

    # Restrict test to items seen in training (avoids vacuous cold-start evals)
    train_items = set(train["movieId"].unique())
    test = test[test["movieId"].isin(train_items)]

    return SplitResult(train=train, test=test, protocol="temporal")
