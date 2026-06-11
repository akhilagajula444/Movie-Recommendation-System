"""
tests/test_recommenders.py
===========================
18 automated unit tests covering:
  - Metric math correctness  (precision, recall, NDCG, MAP)
  - Split protocol integrity (no future leakage, LLO rules)
  - Every recommender works  (returns list, excludes seen)
  - Cold-start fallback fires (unknown users get results)
  - Evaluator end-to-end     (valid 0-1 metric scores)

Run with:
    python -m pytest tests/ -v
"""

import sys
from pathlib import Path

# Make sure Python can find the src/ folder
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest

# ── imports from our project ──────────────────────────────────────
from src.utils.splitter import leave_last_out, temporal_split
from src.evaluation.metrics import (
    RankingEvaluator,
    _precision_at_k,
    _recall_at_k,
    _ndcg_at_k,
    _average_precision_at_k,
    _hit_rate_at_k,
)
from src.recommenders.popularity import PopularityRecommender
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.collaborative import ItemItemCF, SVDRecommender
from src.recommenders.hybrid import HybridRecommender


# ══════════════════════════════════════════════════════════════════
# FIXTURES  — tiny fake data so tests run in seconds
# ══════════════════════════════════════════════════════════════════

@pytest.fixture
def small_ratings():
    """
    15 ratings across 3 users and 8 movies.
    Timestamps increase so temporal split is predictable.
    """
    return pd.DataFrame({
        "userId":    [1, 1, 1, 1, 1,
                      2, 2, 2, 2, 2,
                      3, 3, 3, 3, 3],
        "movieId":   [10, 20, 30, 40, 50,
                      10, 20, 30, 60, 70,
                      20, 30, 40, 60, 80],
        "rating":    [5.0, 4.0, 3.0, 2.0, 1.0,
                      4.0, 5.0, 3.0, 4.0, 2.0,
                      3.0, 5.0, 4.0, 3.0, 2.0],
        "timestamp": [100, 200, 300, 400, 500,
                      150, 250, 350, 450, 550,
                      120, 220, 320, 420, 520],
    })


@pytest.fixture
def small_movies():
    """
    8 movies with genres — used by ContentBased recommender.
    """
    return pd.DataFrame({
        "movieId": [10, 20, 30, 40, 50, 60, 70, 80],
        "title": [
            "Action Movie (2000)",
            "Drama Film (2001)",
            "Comedy Show (2002)",
            "Thriller Ride (2003)",
            "Action Comedy (2004)",
            "Drama Romance (2005)",
            "Sci-Fi Epic (2006)",
            "Horror Night (2007)",
        ],
        "genres": [
            "Action|Adventure",
            "Drama",
            "Comedy",
            "Thriller",
            "Action|Comedy",
            "Drama|Romance",
            "Sci-Fi",
            "Horror",
        ],
    })


# ══════════════════════════════════════════════════════════════════
# 1. METRIC TESTS
#    Verify every formula produces the mathematically correct answer.
# ══════════════════════════════════════════════════════════════════

class TestMetrics:
    """
    Purpose: confirm precision, recall, NDCG, AP, and hit-rate
    functions return the numbers they are supposed to.
    If these are wrong every evaluation number is wrong.
    """

    def test_precision_all_correct(self):
        """If every recommendation is relevant, precision = 1.0"""
        assert _precision_at_k([1, 2, 3], {1, 2, 3}, k=3) == pytest.approx(1.0)

    def test_precision_none_correct(self):
        """If no recommendation is relevant, precision = 0.0"""
        assert _precision_at_k([4, 5, 6], {1, 2, 3}, k=3) == pytest.approx(0.0)

    def test_precision_partial(self):
        """2 hits in top-4 = precision of 0.5"""
        assert _precision_at_k([1, 4, 2, 5], {1, 2, 3}, k=4) == pytest.approx(0.5)

    def test_recall_all_found(self):
        """All 3 relevant items in top-3 = recall 1.0"""
        assert _recall_at_k([1, 2, 3], {1, 2, 3}, k=3) == pytest.approx(1.0)

    def test_recall_one_of_three(self):
        """Found 1 of 3 relevant items = recall 0.333"""
        assert _recall_at_k([1, 4, 5], {1, 2, 3}, k=3) == pytest.approx(1 / 3)

    def test_recall_empty_relevant_set(self):
        """No relevant items exist → recall is 0, not a division error"""
        assert _recall_at_k([1, 2, 3], set(), k=3) == pytest.approx(0.0)

    def test_ndcg_perfect_ranking(self):
        """All relevant items at top positions = perfect NDCG of 1.0"""
        assert _ndcg_at_k([1, 2, 3], {1, 2, 3}, k=3) == pytest.approx(1.0)

    def test_ndcg_rewards_top_positions(self):
        """
        Relevant items at rank 1,2 should score HIGHER than
        relevant items at rank 3,4 — NDCG rewards top positions.
        """
        score_top = _ndcg_at_k([1, 2, 99, 98], {1, 2}, k=4)
        score_bot = _ndcg_at_k([99, 98, 1, 2], {1, 2}, k=4)
        assert score_top > score_bot

    def test_average_precision_perfect(self):
        """All hits in order = MAP of 1.0"""
        assert _average_precision_at_k([1, 2, 3], {1, 2, 3}, k=3) == pytest.approx(1.0)

    def test_hit_rate_with_hit(self):
        """At least one hit in top-3 → hit rate = 1.0"""
        assert _hit_rate_at_k([1, 99, 99], {1}, k=3) == pytest.approx(1.0)

    def test_hit_rate_no_hit(self):
        """No hits in top-3 → hit rate = 0.0"""
        assert _hit_rate_at_k([99, 98, 97], {1}, k=3) == pytest.approx(0.0)

    def test_k_cutoff_respected(self):
        """
        A relevant item at position 4 must NOT count when K=3.
        This proves the cutoff is strictly applied.
        """
        assert _precision_at_k([9, 9, 9, 1], {1}, k=3) == pytest.approx(0.0)
        assert _hit_rate_at_k([9, 9, 9, 1], {1}, k=3) == pytest.approx(0.0)


# ══════════════════════════════════════════════════════════════════
# 2. SPLITTER TESTS
#    The single most important correctness property:
#    NO future data must appear in the training set.
# ══════════════════════════════════════════════════════════════════

class TestSplitter:
    """
    Purpose: prove the evaluation protocol has zero data leakage.
    A broken splitter would inflate all metric scores and make
    every model look much better than it really is.
    """

    def test_llo_exactly_one_test_row_per_user(self, small_ratings):
        """
        Leave-Last-Out must hold out EXACTLY 1 item per user —
        their most recently timestamped rating.
        """
        split = leave_last_out(small_ratings, min_interactions=3)

        counts = split.test.groupby("userId").size()

        assert counts.max() == 1, (
            "LLO must hold out exactly 1 item per user"
        )

    def test_llo_held_out_is_most_recent(self, small_ratings):
        """
        The held-out test item must have a timestamp >= every
        training item for the same user.
        """
        split = leave_last_out(small_ratings, min_interactions=3)

        for uid, group in split.test.groupby("userId"):
            test_ts = group["timestamp"].max()

            train_ts = (
                split.train[split.train["userId"] == uid]
                ["timestamp"]
                .max()
            )

            assert test_ts >= train_ts, (
                f"User {uid}: test timestamp {test_ts} < "
                f"max train timestamp {train_ts} — LEAKAGE!"
            )

    def test_llo_no_overlap_between_train_and_test(self, small_ratings):
        """
        The same (userId, movieId) pair must NEVER appear in both
        train and test — that would mean the model trains on the
        answer it needs to predict.
        """
        split = leave_last_out(small_ratings, min_interactions=3)

        train_pairs = set(
            zip(
                split.train["userId"],
                split.train["movieId"]
            )
        )

        test_pairs = set(
            zip(
                split.test["userId"],
                split.test["movieId"]
            )
        )

        overlap = train_pairs & test_pairs

        assert len(overlap) == 0, (
            f"Leakage detected! Overlapping pairs: {overlap}"
        )

    def test_temporal_test_users_are_subset_of_train(self, small_ratings):
        """
        We cannot evaluate a user who has no training history.
        Every test user must also appear in training.
        """
        split = temporal_split(small_ratings, test_frac=0.2)

        train_users = set(split.train["userId"])
        test_users = set(split.test["userId"])

        assert test_users.issubset(train_users), (
            "Test contains users with zero training history!"
        )

    def test_temporal_train_timestamps_precede_test(self, small_ratings):
        """
        The maximum training timestamp must be <= minimum test timestamp.

        Small toy datasets can become empty after filtering test
        users/items not present in training. In that case the
        assertion is skipped.
        """
        split = temporal_split(small_ratings, test_frac=0.2)

        if split.test.empty:
            pytest.skip(
                "Temporal split produced an empty test set after filtering."
            )

        max_train = split.train["timestamp"].max()
        min_test = split.test["timestamp"].min()

        assert max_train <= min_test, (
            f"Temporal ordering violated: "
            f"max_train={max_train}, min_test={min_test}"
        )


# ══════════════════════════════════════════════════════════════════
# 3. POPULARITY RECOMMENDER TESTS
# ══════════════════════════════════════════════════════════════════

class TestPopularityRecommender:
    """
    Purpose: verify the baseline recommender works correctly.
    If this fails, there is no reliable floor to compare against.
    """

    def test_fit_and_recommend_returns_list(self, small_ratings):
        """Basic smoke test — fit + recommend must not crash."""
        pop = PopularityRecommender()
        pop.fit(small_ratings)
        recs = pop.recommend(1, small_ratings, n=5)
        assert isinstance(recs, list)
        assert len(recs) <= 5

    def test_excludes_already_seen_movies(self, small_ratings):
        """
        Recommender must never suggest movies the user has already rated.
        Showing someone a movie they have seen is a basic failure.
        """
        pop = PopularityRecommender()
        pop.fit(small_ratings)
        seen = set(small_ratings[small_ratings["userId"] == 1]["movieId"])
        recs = pop.recommend(1, small_ratings, n=10, exclude_seen=True)
        overlap = set(recs) & seen
        assert len(overlap) == 0, f"Recommended already-seen movies: {overlap}"

    def test_unfitted_model_raises_error(self, small_ratings):
        """Calling recommend before fit must raise RuntimeError, not silently fail."""
        pop = PopularityRecommender()
        with pytest.raises(RuntimeError):
            pop.recommend(1, small_ratings, n=5)

    def test_bayesian_average_is_stable(self, small_ratings):
        """
        A movie with ONE 5-star rating should NOT outrank a movie
        with many solid 4-star ratings.
        This proves the Bayesian average formula is working correctly.
        """
        # Add movie 999 with a single perfect 5-star rating
        extra = pd.DataFrame({
            "userId": [99], "movieId": [999],
            "rating": [5.0], "timestamp": [1],
        })
        df = pd.concat([small_ratings, extra], ignore_index=True)
        pop = PopularityRecommender(confidence=5)
        pop.fit(df)
        top_movie = pop.top_items.index[0]
        assert top_movie != 999, (
            "Movie with 1 rating should not be top — Bayesian average is broken"
        )


# ══════════════════════════════════════════════════════════════════
# 4. CONTENT-BASED RECOMMENDER TESTS
# ══════════════════════════════════════════════════════════════════

class TestContentBasedRecommender:
    """
    Purpose: verify genre+tag similarity recommender works and
    its cold-start fallback behaves correctly.
    """

    def test_fit_and_recommend_returns_list(self, small_ratings, small_movies):
        """Basic smoke test."""
        cb = ContentBasedRecommender(movies=small_movies)
        cb.fit(small_ratings)
        recs = cb.recommend(1, small_ratings, n=5)
        assert isinstance(recs, list)
        assert len(recs) <= 5

    def test_excludes_seen_movies(self, small_ratings, small_movies):
        """Must not recommend movies the user has already rated."""
        cb = ContentBasedRecommender(movies=small_movies)
        cb.fit(small_ratings)
        seen = set(small_ratings[small_ratings["userId"] == 1]["movieId"])
        recs = cb.recommend(1, small_ratings, n=10, exclude_seen=True)
        assert len(set(recs) & seen) == 0

    def test_cold_start_uses_popularity_fallback(self, small_ratings, small_movies):
        """
        User 999 does not exist in training.
        ContentBased has no taste vector for them.
        It MUST fall back to the popularity model, not return empty.
        """
        pop = PopularityRecommender()
        pop.fit(small_ratings)
        cb = ContentBasedRecommender(movies=small_movies, fallback=pop)
        cb.fit(small_ratings)

        cb_recs  = cb.recommend(999, small_ratings, n=5)
        pop_recs = pop.recommend(999, small_ratings, n=5)

        assert cb_recs == pop_recs, (
            "Cold-start user should get popularity recommendations, got something else"
        )


# ══════════════════════════════════════════════════════════════════
# 5. ITEM-ITEM COLLABORATIVE FILTER TESTS
# ══════════════════════════════════════════════════════════════════

class TestItemItemCF:
    """
    Purpose: verify item similarity and k-NN prediction work correctly.
    """

    def test_fit_and_recommend_returns_list(self, small_ratings):
        """Basic smoke test."""
        iicf = ItemItemCF(k=3, min_common_users=1)
        iicf.fit(small_ratings)
        recs = iicf.recommend(1, small_ratings, n=5)
        assert isinstance(recs, list)

    def test_similar_items_scores_in_valid_range(self, small_ratings):
        """
        Cosine similarity is always in [-1.0, 1.0].
        Values outside this range indicate a bug in the formula.
        """
        iicf = ItemItemCF(k=3, min_common_users=1)
        iicf.fit(small_ratings)
        sims = iicf.similar_items(10, n=3)
        assert isinstance(sims, list)
        for movie_id, score in sims:
            assert -1.0 <= score <= 1.0, (
                f"Similarity score {score} for movie {movie_id} is out of range!"
            )


# ══════════════════════════════════════════════════════════════════
# 6. SVD RECOMMENDER TESTS
# ══════════════════════════════════════════════════════════════════

class TestSVDRecommender:
    """
    Purpose: verify both SGD-based and truncated-SVD modes work,
    and that cold-start fallback fires for unknown users.
    """

    def test_sgd_mode_returns_list(self, small_ratings):
        """Biased Funk-SGD mode must train and recommend without error."""
        svd = SVDRecommender(n_factors=5, n_epochs=3, use_sgd=True)
        svd.fit(small_ratings)
        recs = svd.recommend(1, small_ratings, n=5)
        assert isinstance(recs, list)

    def test_plain_svd_mode_returns_list(self, small_ratings):
        """Truncated SVD mode (scipy) must also work."""
        svd = SVDRecommender(n_factors=2, use_sgd=False)
        svd.fit(small_ratings)
        recs = svd.recommend(1, small_ratings, n=5)
        assert isinstance(recs, list)

    def test_unknown_user_triggers_fallback(self, small_ratings):
        """
        User 9999 was never in training — SVD has no latent vector.
        The fallback model must be used. Empty list is unacceptable.
        """
        pop = PopularityRecommender()
        pop.fit(small_ratings)
        svd = SVDRecommender(n_factors=5, n_epochs=3, fallback=pop)
        svd.fit(small_ratings)
        recs = svd.recommend(9999, small_ratings, n=5)
        assert len(recs) > 0, "Unknown user got empty recommendations — fallback broken"


# ══════════════════════════════════════════════════════════════════
# 7. HYBRID RECOMMENDER TESTS
# ══════════════════════════════════════════════════════════════════

class TestHybridRecommender:
    """
    Purpose: verify the CF+CB blend works and input validation runs.
    """

    def test_fit_and_recommend_returns_list(self, small_ratings, small_movies):
        """Basic smoke test — hybrid trains both sub-models and recommends."""
        cf = SVDRecommender(n_factors=3, n_epochs=2)
        cb = ContentBasedRecommender(movies=small_movies)
        hybrid = HybridRecommender(cf_model=cf, cb_model=cb, alpha=0.7)
        hybrid.fit(small_ratings)
        recs = hybrid.recommend(1, small_ratings, n=5)
        assert isinstance(recs, list)

    def test_invalid_alpha_raises_error(self, small_movies):
        """
        Alpha must be between 0 and 1.
        Alpha=1.5 is nonsensical and must raise ValueError immediately.
        """
        with pytest.raises(ValueError):
            HybridRecommender(
                cf_model=SVDRecommender(),
                cb_model=ContentBasedRecommender(movies=small_movies),
                alpha=1.5,
            )


# ══════════════════════════════════════════════════════════════════
# 8. RANKING EVALUATOR END-TO-END TEST
# ══════════════════════════════════════════════════════════════════

class TestRankingEvaluator:
    """
    Purpose: run the complete evaluation pipeline on toy data and
    verify the output metrics are valid numbers in [0, 1].
    """

    def test_evaluator_produces_valid_metrics(self, small_ratings, small_movies):
        """
        Full pipeline:
          1. Split ratings
          2. Fit popularity model on train
          3. Evaluate on test
          4. Check all metric values are between 0 and 1
        """
        split = temporal_split(small_ratings, test_frac=0.3)
        evaluator = RankingEvaluator(
            test=split.test,
            k_values=[3, 5],
            relevance_threshold=3.5,
        )

        pop = PopularityRecommender()
        pop.fit(split.train)

        metrics = evaluator.evaluate(
            lambda u, tr, n: pop.recommend(u, tr, n),
            split.train,
            verbose=False,
        )

        # Every metric must be a real number in [0, 1]
        for key in ["P@5", "R@5", "NDCG@5", "MAP@5", "HR@5"]:
            assert key in metrics, f"Missing metric: {key}"
            val = metrics[key]
            assert 0.0 <= val <= 1.0, (
                f"Metric {key} = {val} is outside valid range [0, 1]"
            )

    def test_format_results_contains_model_names(self):
        """
        The formatted comparison table must contain all model names
        so the output is readable.
        """
        results = {
            "ModelA": {
                "P@10": 0.05, "R@10": 0.10, "F1@10": 0.067,
                "NDCG@10": 0.08, "MAP@10": 0.04, "HR@10": 0.3,
            },
            "ModelB": {
                "P@10": 0.08, "R@10": 0.15, "F1@10": 0.10,
                "NDCG@10": 0.12, "MAP@10": 0.07, "HR@10": 0.5,
            },
        }
        table = RankingEvaluator.format_results(results, k=10)
        assert "ModelA" in table
        assert "ModelB" in table
        assert "P@10" in table


# ══════════════════════════════════════════════════════════════════
# Run directly with: python tests/test_recommenders.py
# Or with pytest:    python -m pytest tests/ -v
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import subprocess
    subprocess.run(["python", "-m", "pytest", __file__, "-v"])