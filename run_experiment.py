from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# ---- project imports ----
sys.path.insert(0, str(Path(__file__).parent))
from src.utils.data_loader import load_movielens
from src.utils.splitter import leave_last_out, temporal_split
from src.evaluation.metrics import RankingEvaluator
from src.recommenders.popularity import PopularityRecommender
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.collaborative import ItemItemCF, SVDRecommender
from src.recommenders.hybrid import HybridRecommender

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_experiment")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATA_DIR = Path("data")
DATASET_VARIANT = "ml-latest-small"
OUTPUT_DIR = Path("outputs")
K_VALUES = [5, 10, 20]
EVAL_K = 10   # primary K for summary table
TOP_N_DISPLAY = 10
SAMPLE_USERS = 5
RELEVANCE_THRESHOLD = 3.5



# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def timer(label: str):
    class _Ctx:
        def __enter__(self):
            self._t = time.time()
            return self
        def __exit__(self, *_):
            logger.info("✓ %s — %.1fs", label, time.time() - self._t)
    return _Ctx()


def get_movie_title(movie_id: int, movies: pd.DataFrame) -> str:
    row = movies[movies["movieId"] == movie_id]
    return row["title"].values[0] if len(row) else f"Movie {movie_id}"


def display_recommendations(
    model,
    user_ids,
    train: pd.DataFrame,
    movies: pd.DataFrame,
    n: int = 10,
) -> None:
    print(f"\n{'='*70}")
    print(f"  Top-{n} Recommendations — {model.name}")
    print(f"{'='*70}")

    for uid in user_ids:
        recs = model.recommend(uid, train, n)
        user_history = train[train["userId"] == uid].sort_values("rating", ascending=False)

        print(f"\n  User {uid}  (rated {len(user_history)} movies, avg {user_history['rating'].mean():.1f}★)")
        print(f"  {'— History (top 3) —':>50}")
        for _, row in user_history.head(3).iterrows():
            title = get_movie_title(int(row["movieId"]), movies)
            print(f"    ★{row['rating']:.1f}  {title}")

        print(f"  {'— Recommendations —':>50}")
        for rank, mid in enumerate(recs, 1):
            title = get_movie_title(mid, movies)
            genres = movies.loc[movies["movieId"] == mid, "genres"].values
            genre_str = genres[0].replace("|", " / ") if len(genres) > 0 else "?"
            print(f"    {rank:>2}. {title}  [{genre_str}]")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    all_results = {}

    # ------------------------------------------------------------------
    # 1. Data loading
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 1: Load data")
    logger.info("=" * 60)

    with timer("Load MovieLens"):
        dataset = load_movielens(DATA_DIR, DATASET_VARIANT)

    print(dataset.summary())

    # ------------------------------------------------------------------
    # 2. Train / test split
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 2: Train/test split")
    logger.info("=" * 60)

    with timer("Temporal split"):
        split = temporal_split(dataset.ratings, test_frac=0.2)

    print(split.summary())

    train = split.train
    test = split.test

    # ------------------------------------------------------------------
    # 3. Evaluator
    # ------------------------------------------------------------------
    evaluator = RankingEvaluator(
        test=test,
        k_values=K_VALUES,
        relevance_threshold=RELEVANCE_THRESHOLD,
    )

    # Wrapper to match evaluator's recommend_fn signature
    def make_recommend_fn(model):
        def fn(user_id, train_df, n):
            return model.recommend(user_id, train_df, n)
        return fn

    # ------------------------------------------------------------------
    # 4. Popularity Baseline
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 3: Popularity baseline")
    logger.info("=" * 60)

    pop = PopularityRecommender()
    with timer("Fit Popularity"):
        pop.fit(train)

    with timer("Evaluate Popularity"):
        pop_metrics = evaluator.evaluate(make_recommend_fn(pop), train)
    all_results["Popularity"] = pop_metrics
    logger.info("Popularity P@%d=%.4f  R@%d=%.4f  NDCG@%d=%.4f",
                EVAL_K, pop_metrics[f"P@{EVAL_K}"],
                EVAL_K, pop_metrics[f"R@{EVAL_K}"],
                EVAL_K, pop_metrics[f"NDCG@{EVAL_K}"])

    # ------------------------------------------------------------------
    # 5. Content-Based
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 4: Content-Based recommender")
    logger.info("=" * 60)

    cb = ContentBasedRecommender(
        movies=dataset.movies,
        tags=dataset.tags,
        fallback=pop,
    )
    with timer("Fit ContentBased"):
        cb.fit(train)

    with timer("Evaluate ContentBased"):
        cb_metrics = evaluator.evaluate(make_recommend_fn(cb), train)
    all_results["ContentBased"] = cb_metrics
    logger.info("ContentBased P@%d=%.4f  R@%d=%.4f  NDCG@%d=%.4f",
                EVAL_K, cb_metrics[f"P@{EVAL_K}"],
                EVAL_K, cb_metrics[f"R@{EVAL_K}"],
                EVAL_K, cb_metrics[f"NDCG@{EVAL_K}"])

    # ------------------------------------------------------------------
    # 6. Item-Item CF
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 5: Item-Item Collaborative Filter")
    logger.info("=" * 60)

    iicf = ItemItemCF(k=30, min_common_users=3, fallback=pop)
    with timer("Fit ItemItemCF"):
        iicf.fit(train)

    with timer("Evaluate ItemItemCF"):
        iicf_metrics = evaluator.evaluate(make_recommend_fn(iicf), train)
    all_results["ItemItemCF"] = iicf_metrics
    logger.info("ItemItemCF P@%d=%.4f  R@%d=%.4f  NDCG@%d=%.4f",
                EVAL_K, iicf_metrics[f"P@{EVAL_K}"],
                EVAL_K, iicf_metrics[f"R@{EVAL_K}"],
                EVAL_K, iicf_metrics[f"NDCG@{EVAL_K}"])

    # ------------------------------------------------------------------
    # 7. SVD
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 6: SVD Matrix Factorisation")
    logger.info("=" * 60)

    svd = SVDRecommender(n_factors=50, n_epochs=20, lr=0.005, reg=0.02,
                         use_sgd=True, fallback=pop)
    with timer("Fit SVD"):
        svd.fit(train)

    with timer("Evaluate SVD"):
        svd_metrics = evaluator.evaluate(make_recommend_fn(svd), train)
    all_results["SVD"] = svd_metrics
    logger.info("SVD P@%d=%.4f  R@%d=%.4f  NDCG@%d=%.4f",
                EVAL_K, svd_metrics[f"P@{EVAL_K}"],
                EVAL_K, svd_metrics[f"R@{EVAL_K}"],
                EVAL_K, svd_metrics[f"NDCG@{EVAL_K}"])

    # ------------------------------------------------------------------
    # 8. Hybrid (stretch goal)
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 7: Hybrid Recommender (CF + CB)")
    logger.info("=" * 60)

    hybrid = HybridRecommender(cf_model=svd, cb_model=cb, alpha=0.7)
    with timer("Fit Hybrid (models already trained)"):
        hybrid.fit(train)

    with timer("Evaluate Hybrid"):
        hybrid_metrics = evaluator.evaluate(make_recommend_fn(hybrid), train)
    all_results["Hybrid (SVD+CB)"] = hybrid_metrics
    logger.info("Hybrid P@%d=%.4f  R@%d=%.4f  NDCG@%d=%.4f",
                EVAL_K, hybrid_metrics[f"P@{EVAL_K}"],
                EVAL_K, hybrid_metrics[f"R@{EVAL_K}"],
                EVAL_K, hybrid_metrics[f"NDCG@{EVAL_K}"])

    # ------------------------------------------------------------------
    # 9. Results table
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 8: Evaluation Summary")
    logger.info("=" * 60)

    print("\n" + RankingEvaluator.format_results(all_results, k=EVAL_K))

    # Full results table to CSV
    results_df = RankingEvaluator.to_dataframe(all_results, k_values=K_VALUES)
    results_csv = OUTPUT_DIR / "evaluation_results.csv"
    results_df.to_csv(results_csv, index=False)
    logger.info("Saved evaluation results → %s", results_csv)

    # Also save raw JSON
    results_json = OUTPUT_DIR / "evaluation_results.json"
    with open(results_json, "w") as f:
        json.dump(all_results, f, indent=2)

    # ------------------------------------------------------------------
    # 10. Qualitative top-N examples
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 9: Qualitative Top-N Examples")
    logger.info("=" * 60)

    # Pick users with enough history and test positives
    active_users = (
        train.groupby("userId").size()
        .sort_values(ascending=False)
        .head(50).index.tolist()
    )
    sample_users = active_users[:SAMPLE_USERS]

    for model in [pop, cb, iicf, svd, hybrid]:
        display_recommendations(model, sample_users, train, dataset.movies, TOP_N_DISPLAY)

    # ------------------------------------------------------------------
    # 11. Save outputs
    # ------------------------------------------------------------------
    # Save sample recommendations for one user to CSV
    uid = sample_users[0]
    sample_recs = {}
    for model in [pop, cb, iicf, svd, hybrid]:
        recs = model.recommend(uid, train, TOP_N_DISPLAY)
        sample_recs[model.name] = [get_movie_title(m, dataset.movies) for m in recs]

    sample_df = pd.DataFrame(sample_recs)
    sample_df.index = [f"Rank {i+1}" for i in range(len(sample_df))]
    sample_csv = OUTPUT_DIR / f"sample_recs_user{uid}.csv"
    sample_df.to_csv(sample_csv)
    logger.info("Saved sample recommendations → %s", sample_csv)

    print("\n")
    print("=" * 70)
    print("  All outputs saved to ./outputs/")
    print("=" * 70)

    return all_results, results_df


if __name__ == "__main__":
    run()
