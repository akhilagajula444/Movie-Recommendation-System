from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema constants
# ---------------------------------------------------------------------------

RATINGS_DTYPES = {
    "userId": "int32",
    "movieId": "int32",
    "rating": "float32",
    "timestamp": "int64",
}

MOVIES_DTYPES = {
    "movieId": "int32",
    "title": "str",
    "genres": "str",
}

TAGS_DTYPES = {
    "userId": "int32",
    "movieId": "int32",
    "tag": "str",
    "timestamp": "int64",
}

MIN_RATINGS_PER_USER = 5   # users below this are dropped (cold-start territory)
MIN_RATINGS_PER_ITEM = 3   # items below this are dropped


# ---------------------------------------------------------------------------
# Dataset container
# ---------------------------------------------------------------------------

@dataclass
class MovieLensDataset:
    """Typed container for the full MovieLens dataset."""

    ratings: pd.DataFrame
    movies: pd.DataFrame
    tags: Optional[pd.DataFrame] = field(default=None)

    # Derived convenience attributes
    n_users: int = field(init=False)
    n_items: int = field(init=False)
    n_ratings: int = field(init=False)
    density: float = field(init=False)

    def __post_init__(self) -> None:
        self.n_users = self.ratings["userId"].nunique()
        self.n_items = self.ratings["movieId"].nunique()
        self.n_ratings = len(self.ratings)
        self.density = self.n_ratings / (self.n_users * self.n_items)

    def summary(self) -> str:
        lines = [
            "=== MovieLens Dataset Summary ===",
            f"  Users         : {self.n_users:,}",
            f"  Items         : {self.n_items:,}",
            f"  Ratings       : {self.n_ratings:,}",
            f"  Matrix density: {self.density:.4%}",
            f"  Rating range  : [{self.ratings['rating'].min()}, "
            f"{self.ratings['rating'].max()}]",
            f"  Rating mean   : {self.ratings['rating'].mean():.3f}",
        ]
        if self.tags is not None:
            lines.append(f"  Tags          : {len(self.tags):,}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_movielens(data_dir: str | Path, variant: str = "ml-latest-small") -> MovieLensDataset:
    
    root = Path(data_dir) / variant
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    logger.info("Loading MovieLens dataset from %s", root)

    # ---- ratings ----
    ratings_path = root / "ratings.csv"
    ratings = _load_csv(ratings_path, RATINGS_DTYPES, required_cols=list(RATINGS_DTYPES))
    ratings = _validate_ratings(ratings)

    # ---- movies ----
    movies_path = root / "movies.csv"
    movies = _load_csv(movies_path, MOVIES_DTYPES, required_cols=list(MOVIES_DTYPES))
    movies = _validate_movies(movies)

    # ---- tags (optional) ----
    tags_path = root / "tags.csv"
    tags: Optional[pd.DataFrame] = None
    if tags_path.exists():
        tags = _load_csv(tags_path, TAGS_DTYPES, required_cols=["userId", "movieId", "tag"])
        tags["tag"] = tags["tag"].str.lower().str.strip()
        logger.info("Loaded %d tags.", len(tags))

    # ---- filter low-activity users / items ----
    ratings, movies = _apply_activity_filters(ratings, movies)

    dataset = MovieLensDataset(ratings=ratings, movies=movies, tags=tags)
    logger.info(dataset.summary())
    return dataset


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _load_csv(
    path: Path,
    dtypes: dict,
    required_cols: list[str],
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    df = pd.read_csv(path)

    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")

    # Cast dtypes where possible
    for col, dtype in dtypes.items():
        if col in df.columns and dtype != "str":
            df[col] = df[col].astype(dtype)

    logger.debug("Loaded %s: %d rows.", path.name, len(df))
    return df


def _validate_ratings(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.dropna(subset=["userId", "movieId", "rating"])
    df = df[df["rating"].between(0.5, 5.0)]
    df = df.drop_duplicates(["userId", "movieId"])
    after = len(df)
    if before != after:
        logger.warning("Dropped %d invalid / duplicate rating rows.", before - after)
    return df.reset_index(drop=True)


def _validate_movies(df: pd.DataFrame) -> pd.DataFrame:
    df["genres"] = df["genres"].fillna("(no genres listed)")
    df["year"] = df["title"].str.extract(r"\((\d{4})\)$").astype("float32")
    return df.reset_index(drop=True)


def _apply_activity_filters(
    ratings: pd.DataFrame, movies: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove users with fewer than MIN_RATINGS_PER_USER ratings and
    items with fewer than MIN_RATINGS_PER_ITEM ratings.
    """
    user_counts = ratings["userId"].value_counts()
    active_users = user_counts[user_counts >= MIN_RATINGS_PER_USER].index
    ratings = ratings[ratings["userId"].isin(active_users)]
    logger.info(
        "After user filter (≥%d): %d users, %d ratings.",
        MIN_RATINGS_PER_USER, ratings["userId"].nunique(), len(ratings),
    )

    item_counts = ratings["movieId"].value_counts()
    active_items = item_counts[item_counts >= MIN_RATINGS_PER_ITEM].index
    ratings = ratings[ratings["movieId"].isin(active_items)]
    movies = movies[movies["movieId"].isin(active_items)]
    logger.info(
        "After item filter (≥%d): %d items, %d ratings.",
        MIN_RATINGS_PER_ITEM, ratings["movieId"].nunique(), len(ratings),
    )

    return ratings.reset_index(drop=True), movies.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Feature builders (shared between recommenders)
# ---------------------------------------------------------------------------

def build_genre_tag_matrix(
    movies: pd.DataFrame,
    tags: Optional[pd.DataFrame],
    tag_weight: float = 0.5,
) -> pd.DataFrame:
    """
    Build a movie × feature TF-IDF-like matrix combining genres and tags.

    Returns a DataFrame indexed by movieId with one column per feature.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from scipy.sparse import hstack

    # ---- genre text per movie ----
    genre_text = movies.set_index("movieId")["genres"].str.replace("|", " ", regex=False)

    # ---- tag text per movie (concatenate all tags for a movie) ----
    if tags is not None and len(tags) > 0:
        tag_text = (
            tags.groupby("movieId")["tag"]
            .apply(lambda s: " ".join(s.tolist()))
        )
        combined = genre_text.to_frame("text").join(
            tag_text.rename("tags"), how="left"
        )
        combined["tags"] = combined["tags"].fillna("")
        combined["corpus"] = combined["text"] + " " + combined["tags"]
    else:
        combined = genre_text.to_frame("corpus")

    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 1),
        min_df=1,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(combined["corpus"])
    feature_df = pd.DataFrame.sparse.from_spmatrix(
        matrix,
        index=combined.index,
        columns=vectorizer.get_feature_names_out(),
    )
    return feature_df
