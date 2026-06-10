from __future__ import annotations

import logging
from typing import Any, List, Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from .base import BaseRecommender

logger = logging.getLogger(__name__)


class ContentBasedRecommender(BaseRecommender):
    

    def __init__(
        self,
        movies: pd.DataFrame,
        tags: pd.DataFrame | None = None,
        fallback: Optional["BaseRecommender"] = None,
        name: str = "ContentBased",
    ) -> None:
        super().__init__(name)
        self._movies = movies
        self._tags = tags
        self._fallback = fallback

        # Built during fit
        self._item_matrix: np.ndarray = None   # shape (n_items, n_features)
        self._item_ids: np.ndarray = None       # movieId for each row

    # ------------------------------------------------------------------

    def fit(self, train: pd.DataFrame, **kwargs) -> "ContentBasedRecommender":
        """Build TF-IDF item matrix from metadata."""
        from sklearn.feature_extraction.text import TfidfVectorizer

        logger.info("ContentBased: building TF-IDF item matrix …")

        # ---- build text corpus (genre + tag) ----
        genre_text = (
            self._movies.set_index("movieId")["genres"]
            .str.replace("|", " ", regex=False)
        )

        if self._tags is not None and len(self._tags) > 0:
            tag_text = (
                self._tags.groupby("movieId")["tag"]
                .apply(lambda s: " ".join(s.str.lower().tolist()))
            )
            corpus = genre_text.to_frame("g").join(
                tag_text.rename("t"), how="left"
            )
            corpus["t"] = corpus["t"].fillna("")
            corpus["text"] = corpus["g"] + " " + corpus["t"]
        else:
            corpus = genre_text.rename("text").to_frame()

        # Keep only items that appear in training (avoids wasting memory)
        train_items = set(train["movieId"].unique())
        corpus = corpus[corpus.index.isin(train_items)]

        self._item_ids = np.array(corpus.index.tolist())

        vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 1),
            min_df=1,
            sublinear_tf=True,
            norm="l2",
        )
        matrix = vec.fit_transform(corpus["text"])
        # Convert to dense for fast slicing — OK for small dataset
        self._item_matrix = matrix.toarray().astype(np.float32)
        self._vec = vec

        logger.info(
            "ContentBased: item matrix shape = %s, vocab size = %d",
            self._item_matrix.shape, len(vec.vocabulary_),
        )
        self._fitted = True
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

        user_train = train[train["userId"] == user_id]
        if len(user_train) == 0:
            # Cold-start: no history
            if self._fallback is not None and self._fallback._fitted:
                logger.debug("ContentBased cold-start fallback for user %s.", user_id)
                return self._fallback.recommend(user_id, train, n, exclude_seen)
            return []

        # ---- weighted user centroid ----
        user_vector = self._build_user_vector(user_train)
        if user_vector is None:
            return []

        # ---- cosine similarity to all items ----
        sims = cosine_similarity(user_vector.reshape(1, -1), self._item_matrix)[0]

        # ---- rank and filter ----
        order = np.argsort(-sims)
        ranked_ids = self._item_ids[order]

        if exclude_seen:
            seen = self._seen_items(user_id, train)
            ranked_ids = np.array([mid for mid in ranked_ids if mid not in seen])

        return ranked_ids[:n].tolist()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_user_vector(self, user_train: pd.DataFrame) -> Optional[np.ndarray]:
        """
        Weighted average of item vectors for items the user has rated.
        Weight = max(0, rating - global_mean).  Ratings at or below the mean
        contribute zero weight so disliked items do not pollute the profile.
        """
        global_mean = user_train["rating"].mean()

        # Map from movieId to matrix row index
        id_to_idx = {mid: i for i, mid in enumerate(self._item_ids)}

        weights, vecs = [], []
        for _, row in user_train.iterrows():
            mid = row["movieId"]
            w = max(0.0, float(row["rating"]) - global_mean)
            if mid in id_to_idx and w > 0:
                weights.append(w)
                vecs.append(self._item_matrix[id_to_idx[mid]])

        if not vecs:
            # All ratings were at or below global mean — fall back to unweighted
            for _, row in user_train.iterrows():
                mid = row["movieId"]
                if mid in id_to_idx:
                    weights.append(1.0)
                    vecs.append(self._item_matrix[id_to_idx[mid]])

        if not vecs:
            return None

        w_arr = np.array(weights, dtype=np.float32)
        v_arr = np.stack(vecs, axis=0)   # (n, features)
        centroid = (w_arr[:, None] * v_arr).sum(axis=0)
        norm = np.linalg.norm(centroid)
        return centroid / norm if norm > 0 else centroid

    def explain(self, user_id: Any, movie_id: int, train: pd.DataFrame) -> str:
        """Return a human-readable explanation for a recommendation."""
        self._assert_fitted()
        user_train = train[train["userId"] == user_id]
        user_vec = self._build_user_vector(user_train)
        id_to_idx = {mid: i for i, mid in enumerate(self._item_ids)}

        if movie_id not in id_to_idx or user_vec is None:
            return "No explanation available."

        item_vec = self._item_matrix[id_to_idx[movie_id]]
        sim = float(cosine_similarity(user_vec.reshape(1, -1), item_vec.reshape(1, -1))[0, 0])

        feature_names = np.array(self._vec.get_feature_names_out())
        top_feat_idx = np.argsort(-item_vec)[:5]
        top_features = feature_names[top_feat_idx].tolist()

        return (
            f"Movie {movie_id} — similarity to user profile: {sim:.3f}\n"
            f"  Key features: {', '.join(top_features)}"
        )
