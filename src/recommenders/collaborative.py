from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.metrics.pairwise import cosine_similarity

from .base import BaseRecommender

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_user_item_matrix(
    ratings: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns
    -------
    matrix : np.ndarray  shape (n_users, n_items)
    user_ids : np.ndarray of unique user ids (row index mapping)
    item_ids : np.ndarray of unique item ids (col index mapping)
    """
    user_ids = ratings["userId"].unique()
    item_ids = ratings["movieId"].unique()
    user_idx = {u: i for i, u in enumerate(user_ids)}
    item_idx = {m: j for j, m in enumerate(item_ids)}

    rows = ratings["userId"].map(user_idx)
    cols = ratings["movieId"].map(item_idx)
    data = ratings["rating"].values

    mat = csr_matrix(
        (data, (rows, cols)),
        shape=(len(user_ids), len(item_ids)),
        dtype=np.float32,
    )
    return mat, user_ids, item_ids


def _mean_center_rows(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Subtract per-user mean from non-zero entries. Returns centred dense matrix + means."""
    means = np.true_divide(matrix.sum(1), (matrix != 0).sum(1).clip(1))
    centred = matrix.copy()
    nonzero_mask = matrix != 0
    centred[nonzero_mask] -= means[np.where(nonzero_mask)[0]]
    return centred, means


# ---------------------------------------------------------------------------
# Item-Item Collaborative Filtering
# ---------------------------------------------------------------------------

class ItemItemCF(BaseRecommender):
    """
    Adjusted-cosine item-item collaborative filter.

    Parameters
    ----------
    k : int
        Number of nearest neighbours to use when predicting.
    min_common_users : int
        Minimum co-rated users required to consider two items similar.
    name : str
    """

    def __init__(
        self,
        k: int = 30,
        min_common_users: int = 3,
        fallback: Optional[BaseRecommender] = None,
        name: str = "ItemItemCF",
    ) -> None:
        super().__init__(name)
        self.k = k
        self.min_common_users = min_common_users
        self._fallback = fallback

        self._item_ids: np.ndarray = None
        self._item_sim: np.ndarray = None      # shape (n_items, n_items)
        self._item_means: Dict[int, float] = {}
        self._item_idx: Dict[int, int] = {}    # movieId → column index

    # ------------------------------------------------------------------

    def fit(self, train: pd.DataFrame, **kwargs) -> "ItemItemCF":
        logger.info("ItemItemCF: building item-item similarity matrix …")

        mat, user_ids, item_ids = _build_user_item_matrix(train)
        self._item_ids = item_ids
        self._item_idx = {mid: j for j, mid in enumerate(item_ids)}

        # Item means (for global fallback)
        item_rating_sum = mat.sum(0).A1
        item_rating_cnt = (mat != 0).sum(0).A1.clip(1)
        item_means = item_rating_sum / item_rating_cnt
        self._item_means = {mid: item_means[j] for mid, j in self._item_idx.items()}

        # Mean-centre per user → adjusted cosine
        dense = mat.toarray()
        centred, user_means = _mean_center_rows(dense)

        # Item vectors are columns after mean-centring
        item_vecs = centred.T   # shape (n_items, n_users)

        # Compute full similarity matrix
        # For large datasets this should be chunked; fine for ml-latest-small
        norms = np.linalg.norm(item_vecs, axis=1, keepdims=True).clip(1e-9)
        item_vecs_normed = item_vecs / norms

        self._item_sim = item_vecs_normed @ item_vecs_normed.T  # (n_items, n_items)

        # Zero out pairs with insufficient co-rated users
        co_rated = (item_vecs != 0).astype(np.float32) @ (item_vecs != 0).T.astype(np.float32)
        self._item_sim[co_rated < self.min_common_users] = 0.0

        logger.info(
            "ItemItemCF: similarity matrix shape = %s, avg non-zero = %.4f",
            self._item_sim.shape,
            (self._item_sim > 0).mean(),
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
            if self._fallback is not None and self._fallback._fitted:
                return self._fallback.recommend(user_id, train, n, exclude_seen)
            return []

        seen = self._seen_items(user_id, train)
        candidate_ids = [mid for mid in self._item_ids if mid not in seen] if exclude_seen \
            else list(self._item_ids)

        if not candidate_ids:
            return []

        # ---- predict score for each candidate ----
        scores = self._predict_scores(user_train, candidate_ids)
        order = np.argsort(-scores)
        return [candidate_ids[i] for i in order[:n]]

    def _predict_scores(
        self,
        user_train: pd.DataFrame,
        candidate_ids: List[int],
    ) -> np.ndarray:
        """
        Weighted average of k-NN item similarities × user ratings.
        """
        user_ratings = dict(zip(user_train["movieId"], user_train["rating"]))
        rated_items = [mid for mid in user_ratings if mid in self._item_idx]

        if not rated_items:
            return np.zeros(len(candidate_ids))

        rated_idx = np.array([self._item_idx[mid] for mid in rated_items])
        ratings_vec = np.array([user_ratings[mid] for mid in rated_items], dtype=np.float32)
        user_mean = ratings_vec.mean()

        scores = np.zeros(len(candidate_ids))
        for i, mid in enumerate(candidate_ids):
            if mid not in self._item_idx:
                scores[i] = self._item_means.get(mid, 0.0)
                continue

            j = self._item_idx[mid]
            sims = self._item_sim[j, rated_idx]   # similarity to each rated item

            # Top-k neighbours
            top_k_idx = np.argsort(-sims)[: self.k]
            top_sims = sims[top_k_idx]
            top_ratings = ratings_vec[top_k_idx]

            abs_sims = np.abs(top_sims)
            denom = abs_sims.sum()
            if denom < 1e-9:
                scores[i] = self._item_means.get(mid, user_mean)
            else:
                scores[i] = user_mean + (top_sims * (top_ratings - user_mean)).sum() / denom

        return scores

    def similar_items(self, movie_id: int, n: int = 10) -> List[tuple]:
        """Return (movieId, similarity) pairs for items most similar to *movie_id*."""
        self._assert_fitted()
        if movie_id not in self._item_idx:
            return []
        j = self._item_idx[movie_id]
        sims = self._item_sim[j]
        order = np.argsort(-sims)
        results = []
        for idx in order:
            mid = self._item_ids[idx]
            if mid == movie_id:
                continue
            results.append((mid, float(sims[idx])))
            if len(results) >= n:
                break
        return results


# ---------------------------------------------------------------------------
# SVD / Matrix Factorisation Recommender
# ---------------------------------------------------------------------------

class SVDRecommender(BaseRecommender):
    """
    Truncated SVD-based matrix factorisation recommender.

    Approximates the user-item rating matrix as  U Σ Vᵀ, where the rank is
    controlled by *n_factors*.  Predictions are:

        r̂(u,i) = μ + b_u + b_i + q_i · p_u

    where b_u, b_i are learned biases and p_u, q_i are latent factor vectors.

    Parameters
    ----------
    n_factors : int
        Number of latent factors.
    n_epochs : int
        SGD iterations (used when ``use_sgd=True``).
    lr : float
        SGD learning rate.
    reg : float
        L2 regularisation strength.
    use_sgd : bool
        If True, use biased SGD (Funk SVD); else plain truncated SVD.
    name : str
    """

    def __init__(
        self,
        n_factors: int = 50,
        n_epochs: int = 20,
        lr: float = 0.005,
        reg: float = 0.02,
        use_sgd: bool = True,
        fallback: Optional[BaseRecommender] = None,
        name: str = "SVD",
    ) -> None:
        super().__init__(name)
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.use_sgd = use_sgd
        self._fallback = fallback

        self._user_ids: np.ndarray = None
        self._item_ids: np.ndarray = None
        self._user_idx: Dict[int, int] = {}
        self._item_idx: Dict[int, int] = {}
        self._P: np.ndarray = None   # user latent factors  (n_users, k)
        self._Q: np.ndarray = None   # item latent factors  (n_items, k)
        self._b_u: np.ndarray = None
        self._b_i: np.ndarray = None
        self._mu: float = 0.0

    # ------------------------------------------------------------------

    def fit(self, train: pd.DataFrame, **kwargs) -> "SVDRecommender":
        logger.info(
            "SVD: fitting with %d factors, %d epochs (SGD=%s) …",
            self.n_factors, self.n_epochs, self.use_sgd,
        )
        mat, user_ids, item_ids = _build_user_item_matrix(train)
        self._user_ids = user_ids
        self._item_ids = item_ids
        self._user_idx = {u: i for i, u in enumerate(user_ids)}
        self._item_idx = {m: j for j, m in enumerate(item_ids)}
        self._mu = float(train["rating"].mean())

        if self.use_sgd:
            self._fit_sgd(train, mat)
        else:
            self._fit_svd(mat)

        self._fitted = True
        logger.info("SVD: fitting complete.")
        return self

    def _fit_svd(self, mat: "csr_matrix") -> None:
        """Plain truncated SVD on the rating matrix."""
        n_factors = min(self.n_factors, min(mat.shape) - 1)
        U, s, Vt = svds(mat.astype(float), k=n_factors)
        # Sort by singular value descending
        order = np.argsort(-s)
        U = U[:, order]
        s = s[order]
        Vt = Vt[order, :]

        self._P = U * s  # (n_users, k)
        self._Q = Vt.T   # (n_items, k)
        self._b_u = np.zeros(len(self._user_ids))
        self._b_i = np.zeros(len(self._item_ids))

    def _fit_sgd(self, train: pd.DataFrame, mat: "csr_matrix") -> None:
        """Biased SGD (Funk SVD)."""
        rng = np.random.default_rng(42)
        n_users = len(self._user_ids)
        n_items = len(self._item_ids)
        k = self.n_factors

        P = rng.normal(0, 0.1, (n_users, k)).astype(np.float32)
        Q = rng.normal(0, 0.1, (n_items, k)).astype(np.float32)
        b_u = np.zeros(n_users, dtype=np.float32)
        b_i = np.zeros(n_items, dtype=np.float32)
        mu = self._mu

        # Pre-map user/item ids
        u_arr = train["userId"].map(self._user_idx).values
        i_arr = train["movieId"].map(self._item_idx).values
        r_arr = train["rating"].values.astype(np.float32)

        lr, reg = self.lr, self.reg
        n = len(train)

        for epoch in range(self.n_epochs):
            perm = rng.permutation(n)
            epoch_loss = 0.0

            for idx in perm:
                u, i, r = int(u_arr[idx]), int(i_arr[idx]), float(r_arr[idx])
                pred = mu + b_u[u] + b_i[i] + np.dot(P[u], Q[i])
                err = r - pred
                epoch_loss += err ** 2

                # SGD updates
                b_u[u] += lr * (err - reg * b_u[u])
                b_i[i] += lr * (err - reg * b_i[i])
                P[u] += lr * (err * Q[i] - reg * P[u])
                Q[i] += lr * (err * P[u] - reg * Q[i])

            if (epoch + 1) % 5 == 0:
                rmse = np.sqrt(epoch_loss / n)
                logger.debug("SVD epoch %d/%d — RMSE: %.4f", epoch + 1, self.n_epochs, rmse)

        self._P, self._Q, self._b_u, self._b_i = P, Q, b_u, b_i

    # ------------------------------------------------------------------

    def recommend(
        self,
        user_id: Any,
        train: pd.DataFrame,
        n: int = 10,
        exclude_seen: bool = True,
    ) -> List[int]:
        self._assert_fitted()

        if user_id not in self._user_idx:
            if self._fallback is not None and self._fallback._fitted:
                return self._fallback.recommend(user_id, train, n, exclude_seen)
            return []

        u = self._user_idx[user_id]
        scores = (
            self._mu
            + self._b_u[u]
            + self._b_i
            + self._P[u] @ self._Q.T
        )

        order = np.argsort(-scores)
        ranked_ids = self._item_ids[order]
        ranked_scores = scores[order]

        if exclude_seen:
            seen = self._seen_items(user_id, train)
            mask = np.array([mid not in seen for mid in ranked_ids])
            ranked_ids = ranked_ids[mask]

        return ranked_ids[:n].tolist()
