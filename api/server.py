"""
Recommendation API — Stretch Goal
====================================

A lightweight REST API that serves recommendations from pre-trained models.

Since FastAPI is unavailable in this environment, this uses Python's built-in
http.server module with a JSON handler.

Endpoints:
  GET /recommend?user_id=<id>&n=<count>&model=<name>
  GET /similar?movie_id=<id>&n=<count>
  GET /models
  GET /health

Run:
  python api/server.py
"""

from __future__ import annotations

import json
import logging
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).parent.parent))

logger = logging.getLogger("api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ---------------------------------------------------------------------------
# Model registry — lazy-loaded on first request
# ---------------------------------------------------------------------------

_MODELS = {}
_LOADED = False


def _load_models():
    global _LOADED
    if _LOADED:
        return

    logger.info("Loading models …")
    import pandas as pd
    from src.utils.data_loader import load_movielens
    from src.utils.splitter import temporal_split
    from src.recommenders.popularity import PopularityRecommender
    from src.recommenders.content_based import ContentBasedRecommender
    from src.recommenders.collaborative import ItemItemCF, SVDRecommender
    from src.recommenders.hybrid import HybridRecommender

    dataset = load_movielens("data", "ml-latest-small")
    split = temporal_split(dataset.ratings, test_frac=0.2)
    train = split.train

    _MODELS["movies"] = dataset.movies
    _MODELS["train"] = train

    pop = PopularityRecommender()
    pop.fit(train)
    _MODELS["popularity"] = pop

    cb = ContentBasedRecommender(movies=dataset.movies, tags=dataset.tags, fallback=pop)
    cb.fit(train)
    _MODELS["content"] = cb

    iicf = ItemItemCF(k=30, min_common_users=3, fallback=pop)
    iicf.fit(train)
    _MODELS["itemitem"] = iicf

    svd = SVDRecommender(n_factors=50, n_epochs=20, fallback=pop)
    svd.fit(train)
    _MODELS["svd"] = svd

    hybrid = HybridRecommender(cf_model=svd, cb_model=cb, alpha=0.7)
    hybrid.fit(train)
    _MODELS["hybrid"] = hybrid

    _LOADED = True
    logger.info("All models loaded.")


def _get_movie_info(movie_id: int) -> dict:
    movies = _MODELS.get("movies")
    if movies is None:
        return {"movieId": movie_id}
    row = movies[movies["movieId"] == movie_id]
    if len(row) == 0:
        return {"movieId": movie_id}
    r = row.iloc[0]
    return {
        "movieId": int(r["movieId"]),
        "title": r["title"],
        "genres": r["genres"].split("|"),
    }


# ---------------------------------------------------------------------------
# Request handler
# ---------------------------------------------------------------------------

class RecommendHandler(BaseHTTPRequestHandler):

    def log_message(self, format, *args):
        logger.info("%s - %s", self.address_string(), format % args)

    def do_GET(self):
        _load_models()
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        if parsed.path == "/health":
            self._json({"status": "ok", "models_loaded": _LOADED})

        elif parsed.path == "/models":
            model_names = [k for k in _MODELS if k not in ("movies", "train")]
            self._json({"available_models": model_names})

        elif parsed.path == "/recommend":
            user_id = int(params.get("user_id", [0])[0])
            n = min(int(params.get("n", [10])[0]), 50)
            model_name = params.get("model", ["svd"])[0]

            if model_name not in _MODELS:
                self._error(400, f"Unknown model '{model_name}'. "
                                 f"Available: {list(_MODELS.keys())}")
                return

            model = _MODELS[model_name]
            train = _MODELS["train"]
            recs = model.recommend(user_id, train, n)
            self._json({
                "user_id": user_id,
                "model": model_name,
                "recommendations": [_get_movie_info(m) for m in recs],
            })

        elif parsed.path == "/similar":
            movie_id = int(params.get("movie_id", [0])[0])
            n = min(int(params.get("n", [10])[0]), 50)
            iicf = _MODELS.get("itemitem")
            if iicf is None:
                self._error(503, "Model not loaded")
                return
            sims = iicf.similar_items(movie_id, n)
            self._json({
                "movie": _get_movie_info(movie_id),
                "similar": [
                    {**_get_movie_info(mid), "similarity": round(sim, 4)}
                    for mid, sim in sims
                ],
            })

        else:
            self._error(404, "Not found")

    def _json(self, data: dict, status: int = 200):
        body = json.dumps(data, indent=2).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str):
        self._json({"error": message}, status=status)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(host: str = "0.0.0.0", port: int = 8000):
    server = HTTPServer((host, port), RecommendHandler)
    logger.info("Recommendation API listening on http://%s:%d", host, port)
    logger.info("Endpoints:")
    logger.info("  GET /health")
    logger.info("  GET /models")
    logger.info("  GET /recommend?user_id=1&n=10&model=svd")
    logger.info("  GET /similar?movie_id=1&n=10")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down.")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    run(port=port)
