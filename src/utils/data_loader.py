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
