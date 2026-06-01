import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from difflib import get_close_matches


def load_data():
    movies = pd.read_csv("movies.csv").drop_duplicates(subset="title").reset_index(drop=True)
    ratings = pd.read_csv("ratings.csv")
    return movies, ratings


# ── Fuzzy Title Matching ─────────────────────────────────────────────────────

def fuzzy_find(title: str, movies: pd.DataFrame):
    titles = movies["title"].tolist()
    lower_map = {t.lower(): t for t in titles}
    if title.lower() in lower_map:
        return lower_map[title.lower()]
    matches = get_close_matches(title.lower(), list(lower_map.keys()), n=1, cutoff=0.35)
    if matches:
        return lower_map[matches[0]]
    for t in titles:
        if title.lower() in t.lower() or t.lower() in title.lower():
            return t
    return None


# ── Content-Based Model (Weighted TF-IDF) ───────────────────────────────────

def build_content_model(movies: pd.DataFrame):
    df = movies.copy()
    # Repeat genres 3x and mood 2x to boost their weight in similarity
    df["features"] = (
        df["genres"].str.replace("|", " ") + " " +
        df["genres"].str.replace("|", " ") + " " +
        df["genres"].str.replace("|", " ") + " " +
        df["mood"] + " " + df["mood"] + " " +
        df["description"] + " " +
        df["cast"] + " " +
        df["director"]
    )
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    matrix = tfidf.fit_transform(df["features"])
    return cosine_similarity(matrix)


def content_recommend(title: str, movies: pd.DataFrame, sim: np.ndarray, n: int = 5):
    matched = fuzzy_find(title, movies)
    if not matched:
        return None, f"No movie found matching '{title}'."
    idx = movies[movies["title"] == matched].index[0]
    scores = sorted(enumerate(sim[idx]), key=lambda x: x[1], reverse=True)[1:n + 1]
    results = [(movies["title"].iloc[i], round(float(s), 3)) for i, s in scores]
    return matched, results


# ── Collaborative Model (SVD Matrix Factorization) ───────────────────────────

def build_collab_model(ratings: pd.DataFrame, n_components: int = 20):
    # Mean-center ratings per user to remove user bias
    matrix = ratings.pivot(index="movie_id", columns="user_id", values="rating")
    user_means = matrix.mean(axis=0)
    matrix_centered = matrix.subtract(user_means, axis=1).fillna(0)

    svd = TruncatedSVD(n_components=min(n_components, min(matrix_centered.shape) - 1), random_state=42)
    latent = svd.fit_transform(matrix_centered)
    latent_norm = normalize(latent)                  # L2-normalize for cosine similarity
    collab_sim = cosine_similarity(latent_norm)      # movie × movie similarity in latent space
    return collab_sim, matrix.index.tolist()         # return similarity matrix + ordered movie_ids


def collab_recommend(title: str, movies: pd.DataFrame, collab_sim: np.ndarray,
                     collab_movie_ids: list, n: int = 5):
    matched = fuzzy_find(title, movies)
    if not matched:
        return None, f"No movie found matching '{title}'."
    movie_id = movies[movies["title"] == matched]["movie_id"].values[0]
    if movie_id not in collab_movie_ids:
        return matched, None   # signal fallback needed
    idx = collab_movie_ids.index(movie_id)
    scores = sorted(enumerate(collab_sim[idx]), key=lambda x: x[1], reverse=True)[1:n + 1]
    results = []
    for i, s in scores:
        mid = collab_movie_ids[i]
        row = movies[movies["movie_id"] == mid]
        if not row.empty:
            results.append((row["title"].values[0], round(float(s), 3)))
    return matched, results


# ── Hybrid Recommender (Content + Collaborative) ─────────────────────────────

def hybrid_recommend(title: str, movies: pd.DataFrame,
                     content_sim: np.ndarray,
                     collab_sim: np.ndarray, collab_movie_ids: list,
                     n: int = 5, content_weight: float = 0.4, collab_weight: float = 0.6):
    matched = fuzzy_find(title, movies)
    if not matched:
        return None, f"No movie found matching '{title}'."

    idx_content = movies[movies["title"] == matched].index[0]
    movie_id = movies[movies["title"] == matched]["movie_id"].values[0]

    content_scores = {i: s for i, s in enumerate(content_sim[idx_content])}

    has_collab = movie_id in collab_movie_ids
    if has_collab:
        idx_collab = collab_movie_ids.index(movie_id)
        collab_scores_raw = {collab_movie_ids[i]: s for i, s in enumerate(collab_sim[idx_collab])}
    else:
        collab_weight = 0.0
        content_weight = 1.0

    combined = {}
    for i, row in movies.iterrows():
        if row["title"] == matched:
            continue
        c_score = content_scores.get(i, 0.0)
        if has_collab:
            col_score = collab_scores_raw.get(row["movie_id"], 0.0)
        else:
            col_score = 0.0
        combined[i] = content_weight * c_score + collab_weight * col_score

    top = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:n]
    results = [(movies["title"].iloc[i], round(s, 3)) for i, s in top]
    return matched, results
