"""
recommender.py — Core recommendation engine
Uses TF-IDF + Cosine Similarity to suggest movies similar to a given title.
"""

import os
import numpy as np
import pandas as pd
from difflib import get_close_matches
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ─────────────────────────────────────────────
#  1. Load & clean the dataset
# ─────────────────────────────────────────────

def load_movies(csv_path: str) -> pd.DataFrame:
    """Load the movies CSV and clean it."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)

    # Standardise column names
    df.columns = df.columns.str.strip().str.lower()

    # Drop duplicates based on title (case-insensitive)
    df["title_lower"] = df["title"].str.strip().str.lower()
    df = df.drop_duplicates(subset="title_lower").reset_index(drop=True)

    # Fill any missing text fields with an empty string
    text_cols = ["genre", "cast", "director", "tagline"]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].fillna("").str.strip()

    return df


# ─────────────────────────────────────────────
#  2. Build the TF-IDF feature matrix
# ─────────────────────────────────────────────

def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Concatenate text features and compute a TF-IDF matrix.
    Each movie becomes a single text blob; similarity is computed on that.
    """
    # Give director / cast extra weight by repeating them
    df["features"] = (
        df["genre"] + " "
        + df["cast"] + " " + df["cast"] + " "          # cast  ×2
        + df["director"] + " " + df["director"] + " "  # director ×2
        + df["tagline"]
    )

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(df["features"])

    # Pre-compute full cosine-similarity matrix (fast enough for ~100 movies)
    similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

    return similarity_matrix


# ─────────────────────────────────────────────
#  3. Fuzzy title matching
# ─────────────────────────────────────────────

def find_best_match(user_input: str, titles: list[str], n: int = 1, cutoff: float = 0.4) -> str | None:
    """
    Return the closest movie title to *user_input*.
    Uses difflib for case-insensitive fuzzy matching.
    Returns None if no match is found above *cutoff*.
    """
    user_input_lower = user_input.strip().lower()
    titles_lower = [t.lower() for t in titles]

    matches = get_close_matches(user_input_lower, titles_lower, n=n, cutoff=cutoff)
    if not matches:
        return None

    # Map back to original casing
    best_lower = matches[0]
    original_index = titles_lower.index(best_lower)
    return titles[original_index]


# ─────────────────────────────────────────────
#  4. Get recommendations
# ─────────────────────────────────────────────

def get_recommendations(
    user_input: str,
    df: pd.DataFrame,
    similarity_matrix: np.ndarray,
    top_n: int = 8,
) -> dict:
    """
    Given a movie title entered by the user, return a dict with:
      - matched_title : the exact title we found (after fuzzy match)
      - suggestions   : list of dicts with recommended movies
      - warning       : non-empty string if we used a fuzzy-matched title
    """
    titles = df["title"].tolist()
    matched_title = find_best_match(user_input, titles)

    if matched_title is None:
        return {
            "matched_title": None,
            "suggestions": [],
            "warning": f"No close match found for \"{user_input}\". Please try another title.",
        }

    warning = ""
    if matched_title.lower() != user_input.strip().lower():
        warning = f'Did you mean "{matched_title}"?'

    # Locate the matched movie in the dataframe
    idx = df.index[df["title"] == matched_title][0]

    # Sort all other movies by similarity score (descending)
    scores = list(enumerate(similarity_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    # Skip the movie itself (score == 1.0) and take top_n
    recommendations = []
    for i, score in scores[1 : top_n + 1]:
        row = df.iloc[i]
        recommendations.append(
            {
                "title": row["title"],
                "genre": row["genre"],
                "director": row["director"],
                "cast": row["cast"],
                "tagline": row["tagline"],
                "score": round(float(score), 4),
            }
        )

    return {
        "matched_title": matched_title,
        "suggestions": recommendations,
        "warning": warning,
    }


# ─────────────────────────────────────────────
#  Module-level singleton (loaded once at startup)
# ─────────────────────────────────────────────

_CSV_PATH = os.path.join(os.path.dirname(__file__), "movies.csv")
_df: pd.DataFrame | None = None
_sim: np.ndarray | None = None


def _ensure_loaded():
    global _df, _sim
    if _df is None or _sim is None:
        _df = load_movies(_CSV_PATH)
        _sim = build_feature_matrix(_df)


def recommend(movie_title: str, top_n: int = 8) -> dict:
    """Public API used by the Flask app."""
    _ensure_loaded()
    return get_recommendations(movie_title, _df, _sim, top_n)


def all_titles() -> list[str]:
    """Return sorted list of all movie titles (for autocomplete)."""
    _ensure_loaded()
    return sorted(_df["title"].tolist())
