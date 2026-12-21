
import os
import pickle
import requests
import numpy as np
import pandas as pd
import streamlit as st

from scipy.sparse import issparse
from functools import lru_cache
from dotenv import load_dotenv

load_dotenv()

TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMG = "https://image.tmdb.org/t/p/w500"

def get_api_key():
    try:
        key = st.secrets.get("TMDB_API_KEY")
        if key:
            return key
    except Exception:
        pass

    key = os.getenv("TMDB_API_KEY")

    if not key:
        raise RuntimeError(
            "TMDB_API_KEY is missing. "
            "Add it to .env or Streamlit Secrets."
        )

    return key

TMDB_API_KEY = get_api_key()



BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource
def load_models():
    with open(os.path.join(BASE_DIR, "df.pkl"), "rb") as f:
        df = pickle.load(f)

    with open(os.path.join(BASE_DIR, "indices.pkl"), "rb") as f:
        indices = pickle.load(f)

    with open(os.path.join(BASE_DIR, "tfidf_matrix.pkl"), "rb") as f:
        matrix = pickle.load(f)

    with open(os.path.join(BASE_DIR, "tfidf.pkl"), "rb") as f:
        vectorizer = pickle.load(f)

    if not isinstance(df, pd.DataFrame) or "title" not in df.columns:
        raise ValueError("df.pkl must contain a DataFrame with a title column.")

    if isinstance(indices, dict):
        mapping = indices
    else:
        mapping = dict(indices.items())

    mapping = {str(k).strip().lower(): int(v) for k, v in mapping.items()}

    if matrix.shape[0] != len(df):
        raise ValueError("TF-IDF matrix and movie dataset have different sizes.")

    return df, mapping, matrix, vectorizer


def tmdb_get(path, params=None):
    if not TMDB_API_KEY:
        raise RuntimeError("TMDB API key is missing.")

    query = dict(params or {})
    query["api_key"] = TMDB_API_KEY

    response = requests.get(
        f"{TMDB_BASE}{path}",
        params=query,
        timeout=25
    )
    response.raise_for_status()
    return response.json()


def image_url(path):
    return f"{TMDB_IMG}{path}" if path else None


def make_cards(results, limit=20):
    cards = []

    for movie in (results or [])[:limit]:
        cards.append({
            "tmdb_id": int(movie["id"]),
            "title": movie.get("title") or movie.get("name") or "",
            "poster_url": image_url(movie.get("poster_path")),
            "release_date": movie.get("release_date"),
            "vote_average": movie.get("vote_average")
        })

    return cards


def get_home(category="popular", limit=24):
    if category == "trending":
        data = tmdb_get("/trending/movie/day", {"language": "en-US"})
    elif category in {"popular", "top_rated", "upcoming", "now_playing"}:
        data = tmdb_get(
            f"/movie/{category}",
            {"language": "en-US", "page": 1}
        )
    else:
        raise ValueError("Invalid movie category.")

    return make_cards(data.get("results", []), limit)


def search_movies(query, page=1):
    return tmdb_get(
        "/search/movie",
        {
            "query": query,
            "include_adult": "false",
            "language": "en-US",
            "page": page
        }
    )


def get_movie_details(movie_id):
    data = tmdb_get(f"/movie/{movie_id}", {"language": "en-US"})

    return {
        "tmdb_id": int(data["id"]),
        "title": data.get("title") or "",
        "overview": data.get("overview"),
        "release_date": data.get("release_date"),
        "poster_url": image_url(data.get("poster_path")),
        "backdrop_url": image_url(data.get("backdrop_path")),
        "genres": data.get("genres", []) or []
    }


def tfidf_recommend(title, top_n=10):
    df, mapping, matrix, _ = load_models()

    key = str(title).strip().lower()

    if key not in mapping:
        raise ValueError(f"Movie not found in local dataset: {title}")

    idx = mapping[key]

    if idx < 0 or idx >= len(df):
        raise ValueError("Invalid movie index.")

    query_vector = matrix[idx]

    scores = matrix.dot(query_vector.T)

    if issparse(scores):
        scores = scores.toarray().ravel()
    else:
        scores = np.asarray(scores).ravel()

    order = np.argsort(-scores)

    results = []

    for i in order:
        if int(i) == int(idx):
            continue

        results.append({
            "title": str(df.iloc[int(i)]["title"]),
            "score": float(scores[int(i)])
        })

        if len(results) >= top_n:
            break

    return results


def search_first(query):
    results = search_movies(query).get("results", [])
    return results[0] if results else None


def get_genre_recommendations(movie_id, limit=18):
    details = get_movie_details(movie_id)

    if not details["genres"]:
        return []

    genre_id = details["genres"][0]["id"]

    data = tmdb_get(
        "/discover/movie",
        {
            "with_genres": genre_id,
            "language": "en-US",
            "sort_by": "popularity.desc",
            "page": 1
        }
    )

    cards = make_cards(data.get("results", []), limit)

    return [m for m in cards if m["tmdb_id"] != movie_id]


def get_search_bundle(query, tfidf_top_n=12, genre_limit=12):
    best = search_first(query)

    if not best:
        raise ValueError(f"No movie found for: {query}")

    details = get_movie_details(int(best["id"]))

    try:
        recommendations = tfidf_recommend(details["title"], tfidf_top_n)
    except (ValueError, IndexError, KeyError):
        try:
            recommendations = tfidf_recommend(query, tfidf_top_n)
        except (ValueError, IndexError, KeyError):
            recommendations = []

    tfidf_items = []

    for item in recommendations:
        try:
            match = search_first(item["title"])
            tmdb = None

            if match:
                tmdb = {
                    "tmdb_id": int(match["id"]),
                    "title": match.get("title") or item["title"],
                    "poster_url": image_url(match.get("poster_path")),
                    "release_date": match.get("release_date"),
                    "vote_average": match.get("vote_average")
                }

            tfidf_items.append({
                "title": item["title"],
                "score": item["score"],
                "tmdb": tmdb
            })
        except requests.RequestException:
            tfidf_items.append({
                "title": item["title"],
                "score": item["score"],
                "tmdb": None
            })

    genre_recs = get_genre_recommendations(
        details["tmdb_id"], genre_limit
    )

    return {
        "query": query,
        "movie_details": details,
        "tfidf_recommendations": tfidf_items,
        "genre_recommendations": genre_recs
    }

