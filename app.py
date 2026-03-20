"""
app.py — Flask web application for the Movie Recommendation System
Run:  python app.py
"""

import os
import json
from flask import Flask, render_template, request, jsonify
from recommender import recommend, all_titles

# ── Flask setup ──────────────────────────────
app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False


# ── Routes ───────────────────────────────────

@app.route("/")
def index():
    """Serve the main search page."""
    return render_template("index.html")


@app.route("/recommend", methods=["POST"])
def get_recommendations():
    """
    POST /recommend
    Body (JSON): { "title": "Inception", "top_n": 8 }
    Returns JSON with matched title, warning, and list of recommendations.
    """
    data = request.get_json(force=True, silent=True) or {}
    movie_title = data.get("title", "").strip()
    top_n = min(int(data.get("top_n", 8)), 20)   # Cap at 20

    if not movie_title:
        return jsonify({"error": "Please enter a movie title."}), 400

    result = recommend(movie_title, top_n=top_n)
    return jsonify(result)


@app.route("/titles")
def titles():
    """Return all movie titles (used for autocomplete)."""
    return jsonify(all_titles())


# ── Entry point ───────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
    print(f"\n🎬  Movie Recommender running on  http://127.0.0.1:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=debug)
