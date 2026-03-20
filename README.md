# 🎬 CineMatch — Movie Recommendation System

A content-based movie recommender built with **Python**, **scikit-learn**, and **Flask**.
Type any movie title (even if misspelled!) and get 8 similar movies in under a second.

---

## ✨ Features

| Feature | Detail |
|---|---|
| **Dataset** | 100+ hand-picked movies in `movies.csv` |
| **Fuzzy matching** | Typos and near-matches handled via `difflib` |
| **TF-IDF vectorization** | Genre, cast, director & tagline → numerical vectors |
| **Cosine Similarity** | Finds the closest movies in feature space |
| **Web UI** | Clean, dark Flask interface with autocomplete |
| **REST API** | `POST /recommend` — easy to extend or consume |

---

## 🗂 Project Structure

```
movie-recommender/
├── app.py            # Flask application & routes
├── recommender.py    # Core ML engine (TF-IDF + Cosine Similarity)
├── movies.csv        # Dataset (100+ movies)
├── requirements.txt  # Python dependencies
├── templates/
│   └── index.html    # Frontend (dark cinematic UI)
└── README.md
```

---

## 🚀 Quick Start

### 1 — Clone / download

```bash
git clone https://github.com/YOUR_USERNAME/movie-recommender.git
cd movie-recommender
```

### 2 — Create a virtual environment (recommended)

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### 4 — Run the app

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## 🔌 REST API

### `POST /recommend`

```json
// Request
{ "title": "Inception", "top_n": 8 }

// Response
{
  "matched_title": "Inception",
  "warning": "",
  "suggestions": [
    {
      "title": "The Dark Knight",
      "genre": "Action Crime Drama",
      "director": "Christopher Nolan",
      "cast": "Christian Bale Heath Ledger Aaron Eckhart",
      "tagline": "Why so serious?",
      "score": 0.7321
    },
    ...
  ]
}
```

### `GET /titles`

Returns a sorted JSON array of all movie titles (used for autocomplete).

---

## ⚙️ How It Works

```
User Input
    │
    ▼
Fuzzy Matching (difflib)          ← handles typos like "Incpetion" → "Inception"
    │
    ▼
TF-IDF Vectorisation              ← converts genre + cast + director + tagline
    │                                into numerical feature vectors
    ▼
Cosine Similarity Matrix          ← pre-computed at startup for instant queries
    │
    ▼
Top-N Similar Movies              ← sorted by similarity score, returned as JSON
```

**Why TF-IDF + Cosine Similarity?**

- TF-IDF down-weights common words (e.g. "the", "a") and up-weights distinctive ones  
- Cosine Similarity measures the *angle* between two vectors — immune to vector length differences  
- Together they reliably surface movies that share directors, actors, genres, and themes

---

## 🧩 Extending the Project

- **Add more movies** — just append rows to `movies.csv`  
- **Add a `year` or `rating` column** — include it in the features string in `recommender.py`  
- **Deploy to Heroku / Render** — add a `Procfile` with `web: python app.py`  
- **Swap the UI** — the `/recommend` endpoint is framework-agnostic; call it from React, Streamlit, etc.

---

## 📦 Dependencies

| Library | Purpose |
|---|---|
| `flask` | Web framework |
| `pandas` | Data loading and cleaning |
| `numpy` | Numerical operations |
| `scikit-learn` | TF-IDF vectorizer + cosine similarity |

---

## 📄 License

MIT — free to use, modify, and share.
