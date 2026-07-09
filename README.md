# Bollywood Song Recommendation System

A content-based recommendation system that suggests Bollywood songs based on
**genre, mood, singer, music director, and era** — no user ratings needed.

## How It Works

1. **Dataset** (`data/bollywood_songs.csv`) — 60 popular Bollywood songs with
   metadata: song, movie, singer, music director, genre, mood, era, year.
2. **Feature engineering** — each song's metadata is combined into a text
   "soup" (genre + mood weighted higher, since they define the vibe of a song).
3. **TF-IDF vectorization** — converts the soup into numeric vectors.
4. **Cosine similarity** — measures how close two songs are in that vector space.
5. Given any song, the system returns the top-N most similar songs.

## Files

| File | Purpose |
|---|---|
| `data/bollywood_songs.csv` | Song dataset |
| `recommender.py` | Core recommendation engine (`BollywoodRecommender` class) |
| `main.py` | Interactive command-line interface |
| `README.md` | This file |

## Setup

```bash
pip install pandas scikit-learn
```

## Usage

### Option 1: Interactive CLI
```bash
python3 main.py
```
Menu options:
1. Get recommendations from a song name
2. Browse/filter by genre, mood, or era
3. List all songs in the dataset
4. Exit

### Option 2: Use as a Python module
```python
from recommender import BollywoodRecommender

rec = BollywoodRecommender("data/bollywood_songs.csv")

# Recommend similar songs
recs, matched_song = rec.recommend("Tum Hi Ho", top_n=5)
print(recs)

# Filter by genre/mood/era directly
results = rec.recommend_by_filters(genre="Dance", mood="Energetic")
print(results)
```

## Example Output

```
Because you liked: Tum Hi Ho

              song              movie        singer    genre mood   era  similarity
 Agar Tum Saath Ho            Tamasha  Arijit Singh Romantic  Sad 2010s       0.903
     Channa Mereya Ae Dil Hai Mushkil  Arijit Singh Romantic  Sad 2010s       0.902
...
```

## Extending This Project

Ideas to take this further for a college/portfolio project:
- **Bigger dataset**: scrape/collect 500+ songs (Kaggle has Bollywood datasets)
- **Audio features**: add tempo, key, danceability via Spotify API (audio-based similarity)
- **Collaborative filtering**: add a user-song rating matrix and use matrix
  factorization (SVD) alongside this content-based model (hybrid system)
- **Web interface**: wrap this in a Streamlit or Flask app for a live demo
- **Lyrics-based similarity**: use sentence embeddings on lyrics text instead
  of just tags

## Notes on the Dataset

The included CSV is a hand-curated sample of 60 well-known songs spanning the
1960s–2020s for demonstration. For a real submission, consider expanding it
with a larger dataset (e.g. from Kaggle: "Bollywood Songs Dataset") for more
robust and varied recommendations.
