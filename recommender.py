"""
Bollywood Song Recommendation System
-------------------------------------
Content-based filtering using: genre, mood, singer, era (music_director included too).
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class BollywoodRecommender:
    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path)
        self.df["song_norm"] = self.df["song"].str.strip().str.lower()
        self._build_model()

    def _build_model(self):
        self.df["soup"] = (
            (self.df["genre"] + " ") * 3
            + (self.df["mood"] + " ") * 3
            + (self.df["singer"].str.replace(" ", "_") + " ") * 2
            + (self.df["music_director"].str.replace(" ", "_") + " ")
            + (self.df["era"] + " ") * 2
        )

        self.vectorizer = TfidfVectorizer()
        self.feature_matrix = self.vectorizer.fit_transform(self.df["soup"])
        self.similarity_matrix = cosine_similarity(self.feature_matrix)

    def recommend(self, song_name: str, top_n: int = 5):
        song_name_norm = song_name.strip().lower()
        matches = self.df[self.df["song_norm"] == song_name_norm]

        if matches.empty:
            matches = self.df[self.df["song_norm"].str.contains(song_name_norm, na=False)]
            if matches.empty:
                return None, f"Song '{song_name}' not found in dataset."

        idx = matches.index[0]
        sim_scores = list(enumerate(self.similarity_matrix[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = [s for s in sim_scores if s[0] != idx][:top_n]

        recs = self.df.iloc[[i for i, _ in sim_scores]][
            ["song", "movie", "singer", "genre", "mood", "era"]
        ].copy()
        recs["similarity"] = [round(score, 3) for _, score in sim_scores]

        matched_song = self.df.loc[idx, "song"]
        return recs.reset_index(drop=True), matched_song

    def recommend_by_filters(self, genre=None, mood=None, era=None, top_n: int = 5):
        result = self.df.copy()
        if genre:
            result = result[result["genre"].str.lower() == genre.lower()]
        if mood:
            result = result[result["mood"].str.lower() == mood.lower()]
        if era:
            result = result[result["era"].str.lower() == era.lower()]
        return result[["song", "movie", "singer", "genre", "mood", "era"]].head(top_n).reset_index(drop=True)

    def list_songs(self):
        return self.df[["song", "movie", "singer", "genre", "mood", "era"]]


if __name__ == "__main__":
    rec = BollywoodRecommender("data/bollywood_songs.csv")

    print("=" * 60)
    print("Sample run: Recommendations for 'Tum Hi Ho'")
    print("=" * 60)
    recs, matched = rec.recommend("Tum Hi Ho", top_n=5)
    print(f"Because you liked: {matched}\n")
    print(recs.to_string(index=False))