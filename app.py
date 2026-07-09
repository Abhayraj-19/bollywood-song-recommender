"""
Bollywood Song Recommender - Web App (Streamlit)
Run locally: streamlit run app.py
Deploy free: Streamlit Community Cloud (share.streamlit.io)
"""

import streamlit as st
from recommender import BollywoodRecommender

st.set_page_config(page_title="Bollywood Song Recommender", page_icon="🎵", layout="centered")

st.title("🎵 Bollywood Song Recommender")
st.write("Get similar song recommendations based on genre, mood, singer, and era.")

@st.cache_resource
def load_recommender():
    return BollywoodRecommender("data/bollywood_songs.csv")

rec = load_recommender()

tab1, tab2, tab3 = st.tabs(["🔍 Recommend by Song", "🎚️ Filter by Genre/Mood/Era", "📋 Browse All Songs"])

with tab1:
    st.subheader("Find songs similar to one you like")
    all_songs = sorted(rec.df["song"].tolist())
    song_choice = st.selectbox("Pick a song", all_songs)
    top_n = st.slider("Number of recommendations", min_value=3, max_value=15, value=5)

    if st.button("Get Recommendations", type="primary"):
        recs, matched = rec.recommend(song_choice, top_n=top_n)
        if recs is None:
            st.error(matched)
        else:
            st.success(f"Because you liked: **{matched}**")
            st.dataframe(recs, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Browse songs by filters")
    col1, col2, col3 = st.columns(3)
    with col1:
        genre = st.selectbox("Genre", ["Any"] + sorted(rec.df["genre"].unique().tolist()))
    with col2:
        mood = st.selectbox("Mood", ["Any"] + sorted(rec.df["mood"].unique().tolist()))
    with col3:
        era = st.selectbox("Era", ["Any"] + sorted(rec.df["era"].unique().tolist()))

    genre = None if genre == "Any" else genre
    mood = None if mood == "Any" else mood
    era = None if era == "Any" else era

    results = rec.recommend_by_filters(genre=genre, mood=mood, era=era, top_n=20)
    if results.empty:
        st.info("No songs matched those filters.")
    else:
        st.dataframe(results, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("All songs in dataset")
    st.dataframe(rec.list_songs(), use_container_width=True, hide_index=True)

st.markdown("---")
st.caption("Content-based filtering using TF-IDF + cosine similarity on genre, mood, singer, and era.")