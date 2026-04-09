import streamlit as st
import pandas as pd
import sys
import os
import datetime

sys.path.append(os.path.abspath(".."))

import recommender.hybrid_recommender as hr
import recommender.mood_recommender as mr
from recommender.history_manager import add_to_history, get_recent_history

st.set_page_config(page_title="🎶 AI Music Recommender", layout="wide")

DATA_PATH = os.path.join("..", "data", "processed_music_dataset2.csv")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

st.title("🎵 AI Music Recommendation System")

# Ensure session state variables
if "playing_song_idx" not in st.session_state:
    st.session_state["playing_song_idx"] = None
if "search_query" not in st.session_state:
    st.session_state["search_query"] = ""

# ---------------- TOP: SEARCH SECTION ----------------
st.subheader("🔍 Search & Filter")
col1, col2, col3 = st.columns([2, 1, 1])
with col1:
    search_term = st.text_input("Search for a song or artist", st.session_state["search_query"])
with col2:
    genre_filter = st.selectbox("Genre", ["All"] + sorted(df['track_genre'].unique().tolist()))
with col3:
    sort_by = st.selectbox("Sort By", ["Popularity", "Danceability", "Energy"])

if search_term or genre_filter != "All":
    st.write("### 🔎 Search Results")
    mask = pd.Series([True]*len(df))
    if search_term:
        mask = mask & (df['track_name'].str.contains(search_term, case=False, na=False) | df['artists'].str.contains(search_term, case=False, na=False))
    if genre_filter != "All":
        mask = mask & (df['track_genre'] == genre_filter)
        
    filtered_df = df[mask].sort_values(by=sort_by.lower(), ascending=False).head(10)
    
    if len(filtered_df) == 0:
        st.write("No songs found.")
    else:
        for idx, row in filtered_df.iterrows():
            col_a, col_b = st.columns([4, 1])
            with col_a:
                st.write(f"**{row['track_name']}** - {row['artists']} | Genre: {row['track_genre']}")
            with col_b:
                if st.button("▶️ Play", key=f"play_search_{idx}"):
                    st.session_state["playing_song_idx"] = idx
                    add_to_history(row['track_name'], row['artists'], idx)
                    st.rerun()

st.divider()

# ---------------- CENTER: PLAYER ----------------
if st.session_state["playing_song_idx"] is not None:
    idx = st.session_state["playing_song_idx"]
    playing_row = df.iloc[idx]
    
    st.header(f"🎧 Now Playing: {playing_row['track_name']}")
    st.write(f"**Artist**: {playing_row['artists']} | **Genre**: {playing_row['track_genre']}")
    
    # Dummy audio for demonstration
    st.audio("https://www.soundhelix.com/examples/mp3/SoundHelix-Song-1.mp3", format="audio/mp3")
    
    st.divider()
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🎧 Next Songs For You")
        next_songs = hr.recommend_next_songs(idx)
        for r in next_songs:
            subcol_a, subcol_b = st.columns([3, 1])
            with subcol_a:
                st.write(f"{r[0]} - {r[1]}")
            with subcol_b:
                if st.button("▶️ Play", key=f"play_next_{r[3]}"):
                    st.session_state["playing_song_idx"] = r[3]
                    add_to_history(r[0], r[1], r[3])
                    st.rerun()
                    
    with col2:
        st.subheader("🎤 More from Same Artist")
        similar_artist_songs = hr.recommend_similar_artist(playing_row['artists'])
        for r in similar_artist_songs:
            if r[3] != idx:
                subcol_a, subcol_b = st.columns([3, 1])
                with subcol_a:
                    st.write(f"{r[0]} - {r[1]}")
                with subcol_b:
                    if st.button("▶️ Play", key=f"play_artist_{r[3]}"):
                        st.session_state["playing_song_idx"] = r[3]
                        add_to_history(r[0], r[1], r[3])
                        st.rerun()

st.divider()

# ---------------- BOTTOM: DISCOVER RECOMMENDATIONS ----------------
st.header("💡 Discover More")
discover_mode = st.radio(
    "Choose Recommendation Strategy",
    ["Smart Auto-History", "Time-Aware Pattern", "Mood Based"]
)

if discover_mode == "Smart Auto-History":
    st.write("Recommendations based on your automatic listening history.")
    recent = get_recent_history(limit=5)
    
    if len(recent) < 2:
        st.write("Play a few more songs to get history-based recommendations!")
    else:
        indices = [int(r[3]) for r in recent if r[3] is not None]
        if len(indices) >= 2:
            recs, genre, mood = hr.hybrid_recommend(indices)
            st.write(f"**Detected Genre Preference:** {genre} | **Mood:** {mood}")
            for idx_rec, r in enumerate(recs):
                col_a, col_b = st.columns([4, 1])
                with col_a:
                    st.write(f"🎵 {r[0]} - {r[1]} (Confidence: {round(r[2],2)})")
                with col_b:
                    # In hybrid_recommend, it doesn't currently return the song index in tuple, so we can't easily play it
                    # But if we did, we could add a button. Let's leave just text for now, or you can find the index.
                    pass

elif discover_mode == "Time-Aware Pattern":
    current_hour = datetime.datetime.now().hour
    st.write(f"Recommendations based on your behavior around {current_hour}:00 and time-based clustering.")
    recs = hr.recommend_by_contextual_time()
    
    if len(recs) == 0:
        st.write("Not enough data to find time patterns.")
    else:
        for idx_rec, r in enumerate(recs):
            col_a, col_b = st.columns([4, 1])
            with col_a:
                st.write(f"🎵 {r[0]} - {r[1]}")
            with col_b:
                if len(r) > 3 and r[3] is not None:
                    if st.button("▶️ Play", key=f"play_time_{r[3]}_{idx_rec}"):
                        st.session_state["playing_song_idx"] = r[3]
                        add_to_history(r[0], r[1], r[3])
                        st.rerun()

elif discover_mode == "Mood Based":
    mood = st.selectbox("Select Mock Mood", ["Energetic","Happy","Calm","Sad","Neutral"])
    if st.button("Get Mood Recommendations"):
        recs = mr.recommend_by_mood(mood)
        for r in recs:
            st.write(f"🎵 {r[0]} - {r[1]}")