import pandas as pd
import numpy as np
import joblib
import os
from tensorflow.keras.models import load_model
from sklearn.metrics.pairwise import cosine_similarity
from recommender.time_pattern_model import get_time_cluster
from recommender.history_manager import get_recent_history, get_hourly_history
import datetime


DATA_PATH = os.path.join("..", "data", "processed_music_dataset2.csv")

df = pd.read_csv(DATA_PATH)

scaler = joblib.load(os.path.join("..", "models", "scaler.pkl"))
model = load_model(os.path.join("..", "models", "transformer_model.h5"))

feature_cols = [
    'danceability','energy','loudness','speechiness',
    'acousticness','instrumentalness','liveness','valence','tempo'
]

X_scaled = scaler.transform(df[feature_cols])


def detect_user_genre(song_indices):
    return df.iloc[song_indices]['track_genre'].value_counts().idxmax()


def detect_user_mood(song_indices):

    songs = df.iloc[song_indices]

    avg_energy = songs['energy'].mean()
    avg_valence = songs['valence'].mean()
    avg_tempo = songs['tempo'].mean()

    if avg_energy > 0.7 and avg_tempo > 0.6:
        return "Energetic"
    elif avg_energy < 0.4:
        return "Calm"
    elif avg_valence > 0.6:
        return "Happy"
    elif avg_valence < 0.3:
        return "Sad"
    else:
        return "Neutral"


def pad_sequence(song_indices, length=5):

    seq = song_indices[-length:]

    if len(seq) < length:
        seq = [seq[0]]*(length-len(seq)) + seq

    seq = np.clip(seq, 0, 73608).tolist()
    return np.array([seq])


def hybrid_recommend(song_indices):

    sequence = pad_sequence(song_indices)

    pred = model.predict(sequence)

    transformer_cluster = np.argmax(pred)
    transformer_score = float(np.max(pred))

    time_cluster = get_time_cluster()

    if time_cluster is not None:
        cluster = int(0.6 * transformer_cluster + 0.4 * time_cluster)
    else:
        cluster = transformer_cluster

    preferred_genre = detect_user_genre(song_indices)
    user_mood = detect_user_mood(song_indices)

    last_song = song_indices[-1]
    input_artist = df.iloc[last_song]['artists']

    cluster_df = df[df['cluster'] == cluster]
    cluster_df = cluster_df[cluster_df['track_genre'] == preferred_genre]

    if len(cluster_df) < 5:
        cluster_df = df[df['track_genre'] == preferred_genre]

    if len(cluster_df) == 0:
        return [], preferred_genre, user_mood

    song_vector = X_scaled[last_song].reshape(1,-1)
    cluster_vectors = X_scaled[cluster_df.index]

    similarity = cosine_similarity(song_vector, cluster_vectors)[0]

    results = []

    for i, sim in enumerate(similarity):

        song = cluster_df.iloc[i]

        fuzzy = 1 if song['mood'] == user_mood else 0
        artist_match = 1 if song['artists'] == input_artist else 0

        score = (
            0.4*sim +
            0.3*transformer_score +
            0.2*fuzzy +
            0.1*artist_match
        )

        results.append((song['track_name'], song['artists'], score))

    results.sort(key=lambda x: x[2], reverse=True)

    return results[:10], preferred_genre, user_mood


def recommend_by_time():

    cluster = get_time_cluster()

    if cluster is None:
        return []

    cluster_df = df[df["cluster"] == cluster]

    if len(cluster_df) == 0:
        return []

    vectors = X_scaled[cluster_df.index]

    base_vector = vectors.mean(axis=0).reshape(1,-1)

    similarity = cosine_similarity(base_vector, vectors)[0]

    results = []

    for i, sim in enumerate(similarity):
        song = cluster_df.iloc[i]
        results.append((song['track_name'], song['artists'], sim, cluster_df.index[i]))

    results.sort(key=lambda x: x[2], reverse=True)

    return results[:10]


def recommend_next_songs(song_index):
    # Sequential Recommendation: recommend based on similarity and transformer
    cluster = df.iloc[song_index]['cluster']
    preferred_genre = df.iloc[song_index]['track_genre']
    cluster_df = df[(df['cluster'] == cluster) & (df['track_genre'] == preferred_genre)]
    
    if len(cluster_df) < 5:
        cluster_df = df[df['track_genre'] == preferred_genre]

    if len(cluster_df) == 0:
        return []

    song_vector = X_scaled[song_index].reshape(1,-1)
    cluster_vectors = X_scaled[cluster_df.index]
    similarity = cosine_similarity(song_vector, cluster_vectors)[0]
    
    results = []
    for i, sim in enumerate(similarity):
        if cluster_df.index[i] == song_index: # Skip the playing song itself
            continue
        song = cluster_df.iloc[i]
        results.append((song['track_name'], song['artists'], sim, cluster_df.index[i]))

    results.sort(key=lambda x: x[2], reverse=True)
    return results[:5]


def recommend_similar_artist(artist_name):
    # Recommend songs from same artist
    artist_df = df[df['artists'] == artist_name]
    # Sort by popularity
    artist_df = artist_df.sort_values(by='popularity', ascending=False)
    
    results = []
    for idx, row in artist_df.head(10).iterrows():
        results.append((row['track_name'], row['artists'], row['popularity'], idx))
        
    return results


def recommend_by_contextual_time():
    current_hour = datetime.datetime.now().hour
    # Get hourly history
    recent_hourly = get_hourly_history(current_hour, limit=10)
    
    if len(recent_hourly) == 0:
        # Fallback to general time pattern clustering
        cluster = get_time_cluster()
        if cluster is None:
            return []
        cluster_df = df[df["cluster"] == cluster]
    else:
        # Get embeddings for songs listened at this hour historically
        history_indices = [int(row[3]) for row in recent_hourly if row[3] is not None]
        if not history_indices:
            return recommend_by_time()

        history_vectors = X_scaled[history_indices]
        base_vector = history_vectors.mean(axis=0).reshape(1,-1)

        # find most common genre
        genres = df.loc[history_indices, 'track_genre']
        pref_genre = genres.value_counts().idxmax()
        
        cluster_df = df[df['track_genre'] == pref_genre]
        
        if len(cluster_df) == 0:
             return []

        vectors = X_scaled[cluster_df.index]
        similarity = cosine_similarity(base_vector, vectors)[0]

        results = []
        for i, sim in enumerate(similarity):
            song = cluster_df.iloc[i]
            results.append((song['track_name'], song['artists'], sim, cluster_df.index[i]))

        results.sort(key=lambda x: x[2], reverse=True)
        return results[:10]
        
    if len(cluster_df) == 0:
        return []

    vectors = X_scaled[cluster_df.index]
    base_vector = vectors.mean(axis=0).reshape(1,-1)
    similarity = cosine_similarity(base_vector, vectors)[0]

    results = []
    for i, sim in enumerate(similarity):
        song = cluster_df.iloc[i]
        results.append((song['track_name'], song['artists'], sim, cluster_df.index[i]))

    results.sort(key=lambda x: x[2], reverse=True)
    return results[:10]