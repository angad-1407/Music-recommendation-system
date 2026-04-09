import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import os

DATA_PATH = os.path.join("..", "data", "processed_music_dataset2.csv")

df = pd.read_csv(DATA_PATH)

scaler = joblib.load(os.path.join("..", "models", "scaler.pkl"))

feature_cols = [
    'danceability','energy','loudness','speechiness',
    'acousticness','instrumentalness','liveness','valence','tempo'
]

X_scaled = scaler.transform(df[feature_cols])


def recommend_by_mood(mood):

    mood_df = df[df["mood"] == mood]

    if len(mood_df) == 0:
        return []

    vectors = X_scaled[mood_df.index]

    base_vector = vectors.mean(axis=0).reshape(1,-1)

    similarity = cosine_similarity(base_vector, vectors)[0]

    results = []

    for i, sim in enumerate(similarity):
        song = mood_df.iloc[i]
        results.append((song["track_name"], song["artists"], sim))

    results.sort(key=lambda x: x[2], reverse=True)

    return results[:10]