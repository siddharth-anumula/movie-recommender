import streamlit as st
import pandas as pd
import numpy as np
import ast
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide"
)


# ── Load and process data (cached so it only runs once) ──────────────────────
@st.cache_data  # this decorator caches the result — won't rerun on every interaction
def load_and_process():
    movies = pd.read_csv("tmdb_5000_movies.csv")
    credits = pd.read_csv("tmdb_5000_credits.csv")
    movies = movies.merge(credits, on='title')
    movies = movies[['movie_id', 'title', 'overview', 'genres', 
                     'keywords', 'cast', 'crew', 'vote_average', 
                     'vote_count', 'popularity']]

    def extract_names(text):
        try:
            return [i['name'] for i in ast.literal_eval(text)]
        except:
            return []

    def extract_cast(text):
        try:
            return [i['name'] for i in ast.literal_eval(text)[:5]]
        except:
            return []

    def extract_director(text):
        try:
            return [i['name'] for i in ast.literal_eval(text) 
                    if i['job'] == 'Director']
        except:
            return []

    movies['genres']   = movies['genres'].apply(extract_names)
    movies['keywords'] = movies['keywords'].apply(extract_names)
    movies['cast']     = movies['cast'].apply(extract_cast)
    movies['crew']     = movies['crew'].apply(extract_director)
    movies['overview'] = movies['overview'].fillna('').apply(str.split)

    def rm_spaces(lst):
        return [i.replace(" ", "") for i in lst]

    for col in ['genres', 'keywords', 'cast', 'crew']:
        movies[col] = movies[col].apply(rm_spaces)

    movies['tags'] = (movies['overview'] + movies['genres'] +
                      movies['keywords'] + movies['cast'] + movies['crew'])
    movies['tags'] = movies['tags'].apply(lambda x: " ".join(x).lower())

    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(movies['tags'])
    similarity = cosine_similarity(vectors)

    return movies.reset_index(drop=True), similarity


movies_df, similarity = load_and_process()


# ── Helper function ────────────────────────────────────────────────────────
def get_recommendations(title):
    matches = movies_df[movies_df['title'].str.lower() == title.lower()]
    if matches.empty:
        return None
    idx = matches.index[0]
    distances = similarity[idx]
    movie_list = sorted(list(enumerate(distances)), 
                        key=lambda x: x[1], reverse=True)[1:11]
    results = []
    for i, score in movie_list:
        row = movies_df.iloc[i]
        results.append({
            "title":    row['title'],
            "score":    round(score, 3),
            "rating":   row['vote_average'],
            "genres":   ", ".join(row['genres']) if isinstance(row['genres'], list) else "",
            "votes":    row['vote_count']
        })
    return results


# ── UI ─────────────────────────────────────────────────────────────────────
st.title("🎬 Movie Recommendation Engine")
st.markdown("*Built with content-based filtering using cosine similarity*")
st.divider()

col1, col2 = st.columns([2, 1])

with col1:
    movie_input = st.text_input(
        "Enter a movie name:",
        placeholder="e.g. The Dark Knight, Avatar, Inception..."
    )

with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    search_btn = st.button("🔍 Get Recommendations", type="primary")

# Autocomplete hint
all_titles = movies_df['title'].tolist()
if movie_input and len(movie_input) > 2:
    suggestions = [t for t in all_titles 
                   if movie_input.lower() in t.lower()][:5]
    if suggestions:
        st.caption(f"Did you mean: {' | '.join(suggestions)}")

if search_btn and movie_input:
    with st.spinner("Finding similar movies..."):
        results = get_recommendations(movie_input)

    if results is None:
        st.error(f"Movie '{movie_input}' not found. Check spelling.")
    else:
        st.success(f"Top 10 movies similar to **{movie_input}**")
        st.divider()

        for i, movie in enumerate(results, 1):
            col_num, col_info, col_score = st.columns([0.5, 4, 1.5])
            with col_num:
                st.markdown(f"### {i}")
            with col_info:
                st.markdown(f"**{movie['title']}**")
                st.caption(f"⭐ {movie['rating']}/10  •  {int(movie['votes']):,} votes  •  {movie['genres']}")
            with col_score:
                st.metric("Similarity", movie['score'])
            st.divider()

# Stats sidebar
with st.sidebar:
    st.header("📊 Dataset Stats")
    st.metric("Total Movies", f"{len(movies_df):,}")
    st.metric("Data Source", "TMDB 5000")
    st.divider()
    st.markdown("**How it works:**")
    st.markdown("""
    1. Each movie is described by genres, cast, director, plot keywords
    2. These are converted to numerical vectors
    3. Cosine similarity measures how close two movies are
    4. The 10 closest movies are returned
    """)