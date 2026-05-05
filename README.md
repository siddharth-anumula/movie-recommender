# Movie Recommendation Engine

Content-based movie recommender built with Python and ML.
Type any movie → get 10 similar movies instantly.

## How It Works

1. Extracts genres, cast, director, keywords from TMDB dataset
2. Combines into a "tags" string per movie
3. CountVectorizer converts tags to numerical vectors  
4. Cosine similarity finds the closest movies

## Run Locally

pip install -r requirements.txt
streamlit run app.py

## Tech Stack

Python • Pandas • Scikit-learn • Streamlit • Matplotlib • Seaborn

## Dataset

TMDB 5000 Movies dataset from Kaggle