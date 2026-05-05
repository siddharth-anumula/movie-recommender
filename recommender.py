import pandas as pd
import numpy as np
import ast
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load both datasets
movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")

print(f"Loaded {len(movies)} movies")
print(f"Loaded {len(credits)} credit records")
# Both files have a 'title' column
# We merge on title — like a SQL JOIN
movies = movies.merge(credits, on='title')

print(f"After merge: {movies.shape}")
# Should be (4803, 23) — added cast and crew columns
movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]

print(movies.head(2))
print()
print("Sample genres value:")
print(movies['genres'][0])
def extract_names(text):
    """
    Converts a JSON string like:
    '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]'
    
    Into a Python list like:
    ['Action', 'Adventure']
    """
    try:
        # ast.literal_eval safely converts a string to a Python object
        items = ast.literal_eval(text)
        return [item['name'] for item in items]
    except:
        return []


def extract_cast(text, max_cast=5):
    """
    Extract top N cast members only.
    We don't need 50 actors per movie — top 5 is enough.
    """
    try:
        items = ast.literal_eval(text)
        # items is sorted by billing order (lead actor first)
        return [item['name'] for item in items[:max_cast]]
    except:
        return []


def extract_director(text):
    """
    From the crew list, find only the director.
    The director is the most important crew member for recommendations.
    """
    try:
        items = ast.literal_eval(text)
        for item in items:
            if item['job'] == 'Director':
                return [item['name']]  # return as list for consistency
        return []
    except:
        return []


# Apply these functions to the relevant columns
movies['genres']   = movies['genres'].apply(extract_names)
movies['keywords'] = movies['keywords'].apply(extract_names)
movies['cast']     = movies['cast'].apply(extract_cast)
movies['crew']     = movies['crew'].apply(extract_director)

# Check the result
print(movies[['title', 'genres', 'cast', 'crew']].head(3))
# Convert overview string to list of words
# fillna('') handles movies with no overview
movies['overview'] = movies['overview'].fillna('').apply(lambda x: x.split())
def remove_spaces(items):
    """
    Convert ['Sam Worthington', 'Zoe Saldana'] 
    to      ['SamWorthington', 'ZoeSaldana']
    
    This ensures the full name is treated as one unique word
    """
    return [item.replace(" ", "") for item in items]

movies['genres']   = movies['genres'].apply(remove_spaces)
movies['keywords'] = movies['keywords'].apply(remove_spaces)
movies['cast']     = movies['cast'].apply(remove_spaces)
movies['crew']     = movies['crew'].apply(remove_spaces)

# Check result
print(movies['cast'][0])
# ['SamWorthington', 'ZoeSaldana', 'SigourneyWeaver', 'MichelleRodriguez', 'LazLongoria']
# Combine all lists into one big list
movies['tags'] = (
    movies['overview'] + 
    movies['genres'] + 
    movies['keywords'] + 
    movies['cast'] + 
    movies['crew']
)

# Convert list to string
# ['action', 'crime', 'ChristopherNolan'] → "action crime ChristopherNolan"
movies['tags'] = movies['tags'].apply(lambda x: " ".join(x))

# Convert to lowercase (so "Action" and "action" are treated the same)
movies['tags'] = movies['tags'].str.lower()

# Check the result for the first movie
print(movies[['title', 'tags']].iloc[0])
# Keep only the columns needed for the final model
new_df = movies[['movie_id', 'title', 'tags']].copy()

# Reset index
new_df = new_df.reset_index(drop=True)

print(f"Final dataset: {new_df.shape}")
print(new_df.head())
# max_features=5000 means we only use the 5000 most common words
# stop_words='english' removes common words like "the", "a", "is"
# that don't help distinguish movies
cv = CountVectorizer(max_features=5000, stop_words='english')

# fit_transform does two things:
# 1. fit: learns all unique words from the tags
# 2. transform: converts each movie's tags into a vector of word counts
vectors = cv.fit_transform(new_df['tags'])

print("Vector shape:", vectors.shape)
# Should be (4803, 5000) — 4803 movies, each with a 5000-number vector
print(type(vectors))
# <class 'scipy.sparse.csr_matrix'> — a memory-efficient matrix format
# Compute similarity between every movie and every other movie
# This creates a 4803 x 4803 matrix
# similarity[0][1] = how similar movie 0 is to movie 1
similarity = cosine_similarity(vectors)

print("Similarity matrix shape:", similarity.shape)
# (4803, 4803)

# Check similarity between first two movies
print(f"Similarity between movie 0 and movie 1: {similarity[0][1]:.4f}")
def recommend(movie_title):
    """
    Takes a movie title, returns 10 most similar movies.
    """
    # Find the index of this movie in our DataFrame
    # Example: "Avatar" might be at index 0
    matches = new_df[new_df['title'].str.lower() == movie_title.lower()]
    
    if matches.empty:
        print(f"Movie '{movie_title}' not found in database.")
        print("Try checking the spelling.")
        return []
    
    movie_index = matches.index[0]
    
    # Get the similarity scores for this movie against all others
    # similarity[movie_index] is a 1D array of 4803 similarity scores
    distances = similarity[movie_index]
    
    # Sort movies by similarity score, highest first
    # enumerate gives us (index, score) pairs
    # sorted(..., reverse=True) sorts highest first
    movies_list = sorted(
        list(enumerate(distances)), 
        key=lambda x: x[1], 
        reverse=True
    )
    
    # Skip index 0 — that's the movie itself (similarity = 1.0 with itself)
    top_10 = movies_list[1:11]
    
    print(f"\nBecause you liked '{movie_title}', you might also like:\n")
    results = []
    for i, (idx, score) in enumerate(top_10, 1):
        title = new_df.iloc[idx]['title']
        print(f"  {i}. {title}  (similarity: {score:.3f})")
        results.append(title)
    
    return results
if __name__ == "__main__":
    recommend("The Dark Knight")
    print()
    recommend("Avatar")
    print()
    recommend("The Godfather")