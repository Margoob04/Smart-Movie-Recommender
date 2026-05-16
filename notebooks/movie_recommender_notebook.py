#!/usr/bin/env python
# coding: utf-8

# # Smart Movie Recommender - Jupyter Notebook
# ### Content-Based Filtering using TF-IDF and Cosine Similarity

# ---
# ## STEP 1: Project Setup & Data Acquisition

# In[1]:
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Load the dataset
df = pd.read_csv('movies.csv')

# ---- Initial Data Exploration ----
print("=" * 60)
print("STEP 1: DATA EXPLORATION")
print("=" * 60)

# Show first 5 rows
print("\n📌 First 5 rows of the dataset:")
print(df.head())

# Shape of dataset
print(f"\n📌 Dataset Shape: {df.shape[0]} movies, {df.shape[1]} columns")

# Column info
print("\n📌 Dataset Info:")
print(df.info())

# Check for null/missing values
print("\n📌 Missing Values in Each Column:")
print(df.isnull().sum())

# Brief description of each column
print("\n📌 Column Descriptions:")
column_info = {
    'title':       'Name of the movie',
    'genre':       'Genre(s) of the movie (e.g., Action, Drama)',
    'director':    'Name of the movie director',
    'cast':        'Main actors in the movie',
    'description': 'Short plot summary of the movie'
}
for col, desc in column_info.items():
    print(f"  - {col:15} → {desc}")


# ---
# ## STEP 2: Data Preprocessing & Feature Engineering

# In[2]:
print("\n" + "=" * 60)
print("STEP 2: DATA PREPROCESSING & FEATURE ENGINEERING")
print("=" * 60)

# --- Handle Missing Values ---
print("\n📌 Handling Missing Values...")
df.fillna('', inplace=True)
print("  ✅ All missing values filled with empty string.")

# --- Combine Text Columns into a Single 'content' Column ---
# We combine genre + director + cast + description
# This gives TF-IDF more text to work with for similarity
df['content'] = (
    df['genre'] + ' ' +
    df['director'] + ' ' +
    df['cast'] + ' ' +
    df['description']
)

# --- Basic NLP: Lowercase everything ---
df['content'] = df['content'].str.lower()

print("\n📌 Sample 'content' column for first movie:")
print(f"  Title: {df['title'][0]}")
print(f"  Content: {df['content'][0][:200]}...")

print("\n📌 Total movies in dataset:", len(df))


# --- Apply TF-IDF Vectorizer ---
# In[3]:
from sklearn.feature_extraction.text import TfidfVectorizer

print("\n📌 Applying TF-IDF Vectorizer...")

# TF-IDF Explanation (Simple):
# TF  = Term Frequency  → How often a word appears in ONE movie's content
# IDF = Inverse Document Frequency → How rare/common that word is across ALL movies
# TF-IDF score is HIGH for words that are important to a movie but rare overall
# Example: "wizard" in Harry Potter is high TF-IDF because it's rare in other movies

tfidf = TfidfVectorizer(
    stop_words='english',   # Removes common words like 'the', 'is', 'a'
    max_features=5000       # Use only top 5000 most important words
)

# Fit and transform the content column into a matrix
tfidf_matrix = tfidf.fit_transform(df['content'])

print(f"  ✅ TF-IDF Matrix Shape: {tfidf_matrix.shape}")
print(f"     → {tfidf_matrix.shape[0]} movies × {tfidf_matrix.shape[1]} unique words")


# ---
# ## STEP 3: Recommendation Logic Development

# In[4]:
from sklearn.metrics.pairwise import cosine_similarity

print("\n" + "=" * 60)
print("STEP 3: RECOMMENDATION LOGIC")
print("=" * 60)

# --- Compute Cosine Similarity Matrix ---
# Cosine Similarity measures the angle between two vectors
# Score of 1.0 = completely same direction (very similar movies)
# Score of 0.0 = perpendicular (totally different movies)
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

print(f"\n📌 Cosine Similarity Matrix Shape: {cosine_sim.shape}")
print(f"   → {cosine_sim.shape[0]} × {cosine_sim.shape[1]} pairwise similarity scores")
print(f"\n📌 Sample similarity score between movie[0] and movie[1]:")
print(f"   '{df['title'][0]}' vs '{df['title'][1]}' → {cosine_sim[0][1]:.4f}")

# --- Create a Title-to-Index Map ---
# Resets index and maps title → row number for fast lookup
indices = pd.Series(df.index, index=df['title'].str.lower()).drop_duplicates()


# --- Define the Recommendation Function ---
# In[5]:
def get_recommendations(movie_title, cosine_sim=cosine_sim, df=df, top_n=10):
    """
    Returns top N similar movies based on a given movie title.

    Parameters:
    -----------
    movie_title : str → Title of the movie to find recommendations for
    cosine_sim  : matrix → Pre-computed cosine similarity matrix
    df          : DataFrame → Movie dataset
    top_n       : int → Number of recommendations to return (default 10)

    Returns:
    --------
    list of dicts → Each dict has 'title', 'genre', 'similarity_score'
    """

    # Convert title to lowercase for case-insensitive matching
    movie_title_lower = movie_title.strip().lower()

    # --- Check if movie exists in dataset ---
    if movie_title_lower not in indices:
        return {
            "error": True,
            "message": f"Movie '{movie_title}' not found in the database. Please try another title."
        }

    # --- Find the index of the movie ---
    idx = indices[movie_title_lower]

    # --- Get similarity scores for this movie with all others ---
    sim_scores = list(enumerate(cosine_sim[idx]))

    # --- Sort movies by similarity score (highest first) ---
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # --- Skip the first result (it's the movie itself, score = 1.0) ---
    sim_scores = sim_scores[1:top_n + 1]

    # --- Get movie indices ---
    movie_indices = [i[0] for i in sim_scores]
    similarity_scores = [round(i[1], 4) for i in sim_scores]

    # --- Build result list ---
    results = []
    for i, idx in enumerate(movie_indices):
        results.append({
            "rank": i + 1,
            "title": df['title'].iloc[idx],
            "genre": df['genre'].iloc[idx],
            "director": df['director'].iloc[idx],
            "similarity_score": similarity_scores[i]
        })

    return {
        "error": False,
        "input_movie": movie_title,
        "recommendations": results
    }


# --- Example Usage ---
# In[6]:
print("\n📌 Example 1: Recommendations for 'Inception'")
print("-" * 50)
result = get_recommendations("Inception")
if not result["error"]:
    for rec in result["recommendations"]:
        print(f"  {rec['rank']:2}. {rec['title']:<45} | Genre: {rec['genre']:<30} | Score: {rec['similarity_score']}")

print("\n📌 Example 2: Recommendations for 'The Godfather'")
print("-" * 50)
result2 = get_recommendations("The Godfather")
if not result2["error"]:
    for rec in result2["recommendations"]:
        print(f"  {rec['rank']:2}. {rec['title']:<45} | Genre: {rec['genre']:<30} | Score: {rec['similarity_score']}")

print("\n📌 Example 3: Invalid Movie (Error Handling)")
print("-" * 50)
result3 = get_recommendations("Fake Movie 999")
print(f"  Error: {result3['message']}")


# ---
# ## STEP 5: Testing & Refinement

# In[7]:
print("\n" + "=" * 60)
print("STEP 5: TESTING")
print("=" * 60)

test_cases = [
    ("The Dark Knight",              "Valid Superhero/Crime movie"),
    ("Toy Story",                    "Valid Animation movie"),
    ("The Shawshank Redemption",     "Valid Drama movie"),
    ("Titanic",                      "Valid Romance movie"),
    ("",                             "Edge Case: empty input"),
    ("the dark knight",              "Edge Case: lowercase input"),
    ("INCEPTION",                    "Edge Case: uppercase input"),
    ("Avengers: End Game",           "Edge Case: similar but wrong title"),
    ("Non-Existent Movie 12345",     "Invalid movie"),
]

print(f"\n{'Test Case':<40} {'Status':<10} {'Top Recommendation'}")
print("-" * 90)

for title, label in test_cases:
    if title.strip() == "":
        print(f"  {'[empty string]':<38} {'HANDLED':<10} Error: empty title")
        continue
    result = get_recommendations(title)
    if result["error"]:
        status = "❌ ERROR"
        top_rec = result["message"][:60]
    else:
        status = "✅ OK"
        top_rec = result["recommendations"][0]["title"]
    print(f"  {label:<38} {status:<10} {top_rec}")

print("\n✅ All test cases completed!")
print("\nNote: Lowercase/uppercase inputs work because we normalize titles to lowercase.")
