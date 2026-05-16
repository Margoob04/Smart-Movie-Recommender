"""
Smart Movie Recommender - Flask Web Application
================================================
File: app.py
Author: Student Project
Description: Content-Based Movie Recommendation System
             using TF-IDF and Cosine Similarity
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

# ============================================================
# 1. Initialize Flask App
# ============================================================
app = Flask(__name__)

# ============================================================
# 2. Load Dataset & Build the Model (runs ONCE at startup)
# ============================================================

# Get the path to the CSV file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, 'movies.csv')

# Load data
df = pd.read_csv(CSV_PATH)

# Handle missing values
df.fillna('', inplace=True)

# Feature Engineering: Combine text columns into 'content'
df['content'] = (
    df['genre'] + ' ' +
    df['director'] + ' ' +
    df['cast'] + ' ' +
    df['description']
)

# Convert to lowercase for uniformity
df['content'] = df['content'].str.lower()

# Build TF-IDF Matrix
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
tfidf_matrix = tfidf.fit_transform(df['content'])

# Compute Cosine Similarity Matrix
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Create a title → index lookup (lowercase keys for case-insensitive search)
indices = pd.Series(df.index, index=df['title'].str.lower()).drop_duplicates()

# Get sorted list of all movie titles (for dropdown/autocomplete suggestions)
all_movie_titles = sorted(df['title'].tolist())

print(f"✅ Model ready! Loaded {len(df)} movies.")


# ============================================================
# 3. Recommendation Function
# ============================================================

def get_recommendations(movie_title, top_n=10):
    """
    Returns movie recommendations based on cosine similarity.

    Parameters:
        movie_title (str): Title of the input movie
        top_n (int): Number of movies to recommend

    Returns:
        dict: {error: bool, message/recommendations: ...}
    """

    # Validate input
    if not movie_title or movie_title.strip() == "":
        return {
            "error": True,
            "message": "Please enter a movie title."
        }

    # Normalize to lowercase for case-insensitive matching
    title_lower = movie_title.strip().lower()

    # Check if movie exists in our database
    if title_lower not in indices:
        # Try to find similar titles for helpful suggestions
        suggestions = [t for t in all_movie_titles if title_lower in t.lower()][:5]
        return {
            "error": True,
            "message": f"Movie '{movie_title}' not found in our database.",
            "suggestions": suggestions
        }

    # Get row index of the movie
    idx = indices[title_lower]

    # Get similarity scores with all movies
    sim_scores = list(enumerate(cosine_sim[idx]))

    # Sort by similarity (highest first), skip index 0 (itself)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n + 1]  # Skip the movie itself

    # Build result list
    recommendations = []
    for rank, (movie_idx, score) in enumerate(sim_scores, start=1):
        recommendations.append({
            "rank": rank,
            "title": df['title'].iloc[movie_idx],
            "genre": df['genre'].iloc[movie_idx],
            "director": df['director'].iloc[movie_idx],
            "cast": df['cast'].iloc[movie_idx],
            "description": df['description'].iloc[movie_idx],
            "similarity_score": round(float(score) * 100, 1)  # Convert to percentage
        })

    return {
        "error": False,
        "input_movie": df['title'].iloc[indices[title_lower]],  # Original casing
        "input_genre": df['genre'].iloc[indices[title_lower]],
        "recommendations": recommendations
    }


# ============================================================
# 4. Flask Routes


@app.route('/')
def home():
    """Render the main homepage."""
    return render_template('index.html', movies=all_movie_titles)


@app.route('/recommend', methods=['POST'])
def recommend():
    """Handle recommendation request from form submission."""
    movie_title = request.form.get('movie_title', '').strip()
    result = get_recommendations(movie_title)
    return render_template('index.html', movies=all_movie_titles, result=result, query=movie_title)


@app.route('/api/recommend', methods=['GET'])
def api_recommend():
    """
    JSON API endpoint for recommendations.
    Usage: GET /api/recommend?title=Inception&n=5
    """
    movie_title = request.args.get('title', '')
    top_n = int(request.args.get('n', 10))
    result = get_recommendations(movie_title, top_n=top_n)
    return jsonify(result)


@app.route('/api/movies', methods=['GET'])
def api_movies():
    """JSON API to get all movie titles."""
    return jsonify({"movies": all_movie_titles, "total": len(all_movie_titles)})


# ============================================================
# 5. Run the App
# ============================================================
if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("  Smart Movie Recommender Starting...")
    print("  Open your browser and go to:")
    print("  👉  http://127.0.0.1:5000")
    print("=" * 50 + "\n")
    app.run(debug=True)
