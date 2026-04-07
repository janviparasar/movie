import pandas as pd
import pickle
import os
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Import cleaner from parent backend folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from backend.utils import clean_text

# 1. Load Data
movies = pd.read_csv('data/tmdb_5000_movies.csv')
credits = pd.read_csv('data/tmdb_5000_credits.csv')

# 2. Merge & Filter
movies = movies.merge(credits, on='title')
movies = movies[['id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]
movies.dropna(inplace=True)

# 3. Create Tags (NLP Pipeline)
movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords']
movies['tags'] = movies['tags'].apply(clean_text)

# 4. Vectorization & Similarity
tfidf = TfidfVectorizer(max_features=5000)
tfidf_matrix = tfidf.fit_transform(movies['tags'])
similarity = cosine_similarity(tfidf_matrix)

# 5. Export to /models
os.makedirs('models', exist_ok=True)
pickle.dump(movies[['id', 'title']], open('models/movie_list.pkl', 'wb'))
pickle.dump(similarity, open('models/similarity.pkl', 'wb'))

print("✅ Training Complete. Models saved in /models")