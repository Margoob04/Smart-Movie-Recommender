# 🎬 Smart Movie Recommender
### Content-Based Filtering using TF-IDF + Cosine Similarity

---

## 📁 Project Folder Structure

```
smart_movie_recommender/
│
├── app.py                          ← Flask web application (main file)
├── movies.csv                      ← Movie dataset (82 movies)
├── requirements.txt                ← Python dependencies
├── README.md                       ← This file
│
├── templates/
│   └── index.html                  ← HTML frontend template
│
├── static/
│   ├── css/                        ← (Optional) CSS files
│   └── js/                         ← (Optional) JS files
│
└── notebooks/
    └── movie_recommender_notebook.py ← Jupyter Notebook code (ML steps)
```

---

## ⚙️ How to Run (Step-by-Step)

### Step 1: Install Python
Make sure Python 3.10+ is installed.
```
python --version
```

### Step 2: Install Required Libraries
```bash
pip install -r requirements.txt
```

### Step 3: Run the Flask App
```bash
python app.py
```

### Step 4: Open in Browser
```
http://127.0.0.1:5000
```

---

## 🧪 How to Test

| Test Case            | Input                  | Expected Output                  |
|---------------------|------------------------|----------------------------------|
| Valid movie          | Inception               | 10 similar movie recommendations |
| Another valid movie  | The Dark Knight         | 10 similar movie recommendations |
| Lowercase input      | the dark knight         | Works correctly (case-insensitive)|
| Uppercase input      | INCEPTION               | Works correctly                  |
| Invalid movie        | Fake Movie 999          | Error message + suggestions      |
| Empty input          | (blank)                 | Validation error message         |

---

## 🔗 API Endpoints

| Method | URL                              | Description                    |
|--------|----------------------------------|--------------------------------|
| GET    | /                                | Homepage                       |
| POST   | /recommend                       | Get movie recommendations      |
| GET    | /api/recommend?title=Inception   | JSON API for recommendations   |
| GET    | /api/movies                      | JSON list of all movies        |

---

## 🧠 How It Works

1. **Load Data** → Read movies.csv with Pandas
2. **Preprocess** → Combine genre + director + cast + description → 'content' column
3. **TF-IDF** → Convert text to numerical vectors (each movie = a vector)
4. **Cosine Similarity** → Compute 82×82 pairwise similarity matrix
5. **Recommend** → For input movie, sort by similarity score → return top 10

---

## 📚 Tech Stack

- **Python** — Core language
- **Pandas** — Data loading and manipulation
- **Scikit-learn** — TF-IDF Vectorizer + Cosine Similarity
- **Flask** — Web framework
- **HTML/CSS/JS** — Frontend interface

---

## 👨‍💻 Author
Student Project | Machine Learning / Data Science Course
