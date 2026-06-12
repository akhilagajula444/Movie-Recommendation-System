# Movie Recommendation System

A recommendation system built using multiple recommendation approaches and evaluated using ranking-based metrics. The project compares Popularity-Based, Content-Based, Collaborative Filtering, SVD Matrix Factorization, and Hybrid recommendation techniques using the MovieLens dataset.

---

# Project Objectives

The goal of this project is to:

* Implement multiple recommendation algorithms.
* Compare their performance using ranking metrics.
* Evaluate models using a leakage-free temporal split.
* Analyze cold-start challenges.
* Recommend the most suitable model for deployment.
* Provide an API endpoint for serving recommendations.

This project follows recommender-system evaluation best practices by using ranking metrics instead of rating prediction metrics such as RMSE.

---

# Dataset

This project uses the MovieLens Latest Small Dataset from GroupLens Research.

Dataset Download:

https://files.grouplens.org/datasets/movielens/ml-latest-small.zip

The dataset is intentionally excluded from Git version control.

After downloading and extracting, place it in the following structure:

```text
data/
└── ml-latest-small/
    ├── ratings.csv
    ├── movies.csv
    ├── tags.csv
    └── links.csv
```

# Project Structure

```text
Movie Recommendation System/
│
├── api/
│   └── server.py
│
├── data/
│   └── ml-latest-small/
│
├── outputs/
│   ├── evaluation_results.csv
│   ├── analysis_report.md
│   └── sample_recs_user414.csv
│
├── src/
│   ├── recommenders/
│   │   ├── base.py
│   │   ├── popularity.py
│   │   ├── content_based.py
│   │   ├── collaborative.py
│   │   └── hybrid.py
│   │
│   ├── evaluation/
│   │   └── metrics.py
│   │
│   └── utils/
│       ├── data_loader.py
│       └── splitter.py
│
├── tests/
│   └── test_recommenders.py
│
├── run_experiment.py
├── generate_report.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Recommendation Models Implemented

## 1. Popularity Recommender

Ranks movies using a Bayesian-adjusted popularity score.

Formula:

```text
score(i) = (C × μ + Σr) / (C + n)
```

Where:

* μ = global average rating
* n = number of ratings
* C = confidence factor

Advantages:

* Extremely fast
* No personalization required
* Handles cold-start users

Limitations:

* Same recommendations for everyone
* No personalization

---

## 2. Content-Based Recommender

Uses movie metadata including:

* Genres
* User tags

Technique:

* TF-IDF Vectorization
* User profile creation
* Cosine similarity ranking

Advantages:

* Interpretable recommendations
* Handles new items well
* No user-user interactions required

Limitations:

* Limited by metadata quality
* Less capable of discovering hidden preferences

---

## 3. Item-Item Collaborative Filtering

Uses user behavior to identify similar movies.

Technique:

* User-item interaction matrix
* Adjusted cosine similarity
* K-Nearest Neighbors

Advantages:

* Produces intuitive recommendations
* Explainable similarities

Limitations:

* Suffers from sparse datasets
* Cannot handle new items

---

## 4. SVD Matrix Factorization

SVD = Singular Value Decomposition

The model learns latent user and movie representations.

Prediction Formula:

```text
Rating = Global Mean
       + User Bias
       + Item Bias
       + User Factors × Item Factors
```

Advantages:

* Captures hidden user preferences
* Handles sparse interactions better
* Scalable for larger datasets

Limitations:

* Less interpretable
* Cold-start issues for new users and items

---

## 5. Hybrid Recommender

Combines:

* SVD Collaborative Filtering
* Content-Based Filtering

Formula:

```text
Hybrid Score =
α × SVD Score
+
(1 − α) × Content Score
```

Where:

```text
α = 0.7
```

Advantages:

* Combines strengths of both approaches
* Improves cold-start coverage

Limitations:

* More complex
* Additional computation overhead

---

# Evaluation Strategy

The evaluation protocol is more important than the model itself.

A random train-test split can leak future information into training data.

To avoid this issue, the project uses:

## Temporal Split

* Earlier interactions → Training Set
* Later interactions → Test Set

Benefits:

* No future leakage
* Mimics real-world recommendation scenarios

---

## Ranking Metrics

The project evaluates recommendation quality using:

### Precision@K

Measures:

```text
Relevant Recommendations
------------------------
Total Recommendations
```

### Recall@K

Measures:

```text
Relevant Recommendations Found
--------------------------------
Total Relevant Items
```

### F1@K

Harmonic mean of Precision and Recall.

### NDCG@K

Measures ranking quality.

Higher scores indicate relevant items appear near the top of the list.

### MAP@K

Mean Average Precision.

Rewards models that rank relevant items earlier.

### Hit Rate@K

Measures whether at least one relevant recommendation exists in the Top-K list.

---

# Experimental Results

## K = 10

| Model         | Precision | Recall | F1     | NDCG   | MAP    | Hit Rate |
| ------------- | --------- | ------ | ------ | ------ | ------ | -------- |
| Popularity    | 0.088     | 0.0370 | 0.0461 | 0.0968 | 0.0418 | 0.44     |
| Content-Based | 0.0120    | 0.0080 | 0.0087 | 0.0161 | 0.0059 | 0.12     |
| Item-Item CF  | 0.0040    | 0.0027 | 0.0032 | 0.0088 | 0.0040 | 0.04     |
| SVD           | 0.0600    | 0.0206 | 0.0283 | 0.0592 | 0.0239 | 0.40     |
| Hybrid        | 0.0360    | 0.0157 | 0.0198 | 0.0387 | 0.0144 | 0.28     |

---

# Result Analysis

Key observations:

1. Popularity achieved the strongest overall offline ranking performance on this dataset.

2. SVD was the strongest personalized recommender and performed consistently across all ranking metrics.

3. Content-Based recommendations performed better than Item-Item Collaborative Filtering, suggesting that metadata contributed more useful signals than user co-rating patterns.

4. The Hybrid model improved cold-start coverage but did not outperform pure SVD during offline evaluation.

5. Collaborative approaches were affected by dataset sparsity.

---

# Cold-Start Discussion

## New User Problem

A new user has no interaction history.

| Model         | Behavior                       |
| ------------- | ------------------------------ |
| Popularity    | Returns global recommendations |
| Content-Based | Requires seed preferences      |
| Item-Item CF  | Cannot personalize             |
| SVD           | No latent factors available    |
| Hybrid        | Falls back to Content-Based    |

---

## New Item Problem

A new movie has no ratings.

| Model         | Behavior                     |
| ------------- | ---------------------------- |
| Popularity    | Cannot recommend             |
| Content-Based | Can recommend using metadata |
| Item-Item CF  | Cannot compute similarity    |
| SVD           | No learned factors           |
| Hybrid        | Uses Content-Based component |

---

# Deployment Recommendation

Recommended Production Strategy:

### Primary Model

SVD Recommender

Reasons:

* Best personalized performance
* Learns latent user preferences
* Scales better than Item-Item CF

### Cold-Start Fallback

Content-Based Recommender

Reasons:

* Works for new users
* Works for new items
* Requires only metadata

### Final Production Pipeline

```text
 Known User
     │
     ▼
    SVD
     │
     ▼
Recommendations

  New User
     │
     ▼
Content-Based
     │
     ▼
Recommendations

No Metadata Available
     │
     ▼
 Popularity Model
```

---

# Running the Project

## 1. Clone Repository

```bash
git clone <https://github.com/akhilagajula444/Movie-Recommendation-System.git>
cd "Movie-Recommendation-System"
```

---

## 2. Create Virtual Environment

```bash
python -m venv venv
```

Activate:

Windows

```bash
venv\Scripts\activate
```

Linux / Mac

```bash
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Download Dataset

Download:

```text
https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
```

Extract into:

```text
data/ml-latest-small/
```

---

## 5. Run Experiments

```bash
python run_experiment.py
```

Outputs generated:

```text
outputs/evaluation_results.csv
outputs/sample_recs_user414.csv
```

---

## 6. Generate Analysis Report

```bash
python generate_report.py
```

Output:

```text
outputs/analysis_report.md
```

---

## 7. Run Automated Tests

```bash
python -m pytest tests/ -v
```

The test suite validates:

* Metric correctness
* Temporal split integrity
* Recommender functionality
* Cold-start fallback behavior
* End-to-end evaluation pipeline

---

## 8. Run Recommendation API

```bash
python api/server.py
```

API Endpoints:

```text
GET /health

GET /models

GET /recommend?user_id=414&n=10&model=svd

GET /similar?movie_id=1&n=10
```

Default URL:

```text
http://localhost:8000
```

---

# Future Improvements

* Implicit feedback recommendations
* Real-time recommendation updates
* Deep learning recommenders
* Session-based recommendations
* Diversity and fairness optimization

---

# Conclusion

This project implements and evaluates multiple recommendation techniques under a leakage-free temporal evaluation framework. Results show that SVD provides the strongest personalized recommendations, while Content-Based filtering remains valuable for cold-start scenarios. A production-ready architecture would deploy SVD as the primary recommender with Content-Based and Popularity fallbacks to ensure robust recommendation coverage for all users and items.
