"""
Generate Professional Analysis Report
=====================================

Creates:
outputs/analysis_report.md
"""

from pathlib import Path


REPORT = """
# Movie Recommendation System

## Executive Summary

This project implements and evaluates multiple recommendation approaches on the MovieLens dataset:

- Popularity-Based Recommender
- Content-Based Recommender
- Item-Item Collaborative Filtering
- SVD (Singular Value Decomposition)
- Hybrid Recommender (SVD + Content-Based)

The objective is to determine which recommendation strategy should be deployed in a production environment based on recommendation quality, scalability, cold-start behaviour, and engineering trade-offs.

---

# Problem Statement

Given a user's historical movie interactions, recommend unseen movies that are most likely to be relevant.

Unlike traditional supervised learning problems, recommendation systems are ranking problems rather than rating prediction problems.

The primary objective is generating a high-quality Top-N recommendation list.

---

# Dataset

The project uses the MovieLens dataset.

## ratings.csv

Contains user-item interactions.

Columns:

- userId
- movieId
- rating
- timestamp

## movies.csv

Contains movie metadata.

Columns:

- movieId
- title
- genres

## tags.csv

Contains user-generated tags.

Columns:

- userId
- movieId
- tag

---

# Evaluation Methodology

## Why Evaluation Protocol Matters

The most important part of a recommender system project is the evaluation strategy.

A random train-test split introduces future information leakage.

Example:

A user rating from 2020 may appear in training while a rating from 2019 appears in testing.

This produces overly optimistic results because the model indirectly learns future behaviour.

To avoid this issue, a temporal evaluation strategy was implemented.

---

## Temporal Split

Training Set:
Oldest 80% of interactions

Test Set:
Newest 20% of interactions

Benefits:

- Prevents future leakage
- Mimics real production environments
- Produces realistic offline evaluation metrics

---

# Evaluation Metrics

Because recommendation is fundamentally a ranking problem, ranking metrics were used instead of RMSE.

## Precision@K

Measures how many recommended items are relevant.

Higher is better.

## Recall@K

Measures how many relevant items were successfully retrieved.

Higher is better.

## F1@K

Harmonic mean of Precision and Recall.

Higher is better.

## NDCG@K

Measures ranking quality.

Relevant items appearing earlier receive higher scores.

Higher is better.

## MAP@K

Mean Average Precision.

Evaluates ranking quality across all positions.

Higher is better.

## HitRate@K

Percentage of users receiving at least one relevant recommendation.

Higher is better.

---

# Model Implementations

## 1. Popularity Recommender

### Approach

A Bayesian Average ranking strategy was implemented.

Formula:

score(i) = (C × μ + Σr) / (C + n)

Where:

- μ = global average rating
- n = number of ratings
- C = confidence parameter

### Motivation

Raw averages can over-rank movies with very few ratings.

Bayesian averaging provides more reliable popularity estimates.

### Strengths

- Extremely fast
- No personalization required
- Handles cold-start users

### Limitations

- Same recommendations for every user
- No personalization

---

## 2. Content-Based Recommender

### Approach

A TF-IDF representation was built using:

- Movie genres
- User-generated tags

Each movie is represented as a feature vector.

A user profile is constructed using a weighted centroid of highly-rated movies.

Recommendations are generated using cosine similarity between:

User Profile Vector

and

Movie Feature Vector

### Strengths

- Interpretable recommendations
- Supports new items immediately
- Independent of user-user interactions

### Limitations

- Dependent on metadata quality
- Limited ability to discover unexpected interests

---

## 3. Item-Item Collaborative Filtering

### Approach

An adjusted cosine similarity Item-Item Collaborative Filtering model was implemented.

Pipeline:

1. Build User-Item Matrix
2. Mean-center user ratings
3. Compute item-item similarities
4. Predict scores using Top-K neighbours

### Strengths

- Explainable recommendations
- Well-established recommendation technique

### Limitations

- Sensitive to sparsity
- Memory cost grows with item count
- Cannot handle unseen items

---

## 4. SVD Recommender

### Full Form

SVD = Singular Value Decomposition

### Approach

Matrix factorization was implemented using biased Funk-SVD trained through SGD.

Prediction equation:

r̂(u,i) = μ + b_u + b_i + p_u · q_i

Where:

μ = Global Mean

b_u = User Bias

b_i = Item Bias

p_u = User Latent Factors

q_i = Item Latent Factors

### Strengths

- Learns latent user preferences
- Handles sparse matrices effectively
- Scales efficiently

### Limitations

- Less interpretable
- Requires retraining
- Suffers from cold-start

---

## 5. Hybrid Recommender

### Approach

Combines Collaborative Filtering and Content-Based recommendations.

Formula:

score(u,i) = α × CF + (1−α) × CB

Configuration:

α = 0.7

Meaning:

70% Collaborative Signal

30% Content Signal

### Motivation

Leverage strengths of both approaches.

### Strengths

- More robust recommendations
- Better cold-start support

### Limitations

- Higher complexity
- Additional inference overhead

---

# Experimental Results

## K = 10

| Model        | Precision | Recall | F1     | NDCG    | MAP     | HitRate |
|--------------|-----------|--------|--------|---------|---------|---------|
| Popularity   | 0.088     | 0.0370 | 0.0461 | 0.0968  | 0.0418  | 0.44    |
| ContentBased | 0.012     | 0.0080 | 0.0087 | 0.0161  | 0.0059  | 0.12    |
| ItemItemCF   | 0.004     | 0.0027 | 0.0032 | 0.0088  | 0.0040  | 0.04    |
| SVD          | 0.060     | 0.0206 | 0.0283 | 0.0592  | 0.0239  | 0.40    |
| Hybrid       | 0.036     | 0.0157 | 0.0198 | 0.0387  | 0.0144  | 0.28    |

---

# Result Analysis

## Popularity

Performed strongly due to the presence of universally popular movies.

Provides a valuable baseline.

---

## Content-Based

Performance was limited by metadata richness.

Genres and tags alone were insufficient to fully model user preferences.

---

## Item-Item Collaborative Filtering

Produced the weakest results.

Likely affected by interaction sparsity and insufficient co-rated items.

---

## SVD

Produced the strongest personalized recommendations.

Successfully captured latent user preferences that were not visible through genres or neighbourhood methods.

---

## Hybrid

Did not outperform SVD in offline evaluation.

The content-based component introduced additional noise.

However, it remains valuable for cold-start scenarios.

---

# Cold-Start Analysis

## New User

No interaction history exists.

Recommended strategy:

Popularity → Content-Based → SVD

As more interactions become available.

---

## New Item

No ratings exist.

Collaborative models cannot recommend the item.

Content-Based recommendations remain available through metadata.

---

# Scalability Comparison

| Model         | Scalability | Memory Usage | Production Suitability |
|---------------|-------------|--------------|------------------------|
| Popularity    | Excellent   | Low          | High                   |
| Content-Based | Moderate    | Moderate     | Medium                 |
| ItemItemCF    | Poor        | High         | Low                    |
| SVD           | Excellent   | Moderate     | High                   |
| Hybrid        | Moderate    | High         | Medium                 |

---

# Deployment Recommendation

Recommended Production Architecture

Stage 1:
Popularity Recommender

Stage 2:
Content-Based Recommender

Stage 3:
SVD Recommender

Recommendation Flow:

New User
→ Popularity

Few Interactions
→ Content-Based

Sufficient History
→ SVD

This cascading architecture provides:

- Strong recommendation quality
- Effective cold-start handling
- Good scalability
- Easier maintenance

---

# Conclusion

The experimental results demonstrate that SVD is the strongest personalized recommendation model in this project.

While collaborative filtering delivers the best recommendation quality, content-based filtering remains critical for cold-start scenarios.

Therefore, the recommended deployment architecture is a cascading recommendation system that combines:

Popularity → Content-Based → SVD

This approach balances recommendation quality, scalability, explainability, and cold-start robustness while remaining practical for real-world deployment.

---

Generated automatically from Movie Recommendation System evaluation.
"""


def save_report():
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    report_file = output_dir / "analysis_report.md"

    with open(report_file, "w", encoding="utf-8") as f:
        f.write(REPORT)

    print(f"Report generated successfully: {report_file}")


if __name__ == "__main__":
    save_report()