# 📰 Fake News Detection System
### Machine Learning + Feature Engineering | Python | Scikit-learn | LightGBM

---

## 🎯 Project Overview

A machine learning system that classifies news articles as **Real or Fake** using feature engineering and multiple ML models. Instead of feeding raw text to the model, I engineered **8 domain-specific features** that mimic how a human journalist would evaluate a news article.

> **Dataset:** 22,000+ real-world news articles with titles, text, source URLs and labels

---

## 🏗️ Pipeline

```
RAW DATA (22,000+ news articles)
         ↓
1. DATA PREPARATION     →   Remove duplicates & missing values
         ↓
2. FEATURE ENGINEERING  →   8 features extracted from raw text
         ↓
3. MODEL TRAINING       →   Logistic Regression | Random Forest | LightGBM
         ↓
4. MODEL EVALUATION     →   Accuracy | Precision | Recall | F1 | Confusion Matrix
         ↓
5. FAIRNESS AUDIT       →   Bias check across sources & labels
         ↓
OUTPUT  →   Real or Fake prediction
```

---

## ⚙️ Feature Engineering

| # | Feature | Description |
|---|---------|-------------|
| 1 | `fake_keyword_count` | Count of sensational words (shocking, bombshell, conspiracy...) in title |
| 2 | `title_length` | Number of words in the article title |
| 3 | `text_length` | Number of words in the article body |
| 4 | `caps_count` | Number of ALL CAPS words in title |
| 5 | `exclamation_count` | Number of `!` in title |
| 6 | `question_count` | Number of `?` in title |
| 7 | `sentiment_score` | Emotional tone score (-1 to +1) using VADER NLP |
| 8 | `credibility_score` | % of real articles historically published by that source |

---

## 🤖 Models Used

| Model | Why Used |
|-------|----------|
| **Logistic Regression** | Baseline model — simple and interpretable |
| **Random Forest** | Builds 100 independent trees and takes majority vote |
| **LightGBM** | Builds trees sequentially, each learning from previous errors — best accuracy |

---

## 📊 Evaluation Metrics

- **Accuracy** — Overall correct predictions
- **Precision** — Of predicted Fake, how many were actually Fake
- **Recall** — Of all actual Fake articles, how many did we catch
- **F1 Score** — Balance between Precision and Recall *(primary metric)*
- **Confusion Matrix** — Visual breakdown of True/False Positives and Negatives

---

## ⚖️ Fairness Audit

Checked model accuracy across:
- **By Label** — Is the model equally good at detecting Real and Fake?
- **By Source** — Is the model unfairly targeting specific news websites?

A fair model makes consistent mistakes across all groups — not biased against specific sources.

---

## 🛠️ Tech Stack

```
Python | Pandas | Scikit-learn | LightGBM | VADER Sentiment | Matplotlib | Seaborn
```

---

## 📁 Project Structure

```
fake-news-detection/
│
├── news_articles.csv        # Dataset (22,000+ articles)
├── fake_news_detection.ipynb  # Main Colab notebook
└── README.md                # Project documentation
```

---

## 🚀 How to Run

1. Open `fake_news_detection.ipynb` in Google Colab
2. Upload `news_articles.csv` when prompted
3. Run all cells sequentially

---

## 💡 Key Insight

> What makes this project different is that features were engineered to be **interpretable** — each feature maps to something a human fact-checker would also look for. This makes the model explainable, not a black box.

---

## 🔮 Future Improvements

- Add **BERT embeddings** on full article text for deeper semantic understanding
- Deploy as a **FastAPI endpoint** for real-time prediction
- Add **online learning** to adapt to new fake news patterns over time

---

*Built as part of AI/ML Portfolio | Vrishank Desai*
