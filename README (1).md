# Email/SMS Spam Classification System

An NLP-based machine learning pipeline that classifies SMS/email messages as **spam** or **ham** (legitimate), built with Python and scikit-learn.

## Overview

This project uses **TF-IDF vectorization** to convert raw text messages into numerical features, and a **Multinomial Naive Bayes** classifier to predict whether a message is spam. Naive Bayes was selected over alternatives (e.g. Decision Tree) after comparison, since it's naturally suited to high-dimensional, sparse text data like TF-IDF vectors.

## Dataset

- **Source:** SMS Spam Collection Dataset (UCI / Kaggle)
- **Size:** 5,572 labeled SMS messages (4,516 ham / 653 spam after deduplication)
- File: `spam.csv`

## Approach

1. **Preprocessing:** Removed duplicate messages, mapped labels to binary (`ham`=0, `spam`=1)
2. **Feature extraction:** `TfidfVectorizer` with English stop-word removal and `max_df=0.9`
3. **Model:** `MultinomialNB` trained via an sklearn `Pipeline` (prevents data leakage between vectorizer and classifier)
4. **Evaluation:** 80/20 stratified train-test split

## Results

| Metric | Score |
|---|---|
| Accuracy | 96.62% |
| Spam Precision | 99% |
| Spam Recall | 74% |
| Ham Precision | 96% |
| Ham Recall | 100% |

**Confusion Matrix:**
```
              Predicted Ham   Predicted Spam
Actual Ham         902              1
Actual Spam         34             97
```

## How to Run

```bash
pip install -r requirements.txt
python spam_classifier.py
```

This will train the model, print evaluation metrics, save the trained model as `spam_classifier_nb_model.pkl`, and run predictions on a few sample messages.

## Example Predictions

```
"Congratulations! You've won a $1000 Walmart gift card..." -> SPAM (64.06%)
"Hey, are we still on for dinner tonight?"                  -> HAM  (0.35%)
"URGENT: Your account has been suspended. Verify..."        -> SPAM (52.29%)
"Can you send me the report before 5pm?"                    -> HAM  (10.02%)
```

## Tech Stack

- Python
- pandas
- scikit-learn (TfidfVectorizer, MultinomialNB, Pipeline)

## Future Improvements

- Address class imbalance (653 spam vs 4,516 ham) to improve spam recall
- Try n-grams (bigrams/trigrams) to capture phrases like "click here"
- Add k-fold cross-validation for more robust evaluation
- Deploy as a simple Flask API or Streamlit demo
