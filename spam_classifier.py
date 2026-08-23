"""
SMS Spam Classifier - Naive Bayes
====================================
Classifies SMS messages as spam or ham (legitimate) using TF-IDF text
features with a Multinomial Naive Bayes classifier.

Dataset: SMS Spam Collection (UCI / Kaggle) - 5,572 labeled messages.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle

RANDOM_STATE = 42

# ----------------------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------------------
df = pd.read_csv("spam.csv", encoding="latin-1")
df = df[["v1", "v2"]]                     # keep only label + message columns
df.columns = ["label", "message"]
df.drop_duplicates(inplace=True)          # remove duplicate messages
df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

print(f"Dataset shape: {df.shape}")
print(df["label"].value_counts())

# ----------------------------------------------------------------------
# 2. TRAIN / TEST SPLIT
# ----------------------------------------------------------------------
X = df["message"]
y = df["label_num"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ----------------------------------------------------------------------
# 3. TF-IDF + MULTINOMIAL NAIVE BAYES PIPELINE
# ----------------------------------------------------------------------
nb_pipe = Pipeline(steps=[
    ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.9)),
    ("classifier", MultinomialNB())
])
nb_pipe.fit(X_train, y_train)

# ----------------------------------------------------------------------
# 4. EVALUATE
# ----------------------------------------------------------------------
preds = nb_pipe.predict(X_test)
acc = accuracy_score(y_test, preds)

print("\n" + "=" * 50)
print(f"Naive Bayes Accuracy: {acc:.4f}")
print("=" * 50)

print("\nClassification Report:")
print(classification_report(y_test, preds, target_names=["Ham", "Spam"]))

print("Confusion Matrix:")
print(confusion_matrix(y_test, preds))

# ----------------------------------------------------------------------
# 5. SAVE THE TRAINED MODEL
# ----------------------------------------------------------------------
with open("spam_classifier_nb_model.pkl", "wb") as f:
    pickle.dump(nb_pipe, f)
print("\nSaved model to spam_classifier_nb_model.pkl")

# ----------------------------------------------------------------------
# 6. TRY IT ON YOUR OWN MESSAGES
# ----------------------------------------------------------------------
def predict_message(text):
    pred = nb_pipe.predict([text])[0]
    prob = nb_pipe.predict_proba([text])[0][1]
    label = "SPAM" if pred == 1 else "HAM"
    return f"{label} (spam probability: {prob:.2%})"


if __name__ == "__main__":
    samples = [
        "Congratulations! You've won a $1000 Walmart gift card. Click here to claim now!",
        "Hey, are we still on for dinner tonight?",
        "URGENT: Your account has been suspended. Verify your details immediately.",
        "Can you send me the report before 5pm?",
    ]
    print("\n--- Testing on new messages ---")
    for msg in samples:
        print(f"'{msg[:50]}...' -> {predict_message(msg)}")
