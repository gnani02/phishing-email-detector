import pandas as pd
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from scipy.sparse import hstack

# -------------------------
# LOAD DATASET
# -------------------------
df = pd.read_csv("CEAS_08.csv")

print("Dataset Loaded Successfully\n")
print(df.head())

# -------------------------
# FEATURE ENGINEERING
# -------------------------
def count_urls(text):
    return len(re.findall(r'http[s]?://', str(text)))

df['url_count'] = df['text'].apply(count_urls)

# -------------------------
# INPUT & OUTPUT
# -------------------------
X_text = df['text']
X_url = df['url_count'].values.reshape(-1, 1)
y = df['label']

# -------------------------
# TF-IDF VECTORIZATION
# -------------------------
tfidf = TfidfVectorizer(stop_words='english')
X_text_tfidf = tfidf.fit_transform(X_text)

# -------------------------
# COMBINE FEATURES
# -------------------------
X = hstack([X_text_tfidf, X_url])

# -------------------------
# TRAIN TEST SPLIT
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# MODEL TRAINING
# -------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# -------------------------
# PREDICTION
# -------------------------
y_pred = model.predict(X_test)

# -------------------------
# EVALUATION
# -------------------------
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -------------------------
# TEST YOUR OWN EMAIL
# -------------------------
def predict_email(text):
    url_count = len(re.findall(r'http[s]?://', text))
    text_tfidf = tfidf.transform([text])
    features = hstack([text_tfidf, [[url_count]]])

    result = model.predict(features)

    if result[0] == 1:
        print("\n⚠️ Phishing Email Detected")
    else:
        print("\n✅ Safe Email")

# TEST SAMPLE
sample_email = "Click http://fake-login.com to verify your account immediately"
predict_email(sample_email)