import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

df = pd.read_csv(
    "dataset/Genre Classification Dataset/train_data.txt",
    sep=":::",
    engine="python",
    names=["id", "title", "genre", "description"]
)

X = df["description"]
y = df["genre"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

vectorizer = TfidfVectorizer(stop_words="english")

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = MultinomialNB()

model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

movie_description = [
    "A romantic love story between a young man and a young woman who fall in love, share emotional moments, heartbreak, relationships, romance, and marriage."
]

movie_tfidf = vectorizer.transform(movie_description)

prediction = model.predict(movie_tfidf)

print("Predicted Genre:", prediction[0])