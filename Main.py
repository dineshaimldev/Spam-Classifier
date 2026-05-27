from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

messages = [
    "Free entry in 2 a wkly comp to win cash",
    "Hey, are we meeting today?",
    "Win money now!!! Click here",
    "Can you call me later?",
    "Congratulations, you won a lottery",
    "Let's have lunch tomorrow",
    "Urgent! You have won a prize",
    "Are you coming to college?",
]

labels = [
    "spam",
    "ham",
    "spam",
    "ham",
    "spam",
    "ham",
    "spam",
    "ham"
]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(messages)


X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.25, random_state=42)


model = MultinomialNB()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


print("Accuracy:", accuracy_score(y_test, y_pred))


test_msg = ["Congratulations! You have won free tickets"]
test_vec = vectorizer.transform(test_msg)
print("Prediction:", model.predict(test_vec)[0])