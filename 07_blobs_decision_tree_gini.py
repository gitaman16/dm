from sklearn.datasets import make_blobs
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

X, y = make_blobs(n_samples=200, centers=3, random_state=42)

model = DecisionTreeClassifier(criterion="gini", random_state=42)
model.fit(X, y)

pred = model.predict(X)

print("Accuracy:", accuracy_score(y, pred))
print("Confusion matrix:")
print(confusion_matrix(y, pred))
