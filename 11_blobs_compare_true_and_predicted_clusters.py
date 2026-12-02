from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

X, y = make_blobs(n_samples=200, centers=3, random_state=42)

model = KMeans(n_clusters=3, random_state=42, n_init=10)
pred = model.fit_predict(X)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.scatter(X[:, 0], X[:, 1], c=y)
plt.title("Original Labels")

plt.subplot(1, 2, 2)
plt.scatter(X[:, 0], X[:, 1], c=pred)
plt.title("K-Means Labels")

plt.show()
