from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt

X, y = make_blobs(n_samples=200, centers=2, random_state=42)

plt.scatter(X[:, 0], X[:, 1], c=y)
plt.show()

print(X)
print(y)
