from sklearn.datasets import make_blobs
import numpy as np
import matplotlib.pyplot as plt

X, y = make_blobs(n_samples=200, centers=[(1, 1), (5, 5)], cluster_std=[0.5, 1.0], random_state=42, shuffle=True)

extra = np.array([[2, 2], [4, 4], [7, 2]])

plt.scatter(X[:, 0], X[:, 1], c=y)
plt.scatter(extra[:, 0], extra[:, 1], color="red", marker="X")
plt.show()

print("Total points:", len(X) + len(extra))
