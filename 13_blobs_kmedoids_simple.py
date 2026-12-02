from sklearn.datasets import make_blobs
import numpy as np
import matplotlib.pyplot as plt

X, y = make_blobs(n_samples=30, centers=2, random_state=42)

medoids = [0, 1]

def cost(indices):
    d = np.linalg.norm(X[:, None] - X[indices][None, :], axis=2)
    return np.min(d, axis=1).sum()

changed = True

while changed:
    changed = False
    best = cost(medoids)

    for i in range(len(X)):
        if i not in medoids:
            for j in range(len(medoids)):
                new = medoids.copy()
                new[j] = i
                new_cost = cost(new)

                if new_cost < best:
                    medoids = new
                    best = new_cost
                    changed = True

d = np.linalg.norm(X[:, None] - X[medoids][None, :], axis=2)
labels = np.argmin(d, axis=1)

plt.scatter(X[:, 0], X[:, 1], c=labels)
plt.scatter(X[medoids, 0], X[medoids, 1], color="red", marker="X", s=150)
plt.show()

print("Medoids:", X[medoids])
print("Cost:", cost(medoids))
