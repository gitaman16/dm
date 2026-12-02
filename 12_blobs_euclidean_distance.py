from sklearn.datasets import make_blobs
import numpy as np

X, y = make_blobs(n_samples=10, centers=2, random_state=42)

p = X[0]
q = X[1]

distance = np.sqrt(np.sum((p - q) ** 2))

print("Point 1:", p)
print("Point 2:", q)
print("Distance:", distance)
