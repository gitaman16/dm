from sklearn.datasets import make_blobs
from scipy.cluster.hierarchy import linkage, dendrogram
import matplotlib.pyplot as plt

X, y = make_blobs(n_samples=30, centers=3, random_state=42)

Z = linkage(X, method="single", metric="euclidean")

dendrogram(Z)
plt.xlabel("Data Points")
plt.ylabel("Distance")
plt.show()
