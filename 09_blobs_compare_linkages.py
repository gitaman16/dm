from sklearn.datasets import make_blobs
from scipy.cluster.hierarchy import linkage, dendrogram
import matplotlib.pyplot as plt

X, y = make_blobs(n_samples=30, centers=3, random_state=42)

for method in ["single", "complete", "average"]:
    Z = linkage(X, method=method)
    plt.figure()
    dendrogram(Z)
    plt.title(method)
    plt.show()
