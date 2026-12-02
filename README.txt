MAKE_BLOBS + DATA MINING LAB EXAM PRACTICE

These are independent, simple Python programs based on the announced make_blobs practice task and the three uploaded lab assignments.

01-02: make_blobs generation, custom centres, standard deviations and extra points
03: K-Means
04-05: KNN, prediction, scaling and metrics
06-07: Decision Tree using entropy and Gini
08-10: Dendrograms, linkage comparison and Agglomerative Clustering
11: Compare generated labels with K-Means labels
12: Euclidean distance
13: Simple K-Medoids swap implementation
14: K-Means evaluation

Install libraries:

pip install numpy matplotlib scikit-learn scipy

Run from this folder:

python 04_blobs_knn_classification.py

Every program is standalone. Code has no comments and uses simple Python.

Important:
make_blobs returns X (features/coordinates) and y (generated cluster labels).
For classification tasks, y can be used as the target.
For clustering tasks, apply the clustering algorithm to X.
The 30-point datasets in dendrogram and K-Medoids programs keep the plots and execution manageable.
