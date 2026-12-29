# Chapter 11 · scikit-learn 1.5.0

In [Clustering.ipynb](Clustering.ipynb), update both agglomerative clustering examples. Set `n_init` explicitly if you want to keep the book's ten K-means initializations per fit.

| In the book | Use in 1.5.0 |
| --- | --- |
| `AgglomerativeClustering(n_clusters=2, affinity='manhattan', linkage=linkage)` | `AgglomerativeClustering(n_clusters=2, metric='manhattan', linkage=linkage)` |
| `KMeans(n_clusters=5, random_state=7)` | `KMeans(n_clusters=5, random_state=7, n_init=10)`. Apply the same setting to the other K-means calls to preserve the old default. |

[AgglomerativeClustering reference](https://scikit-learn.org/1.5/modules/generated/sklearn.cluster.AgglomerativeClustering.html) · [KMeans reference](https://scikit-learn.org/1.5/modules/generated/sklearn.cluster.KMeans.html)
