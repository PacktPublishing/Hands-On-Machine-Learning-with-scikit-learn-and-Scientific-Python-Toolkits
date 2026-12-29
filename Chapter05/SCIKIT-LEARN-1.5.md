# Chapter 5 · scikit-learn 1.5.0

In [KNN Digit.ipynb](KNN%20Digit.ipynb), update both confusion matrix plots and the Minkowski-distance import. [ConfusionMatrixDisplay reference](https://scikit-learn.org/1.5/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html) · [DistanceMetric reference](https://scikit-learn.org/1.5/modules/generated/sklearn.metrics.DistanceMetric.html)

| In the book | Use in 1.5.0 |
| --- | --- |
| `from sklearn.metrics import plot_confusion_matrix` | `from sklearn.metrics import ConfusionMatrixDisplay` |
| `plot_confusion_matrix(clf, x_test, y_test, cmap='Greys', ax=ax)` | `ConfusionMatrixDisplay.from_estimator(clf, x_test, y_test, cmap='Greys', ax=ax)`. Use `x_test_nca` for the second plot. |
| `from sklearn.neighbors import DistanceMetric` | `from sklearn.metrics import DistanceMetric` |

[Digits Embedding.ipynb](Digits%20Embedding.ipynb) needs no scikit-learn edits. With newer Matplotlib, replace the string `alpha='0.75'` with `alpha=0.75`.
