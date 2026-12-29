# Chapter 3 · scikit-learn 1.5.0

In [Linear Regression.ipynb](Linear%20Regression.ipynb), replace the two cells that load or select `load_boston()` with one dataset setup cell at the first occurrence. Diabetes is bundled with scikit-learn. To keep the housing theme, use `fetch_california_housing()` instead. Expect different features and scores with either dataset. [Dataset documentation](https://scikit-learn.org/1.5/datasets/real_world.html)

```python
from sklearn.datasets import load_diabetes

_dataset = load_diabetes()
df_dataset = pd.DataFrame(_dataset.data, columns=_dataset.feature_names)
df_dataset["target"] = _dataset.target
```

| In the book | Use in 1.5.0 |
| --- | --- |
| `boston.feature_names` in the three later summary and plot cells | `_dataset.feature_names`. Relabel the price histogram for the dataset you chose. |
| The `feature_translator` cell with `poly.get_feature_names()` | `poly_features = poly.get_feature_names_out(x_train.columns)` |

In [Linear Classifiers.ipynb](Linear%20Classifiers.ipynb), replace `LogisticRegression(solver='lbfgs', multi_class='multinomial', max_iter=1000)` with `LogisticRegression(solver='lbfgs', max_iter=1000)`. The three-class Iris example already defaults to multinomial fitting with this solver. [LogisticRegression reference](https://scikit-learn.org/1.5/modules/generated/sklearn.linear_model.LogisticRegression.html)
