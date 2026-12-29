# Chapter 2 · scikit-learn 1.5.0

In [regression.ipynb](regression.ipynb), update the tree's split criteria. [DecisionTreeRegressor reference](https://scikit-learn.org/1.5/modules/generated/sklearn.tree.DecisionTreeRegressor.html)

| In the book | Use in 1.5.0 |
| --- | --- |
| `for criterion in ['mse', 'mae']:` | `for criterion in ['squared_error', 'absolute_error']:` |
| `DecisionTreeRegressor(criterion='mse')` | `DecisionTreeRegressor(criterion='squared_error')` |

In [classification.ipynb](classification.ipynb), replace `plot_tree(clf, ..., rotate=True, ax=ax)` with `plot_tree(clf, ..., ax=ax)`. Remove only the `rotate` argument. The plot uses the default top-to-bottom layout. [plot_tree reference](https://scikit-learn.org/1.5/modules/generated/sklearn.tree.plot_tree.html)
