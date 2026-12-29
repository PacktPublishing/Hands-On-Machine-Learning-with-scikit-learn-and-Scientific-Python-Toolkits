# Chapter 8 · scikit-learn 1.5.0

In [Car Prices.ipynb](Car%20Prices.ipynb), update these calls.

| In the book | Use in 1.5.0 |
| --- | --- |
| `plot_partial_dependence` | Import `PartialDependenceDisplay` from `sklearn.inspection` and call `PartialDependenceDisplay.from_estimator` in both cells. Keep the plot arguments and pass `features=top_features.tolist()`. |
| `BaggingRegressor` | In both constructors, rename `base_estimator=` to `estimator=`. Keep the `KNeighborsRegressor` and ensemble settings. |
| `loss='ls'` and `loss = 'lad'` | Use `"squared_error"` and `"absolute_error"`, respectively. Keep the `"quantile"` examples as written. |
| `estimator.loss_` | Replace `calculate_deviance` with the public-API version below and update its four call sites. |

For the staged-loss plots, compute the same metric on the full training and test sets. With subsampling, the training curve can differ from the book’s in-bag curve.

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error

def calculate_deviance(estimator, x_train, y_train, x_test, y_test):
    metric = {
        "squared_error": mean_squared_error,
        "absolute_error": mean_absolute_error,
    }[estimator.loss]
    train_errors = [metric(y_train, pred) for pred in estimator.staged_predict(x_train)]
    test_errors = [metric(y_test, pred) for pred in estimator.staged_predict(x_test)]
    return pd.DataFrame({
        "n_estimators": range(1, len(train_errors) + 1),
        "train_error": train_errors,
        "test_error": test_errors,
    }).set_index("n_estimators")
```

Call it as `calculate_deviance(rgr, x_train, y_train, x_test, y_test)`.

[PartialDependenceDisplay reference](https://scikit-learn.org/1.5/modules/generated/sklearn.inspection.PartialDependenceDisplay.html) · [BaggingRegressor reference](https://scikit-learn.org/1.5/modules/generated/sklearn.ensemble.BaggingRegressor.html) · [GradientBoostingRegressor reference](https://scikit-learn.org/1.5/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html)

[Hastie Classifier.ipynb](Hastie%20Classifier.ipynb) needs no scikit-learn edits.
