# Chapter 7 · scikit-learn 1.5.0

| Notebook | In the book | Use in 1.5.0 |
| --- | --- | --- |
| [Neural Networks.ipynb](Neural%20Networks.ipynb) and [Convolutions.ipynb](Convolutions.ipynb) | `fetch_openml(data_id=40996)` | `fetch_openml(data_id=40996, as_frame=False)` so the image code receives arrays |
| [Neural Networks.ipynb](Neural%20Networks.ipynb) | Edit the private `ACTIVATIONS` and `DERIVATIVES` registries, then call `MLPClassifier(activation='leaky_relu')` | Skip the registry edits and use `MLPClassifier(activation='relu')` for the training example. The separate NumPy demonstration still illustrates leaky ReLU. |

[Activation Functions.ipynb](Activation%20Functions.ipynb) needs no scikit-learn edits. [fetch_openml reference](https://scikit-learn.org/1.5/modules/generated/sklearn.datasets.fetch_openml.html) · [MLPClassifier reference](https://scikit-learn.org/1.5/modules/generated/sklearn.neural_network.MLPClassifier.html)
