# Chapter 6 · scikit-learn 1.5.0

| Notebook | In the book | Use in 1.5.0 |
| --- | --- | --- |
| [Tokenization.ipynb](Tokenization.ipynb) | `vec.get_feature_names()` | `vec.get_feature_names_out()` in every vectorizer table |
| [Text Classification.ipynb](Text%20Classification.ipynb) | `SGDClassifier(loss='log', ...)` | `SGDClassifier(loss='log_loss', ...)` if you enable the commented example |

[Vectorizer reference](https://scikit-learn.org/1.5/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html) · [SGDClassifier reference](https://scikit-learn.org/1.5/modules/generated/sklearn.linear_model.SGDClassifier.html)
