# Chapter 13 · scikit-learn 1.5.0

In [RecSys.ipynb](RecSys.ipynb), run the training and save cells again before loading the models in the new environment. Use a notebook copy in a separate directory or choose new output names in both the save and load cells. Load only model files you trust. [Scikit-learn model persistence](https://scikit-learn.org/1.5/model_persistence.html)

If your new environment also uses pandas 2.x, update the four pivot calls. [pandas pivot reference](https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.DataFrame.pivot.html)

| In the book | Use with pandas 2.x |
| --- | --- |
| `pivot('user_id', 'ad_id', 'user_rating')` | `pivot(index='user_id', columns='ad_id', values='user_rating')` |
| `pivot('User', 'Artist', 'Rating')` | `pivot(index='User', columns='Artist', values='Rating')` |
