# Comparison model parameters and partitions

The JSON files contain settings for seven [classifiers](classification/),
six [rankers](ranking/) and six [regressors](regression/). Classification
and regression include partition indices for the [predictions](../model_comparisons/).

- **Classification** uses StandardScaler for KNN, logistic regression and SVC.
- **Ranking** uses augmented training data and a shared StandardScaler fitted
  on the training partition. KNN uses five neighbors and float64 Euclidean distances.
- **Regression** selects 64 ProteinBERT features on the training partition.
  Ridge and ElasticNet use StandardScaler and float64. The regressors share
  sample weights. LightGBM uses the evaluation partition for early stopping.
