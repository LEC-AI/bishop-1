"""Check that BishopRegressor.predict_distribution gives the values of predict, with valid bins. Needs a GPU.
Usage: python eval/check_predict_distribution.py <folder with Bishop-1_reg.safetensors>"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from Bishop.estimators import BishopRegressor

X, y = load_diabetes(return_X_y=True, as_frame=True)
X = X.assign(group=pd.Categorical(np.where(X["sex"] > 0, "a", "b")))  # one category column
train, test = slice(0, 350), slice(350, None)
model = BishopRegressor(model_path=os.path.join(sys.argv[1], "Bishop-1_reg.safetensors"), random_state=0).fit(X[train], y[train])
predicted = model.predict(X[test])
values, edges, probabilities = model.predict_distribution(X[test])
print("largest gap between the values and predict", float(np.abs(values - predicted).max()), "| edges", edges.shape, "| probabilities", probabilities.shape)
assert np.allclose(values, predicted, rtol=1e-6, atol=0), "values differ from predict"
assert edges.shape == (5001,) and (np.diff(edges) > 0).all() and np.isfinite(edges).all(), "bin edges"
assert probabilities.shape == (len(predicted), 5000) and probabilities.min() >= 0 and abs(probabilities.sum(1) - 1).max() < 1e-4, "bin probabilities"
print("PASS")
