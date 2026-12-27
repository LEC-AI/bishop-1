"""scikit-learn style classes: BishopClassifier and BishopRegressor. Default settings; the seed is random_state. Runs on the first visible CUDA GPU."""
import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.preprocessing import LabelEncoder

from . import create_estimator
from .engine.pooling import _mass_on_grid, _tail_average, label_orders
from .engine.tables import RecipeBook, class_matrix, regression_matrix
from .runtime import reset_rng


def class_codes(classes, members, seed, groups=10):
    """A members x classes table of groups. Each row is a random balanced split of the classes."""
    rng = np.random.default_rng(seed + 7_000_003)
    while True:
        book = np.stack([rng.permutation(np.arange(classes) % groups) for _ in range(members)])
        if len(np.unique(book.T, axis=0)) == classes:
            return book


class _Base(BaseEstimator):
    _task = None

    def __init__(self, model_path=None, random_state=0):
        self.model_path = model_path
        self.random_state = random_state

    def _load(self):
        self.model_ = create_estimator(self._task, model_path=self.model_path, autobatch=True, adaptive_svd=True)
        self._seed()

    def _seed(self):
        m = self.model_
        m.key = int(self.random_state or 0)
        m.recipes = RecipeBook(m.recipes.plans, m.key)
        m.adaptive_svd = True
        m.label_encoder = LabelEncoder()

    def _frame(self, X):
        X = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        X.columns = [str(c) for c in X.columns]
        return X.reset_index(drop=True)


class BishopRegressor(RegressorMixin, _Base):
    _task = "regression"

    def fit(self, X, y):
        self.X_, self.y_ = self._frame(X), np.asarray(y, dtype=float).ravel()
        self._load()
        return self

    def predict(self, X):
        self._seed()
        return np.asarray(self.model_.infer(self.X_, self.y_, self._frame(X), task_type="Regression")).reshape(-1)

    def predict_distribution(self, X):
        """Values as predict returns them, bin edges in target units (bins + 1,) and bin probabilities (rows, bins)."""
        self._seed()
        m, X = self.model_, self._frame(X)
        reset_rng(deterministic=m.deterministic)
        m.autobatch_stats = []
        tables = {}
        for mode in m.recipes.policies:
            tables[mode], y, center, spread = regression_matrix(self.X_, self.y_, X, dates=mode)
        scores = [m._evaluate(table, y.copy(), None) for table in m.recipes.matrices(tables, len(y))]
        # The steps of pooling.response_mean, keeping the bin probabilities it reduces to one value per row.
        grid, t = m.core._reg_borders.cpu(), m.regression_temperature
        mass = torch.stack([_mass_on_grid(s[0] if t == 1.0 else s[0].float() / t, grid) for s in scores]).mean(0)
        density = torch.softmax(mass.log().float(), -1)
        widths = grid[1:] - grid[:-1]
        expectation = grid[:-1] + widths / 2
        expectation[0] = -_tail_average(widths[0]) + grid[1]
        expectation[-1] = _tail_average(widths[-1]) + grid[-2]
        values = (density @ expectation).double().numpy() * spread + center
        return values, grid.double().numpy() * spread + center, density.double().numpy()


class BishopClassifier(ClassifierMixin, _Base):
    _task = "classification"

    def fit(self, X, y):
        self.X_ = self._frame(X)
        self.classes_, self.y_ = np.unique(np.asarray(y).ravel(), return_inverse=True)
        self._load()
        return self

    def predict_proba(self, X):
        self._seed()
        X = self._frame(X)
        if len(self.classes_) <= 10:
            p = np.asarray(self.model_.infer(self.X_, self.y_, X, task_type="Classification"), dtype=float)
        else:
            p = self._many_classes(X)
        return p / p.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]

    def _many_classes(self, X):
        """Above 10 classes each member sees its own grouping; a class scores the mean log probability of its groups."""
        m, y = self.model_, self.y_
        reset_rng(deterministic=m.deterministic)
        m.autobatch_stats = []
        book = class_codes(len(self.classes_), len(m.recipes.plans), m.key)
        tables = {mode: class_matrix(self.X_, X, dates=mode) for mode in m.recipes.policies}
        total = 0
        for table, row, order in zip(m.recipes.matrices(tables, len(y)), book, label_orders(10, len(book), m.key), strict=True):
            total = total + torch.log_softmax(m._evaluate(table, order[row[y]], order).float(), 1).numpy()[:, row]
        total = total / len(book)
        return np.exp(total - total.max(1, keepdims=True))
