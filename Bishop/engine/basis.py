"""Fit ensemble distribution transforms on the training prefix only."""

from __future__ import annotations

import logging
import warnings
from functools import lru_cache

import numpy as np
from kditransform import KDITransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)
from sklearn.utils import resample
from sklearn.utils.validation import check_is_fitted

_log = logging.getLogger(__name__)


class SparseSafeScale(StandardScaler):
    def fit(self, X, y=None, sample_weight=None):
        absent = np.isnan(X).all(axis=0)
        if not absent.any():
            return super().fit(X, y, sample_weight)
        usable = np.array(X, dtype=np.float64, copy=True)
        usable[:, absent] = 0.0
        super().fit(usable, y, sample_weight)
        for stats in (self.mean_, self.var_, self.scale_):
            if stats is not None:
                stats[absent] = np.nan
        if isinstance(self.n_samples_seen_, np.ndarray):
            self.n_samples_seen_[absent] = 0
        return self


class StableYeoJohnson(PowerTransformer):
    """Preserve the original values when the fitted distribution is unstable."""

    def fit_transform(self, X, y=None):
        matrix = np.asarray(X)
        bounds = np.full((2, matrix.shape[1]), np.nan)
        for pos, vector in enumerate(matrix.T):
            valid = vector[np.isfinite(vector)]
            if valid.size:
                bounds[:, pos] = valid.min(), valid.max()
        self.bounds_ = bounds
        scaled = super().fit_transform(X, y)
        self.bypass_ = np.flatnonzero((np.abs(np.nanvar(scaled, axis=0) - 1.0) > 0.001) | (scaled > 100).any(axis=0))
        return scaled

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def transform(self, X):
        try:
            scaled = super().transform(X)
        except ValueError as exc:
            if "contains infinity" not in str(exc) and "too large for dtype('float32')" not in str(exc):
                raise
            raw = np.asarray(X)
            limited = raw.copy()
            for pos, (lo, hi) in enumerate(self.bounds_.T):
                if np.isfinite(lo) and np.isfinite(hi):
                    np.clip(limited[:, pos], lo, hi, out=limited[:, pos])
            if np.array_equal(raw, limited, equal_nan=True):
                raise
            scaled = super().transform(limited)
            # Clip only the rows that overflow, so no row depends on the others.
            for row in np.flatnonzero(((raw != limited) & ~np.isnan(raw)).any(axis=1)):
                try:
                    scaled[row] = super().transform(raw[row : row + 1])[0]
                    limited[row] = raw[row]
                except ValueError:
                    pass
            X = limited
        if self.bypass_.size:
            scaled[:, self.bypass_] = X[:, self.bypass_]
        return scaled

    def _yeo_johnson_optimize(self, x):
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="overflow encountered", category=RuntimeWarning)
                fitted = super()._yeo_johnson_optimize(x)
        except Exception:
            return 1.0
        return fitted if np.isfinite(fitted) else 1.0  # 1 leaves the values unchanged


class EmpiricalRanks(QuantileTransformer):
    def _dense_fit(self, X, random_state):
        if self.subsample < len(X):
            X = resample(X, replace=False, n_samples=self.subsample, random_state=random_state)
        cuts = np.nanpercentile(X, self.references_ * 100, axis=0)
        self.quantiles_ = np.maximum.accumulate(cuts)


class KernelRanks(KDITransformer):
    def _more_tags(self):
        return {"allow_nan": True}

    def fit(self, X, y=None):
        array = np.asarray(X)
        return super().fit(np.where(np.isnan(array), np.nanmean(array, axis=0), array), y)

    def transform(self, X):
        missing = np.isnan(X)
        centers = np.nanmean(X, axis=0)
        centers = np.where(np.isnan(centers), 0, centers)
        projected = super().transform(np.where(missing, centers, X))
        np.putmask(projected, missing, np.nan)
        return projected


def _finite_or_missing(array):
    return np.nan_to_num(array, nan=np.nan, neginf=np.nan, posinf=np.nan)


def _sanitize():
    return FunctionTransformer(func=_finite_or_missing, check_inverse=False)


def _fill():
    return SimpleImputer(strategy="mean", keep_empty_features=True)


def _axis_transform(tag, count, key):
    if tag == "power":
        # Share the imputer between both passes, as in the reference computation.
        fill = _fill()
        return Pipeline(
            [
                ("power", StableYeoJohnson()),
                ("before", _sanitize()),
                ("fill", fill),
                ("standardize", SparseSafeScale()),
                ("after", _sanitize()),
                ("refill", fill),
            ]
        )
    if tag == "robust":
        return RobustScaler(unit_variance=True)
    if tag is None:
        return FunctionTransformer()
    if tag in ("kdi_uni", "kdi_norm"):
        distribution = "uniform" if tag == "kdi_uni" else "normal"
        return KernelRanks(alpha=1.0, output_distribution=distribution)
    if not tag.startswith("quantile_"):
        raise ValueError(f"Unknown feature transform {tag}")
    cap = count if tag.endswith("_all_data") else 10000
    width = max(count // (10 if tag.endswith("_10") else 5), 2)
    return EmpiricalRanks(
        n_quantiles=max(1, min(width, count, cap)),
        subsample=cap,
        random_state=key,
        output_distribution="uniform" if "_uniform_" in tag else "normal",
    )


@lru_cache(maxsize=1)
def _load_cuml_reducer():
    """Import the optional CUDA implementation only for adaptive fits."""
    try:
        from cuml.decomposition import TruncatedSVD as CudaReducer
    except Exception as exc:
        # Importing cuML can also fail when a CUDA shared library is missing.
        warnings.warn(
            f"cuML SVD is unavailable ({type(exc).__name__}: {exc}). Using ARPACK.",
            RuntimeWarning,
            stacklevel=3,
        )
        return None
    return CudaReducer


class _RankReducer(TransformerMixin, BaseEstimator):
    """Choose a backend on the training rows and reuse the fitted basis for queries."""

    def __init__(self, rank, *, seed=None, limits=None, iterations=15):
        self.rank = rank
        self.seed = seed
        self.limits = limits
        self.iterations = iterations

    def _solver_order(self, height, width):
        bounds = self.limits or {}
        wide = width > bounds.get("wide_feat", 256) and self.rank <= bounds.get("wide_k", 10)
        small = height < bounds.get("small_rows", 500) and self.rank <= bounds.get("small_k", 15)
        medium = height < bounds.get("base_rows", 2000) and self.rank <= bounds.get("base_k", 10)
        if wide or small or medium:
            return ("arpack", "jacobi", "full")
        return ("jacobi", "full", "arpack")

    def _make_reducer(self, method, cuda_type):
        params = dict(algorithm=method, n_components=self.rank, random_state=self.seed)
        if method == "arpack":
            return TruncatedSVD(**params)
        return cuda_type(**params, n_iter=self.iterations, output_type="numpy")

    def fit(self, X, y=None):
        """Try each solver once at the original rank and seed."""
        self.__dict__.pop("reducer_", None)
        self.__dict__.pop("backend_", None)
        cuda_type = _load_cuml_reducer()
        methods = ("arpack",) if cuda_type is None else self._solver_order(*X.shape)
        for position, method in enumerate(methods):
            try:
                candidate = self._make_reducer(method, cuda_type)
                candidate.fit(X)
            except Exception as exc:
                if position == len(methods) - 1:
                    if method == "arpack":
                        raise
                    raise RuntimeError("All SVD solvers failed to fit the training data.") from exc
                warnings.warn(
                    f"SVD solver {method} failed ({type(exc).__name__}: {exc}). Trying {methods[position + 1]}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                candidate = None
                continue
            self.reducer_ = candidate
            self.backend_ = "sklearn" if method == "arpack" else f"cuml:{method}"
            _log.info("SVD backend=%s shape=%s rank=%d", self.backend_, X.shape, self.rank)
            break
        return self

    def transform(self, X):
        """Keep the fitted reducer's native precision."""
        check_is_fitted(self, "reducer_")
        return np.asarray(self.reducer_.transform(X))


def _append_components(columns, rank, seed, *, adaptive_svd=False, options=None):
    if adaptive_svd:
        limits = {
            name.removeprefix("svd_"): value for name, value in (options or {}).items() if name.startswith("svd_")
        }
        reducer = _RankReducer(rank, seed=seed, limits=limits)
    else:
        reducer = TruncatedSVD(algorithm="arpack", n_components=rank, random_state=seed)
    latent = Pipeline(
        [
            ("before", _sanitize()),
            ("fill", _fill()),
            ("scale", SparseSafeScale(with_mean=False)),
            ("after", _sanitize()),
            ("refill", _fill()),
            ("projection", reducer),
        ]
    )
    combined = FeatureUnion([("base", FunctionTransformer()), ("latent", latent)])
    return Pipeline([("columns", columns), ("expand", combined)])


def rebalance(matrix, count, discrete, options, key, *, adaptive_svd=False):
    width = matrix.shape[1]
    indices = list(range(width))
    continuous = [i for i in indices if i not in discrete]
    joint = options["discrete_flag"]
    selected = discrete + continuous if joint else continuous
    stages = []
    if options["original_flag"]:
        stages.append(("raw", "passthrough", indices))
        categories = discrete
    elif joint:
        categories = []
    else:
        stages.append(("levels", "passthrough", discrete))
        categories = list(range(len(discrete)))
    for name in options["worker_tags"]:
        stages.append((name or "identity", _axis_transform(name, count, key), selected))
    transform = ColumnTransformer(stages, remainder="drop", sparse_threshold=0.0)
    if options["svd_tag"] == "svd" and width >= 2:
        rank = max(1, min(count // 10 + 1, width // 2, options.get("svd_max_components", width)))
        transform = _append_components(transform, rank, key, adaptive_svd=adaptive_svd, options=options)
    train, query = matrix[:count], matrix[count:]
    transform.fit(train)
    return (
        np.concatenate([transform.transform(train), transform.transform(query)], axis=0),
        categories,
    )
