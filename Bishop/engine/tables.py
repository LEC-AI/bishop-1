"""Single-split numeric preparation and per-member feature recipes."""

import hashlib
import random

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import FunctionTransformer, LabelEncoder, MinMaxScaler, OneHotEncoder, OrdinalEncoder
from sklearn.utils.validation import check_X_y, check_array

from .basis import SparseSafeScale, rebalance


def _levels(series):
    kind = series.dtype
    return (
        pd.api.types.is_object_dtype(kind)
        or isinstance(kind, pd.CategoricalDtype)
        or (pd.api.types.is_string_dtype(kind) and not pd.api.types.is_numeric_dtype(kind))
    )


def _training_dates(column):
    """Detect timestamp columns from training rows and ignore numeric strings."""
    if pd.api.types.is_datetime64_any_dtype(column.dtype):
        return True
    if not (pd.api.types.is_object_dtype(column) or isinstance(column.dtype, pd.StringDtype)):
        return False
    if column.isna().all():
        return False
    try:
        pd.to_numeric(column)
    except (ValueError, TypeError):
        sample = column if len(column) <= 500 else column.sample(500, random_state=0)
        parsed = pd.to_datetime(sample, format="mixed", errors="coerce", utc=True)
        return parsed.isna().mean() <= 0.8
    return False


def _calendar_fields(frame, count):
    """Fit detection and missing timestamps on the training prefix only."""
    dates = [i for i in range(frame.shape[1]) if _training_dates(frame.iloc[:count, i])]
    if not dates:
        return frame
    fields = ("unix_ns", "year", "month", "day", "dayofweek")
    reserved = {str(name) for name in frame.columns}
    result = frame.iloc[:, [i for i in range(frame.shape[1]) if i not in dates]].copy()
    for i in dates:
        if any(f"__datetime_{i}__{field}" in reserved for field in fields):
            raise ValueError("A generated date feature would overwrite an input column.")
        pieces = [
            pd.to_datetime(part, format="mixed", errors="coerce", utc=True)
            for part in (frame.iloc[:count, i], frame.iloc[count:, i])
        ]
        fill = pieces[0].mean()
        if pd.isna(fill):
            raise ValueError(f"No valid training timestamps in column {i}.")
        values = pd.concat([part.fillna(fill) for part in pieces], ignore_index=True)
        result[f"__datetime_{i}__unix_ns"] = pd.to_numeric(values)
        for field in fields[1:]:
            result[f"__datetime_{i}__{field}"] = getattr(values.dt, field).astype(np.int64)
    result.columns = pd.RangeIndex(result.shape[1])
    return result


def class_matrix(context, query, *, dates=False):
    left = pd.DataFrame(context).copy().reset_index(drop=True)
    right = pd.DataFrame(query).copy().reset_index(drop=True)
    if not left.columns.is_unique or not left.columns.equals(right.columns):
        raise ValueError("Feature names must be unique and match in order")
    combined = pd.concat([left, right], ignore_index=True).copy().reset_index(drop=True)
    count = len(left)
    if dates:
        combined = _calendar_fields(combined, count)
    left, right = combined.iloc[:count].copy(), combined.iloc[count:].copy()
    for field in list(left):
        if not _levels(left[field]):
            continue
        try:
            codec = LabelEncoder()
            left[field] = codec.fit_transform(left[field])
            codes = {item: pos for pos, item in enumerate(codec.classes_)}
            right[field] = right[field].map(codes).astype(float)
        except (ValueError, TypeError):
            left, right = left.drop(columns=[field]), right.drop(columns=[field])
    design, held = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    keep = ~np.isnan(design).all(axis=0)
    scale = MinMaxScaler()
    if keep.all():
        a, b = scale.fit_transform(design), scale.transform(held)
    elif keep.any():
        a, b = np.full(design.shape, np.nan), np.full(held.shape, np.nan)
        a[:, keep] = scale.fit_transform(design[:, keep])
        b[:, keep] = scale.transform(held[:, keep])
    else:
        raise ValueError("No usable training features")
    return np.concatenate([a, b], axis=0).astype(np.float32)


def regression_matrix(context, response, query, *, dates=False):
    values = np.asarray(response, dtype=np.float64)
    center = float(values.mean())
    spread = float(values.std(ddof=1)) or 1.0
    validation = dict(accept_sparse=False, dtype=None, ensure_all_finite=False)
    design, targets = check_X_y(context, response, **validation)
    held = check_array(query, **validation)
    targets = (np.asarray(targets, dtype=np.float64) - center) / spread
    stack = np.concatenate([design, held], axis=0)
    if stack.dtype.kind in "?bBiufm":
        table = pd.DataFrame(stack, copy=False, dtype="float64")
    else:
        table = pd.DataFrame(stack, copy=True).convert_dtypes()
    numeric = table.select_dtypes(include=["number"]).columns
    if len(numeric):
        table[numeric] = table[numeric].astype("float64")
    table = table.copy().reset_index(drop=True).copy()
    if dates:
        table = _calendar_fields(table, len(targets))
    missing = "__MISSING__"
    texts = table.select_dtypes(include=["string", "object"]).columns
    if len(texts):
        table[texts] = table[texts].fillna(missing)
    levels = OrdinalEncoder(
        dtype=np.float64,
        handle_unknown="use_encoded_value",
        unknown_value=np.nan,
        encoded_missing_value=np.nan,
    )
    selector = make_column_selector(dtype_include=["category", "string", "bool"])
    mapper = ColumnTransformer(
        [("codes", levels, selector)],
        remainder=FunctionTransformer(),
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )
    mapper.fit(table.iloc[: len(targets)])
    result = mapper.transform(table)
    prefix = list(range(len(texts)))
    result[:, prefix] = np.where(table[texts] == missing, np.nan, result[:, prefix])
    return result, targets, center, spread


def _products(matrix, count, limit, key):
    width = matrix.shape[1]
    total = min(limit, width * (width + 1) // 2)
    scaler = SparseSafeScale(with_mean=False).fit(matrix[:count])
    rng = np.random.default_rng(key)
    first = rng.choice(np.arange(width), size=total, replace=True)
    second = np.full_like(first, -1)
    for pos in range(total):
        while second[pos] < 0:
            start = first[pos]
            used = second[first == start]
            choices = [k for k in range(start, width) if k not in used]
            if choices:
                second[pos] = rng.choice(choices)
            else:
                first[pos] = rng.choice(np.arange(width))
    normalized = scaler.transform(matrix)
    # Keep products inside the float32 range that the later transforms accept.
    products = np.clip(normalized[:, first] * normalized[:, second], -3e38, 3e38)
    return np.column_stack([normalized, products])


def _varying(matrix, count, discrete):
    training = matrix[:count]
    constant = (training[:1] == training).mean(axis=0) == 1.0
    mask = ~constant & ~np.isnan(training).all(axis=0)
    if not mask.any():
        raise ValueError("Training features are constant or missing")
    remapped = [pos for pos, prev in enumerate(np.where(mask)[0]) if prev in discrete]
    return matrix[:, mask], remapped


def _frequent(vector):
    histogram = np.unique(vector, return_counts=True)[1]
    return histogram.min() >= 10 and len(histogram) < len(vector) // 10


def _encode_categories(matrix, count, discrete, options, key):
    rule = options["encoding_strategy"]
    if rule in ("numeric", "none"):
        return matrix
    if rule == "onehot":
        encoder = OneHotEncoder(drop="if_binary", sparse_output=False, handle_unknown="ignore")
        stages = ColumnTransformer([("codes", encoder, discrete)], remainder="passthrough")
        stages.fit(matrix[:count])
        converted = np.concatenate(
            [stages.transform(matrix[:count]), stages.transform(matrix[count:])]
        )
        if options.get("onehot_size_fallback", True) and converted.size >= 1_000_000:
            return matrix
        return converted
    if not rule.startswith("ordinal"):
        raise ValueError(f"Unsupported category encoding {rule}")
    if rule == "ordinal_strict_feature_shuffled":
        discrete = [col for col in discrete if _frequent(matrix[:count, col])]
    mapper = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
    stages = ColumnTransformer([("codes", mapper, discrete)], remainder="passthrough")
    stages.fit(matrix[:count])
    converted = np.concatenate([stages.transform(matrix[:count]), stages.transform(matrix[count:])])
    if rule.endswith("_shuffled"):
        rng = np.random.default_rng(key)
        converted = np.array(converted, copy=True)
        for pos in range(len(discrete)):
            order = rng.permutation(len(stages.named_transformers_["codes"].categories_[pos]))
            column = converted[:, pos]
            valid = ~np.isnan(column)
            column[valid] = order[column[valid].astype(int)].astype(column.dtype)
    return converted


def _digest(vector):
    return int(hashlib.sha256(vector.tobytes()).hexdigest(), 16) % (10**12) / (10**12)


def _signatures(matrix, count, key):
    """Only training signatures participate in collision resolution."""
    salt = int(np.random.default_rng(key).integers(0, 65536))
    taken, next_offset = set(), {}
    feature = np.zeros(len(matrix), dtype=matrix.dtype)
    for pos, row in enumerate(matrix + salt):
        value = row.tobytes()
        offset = next_offset.get(value, 0)
        code = _digest(row if offset == 0 else row + offset)
        stalled = False
        while code in taken:
            offset += 1
            candidate = _digest(row + offset)
            if candidate == code:
                stalled = True
                break
            code = candidate
        if pos < count:
            taken.add(code)
            if stalled:
                next_offset.pop(value, None)
            else:
                next_offset[value] = offset + 1
        feature[pos] = code
    return np.column_stack([matrix, feature.reshape(-1, 1)])


class RecipeBook:
    def __init__(self, plans, seed):
        self.plans = plans
        self.adaptive_svd = False
        self.date_modes = [
            (item.get("DatetimePreprocessing") or {}).get("enabled", False) for item in plans
        ]
        self.policies = tuple(dict.fromkeys(self.date_modes))
        random.seed(seed)
        self.keys = [random.randint(0, 10000) for _ in range(len(plans) * 10)]
        generator = np.random.default_rng(seed)
        start = generator.integers(0, 1000)
        self.rotations = generator.choice(
            list(range(start, start + len(plans))), size=len(plans), replace=False
        )

    def matrices(self, sources, count):
        # Different members can use different date policies in the same ensemble.
        categories = {
            mode: [
                i for i, col in enumerate(data[:count].T)
                if count >= 100 and len(np.unique(col)) < 4
            ]
            for mode, data in sources.items()
        }
        for index, plan in enumerate(self.plans):
            # Reserve ten seeds per recipe, including one for the constant-column filter.
            keys = iter(self.keys[10 * index : 10 * (index + 1)])
            mode = self.date_modes[index]
            current = sources[mode].copy()
            discrete = categories[mode]
            if "PolynomialInteractionGenerator" in plan:
                limit = plan["PolynomialInteractionGenerator"]["max_interaction_features"]
                current = _products(current, count, limit, next(keys))
            next(keys)
            current, levels = _varying(current, count, discrete)
            current, levels = rebalance(
                current, count, levels, plan["RebalanceFeatureDistribution"], next(keys),
                adaptive_svd=self.adaptive_svd,
            )
            current = _encode_categories(
                current, count, levels, plan["CategoricalFeatureEncoder"], next(keys)
            )
            if plan.get("FingerprintFeatureEncoder"):
                current = _signatures(current, count, next(keys))
            order = np.arange(current.shape[1])
            mode = plan["FeatureShuffler"]["mode"]
            if mode == "rotate":
                order = np.roll(order, self.rotations[index])
            elif mode == "shuffle":
                order = np.random.default_rng(next(keys)).permutation(order)
            elif mode is not None:
                raise ValueError(f"Unknown column ordering {mode}")
            yield current[:, order]
