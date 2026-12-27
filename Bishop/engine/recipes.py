"""Read ordered ensemble members and expand shared preprocessing profiles."""

import json
from pathlib import Path


# The execution engine consumes a fresh plan for each member.
_SCALES = {
    "identity": None,
    "power": "power",
    "robust": "robust",
    "kernel_uniform": "kdi_uni",
    "kernel_normal": "kdi_norm",
    "uniform_5": "quantile_uniform_5",
    "uniform_10": "quantile_uniform_10",
    "uniform_full": "quantile_uniform_all_data",
    "normal_5": "quantile_norm_5",
    "normal_10": "quantile_norm_10",
    "normal_full": "quantile_norm_all_data",
}
_CATEGORIES = {
    "ordinal": "ordinal",
    "permuted": "ordinal_shuffled",
    "frequent": "ordinal_strict_feature_shuffled",
    "indicators": "onehot",
    "numeric": "numeric",
    "none": "none",
}
_ORDERS = {"fixed": None, "rotate": "rotate", "shuffle": "shuffle"}


def _fields(data, allowed, location):
    if not isinstance(data, dict):
        raise TypeError(f"{location} must be a JSON object")
    if unknown := data.keys() - allowed:
        raise ValueError(f"Unknown options in {location}: {sorted(unknown)}")


def _flag(data, name):
    value = data.get(name, False)
    if type(value) is not bool:
        raise TypeError(f"{name} must be a boolean")
    return value


def _positive(data, name):
    value = data[name]
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _choice(data, key, options, default=None):
    label = data.get(key, default)
    if not isinstance(label, str) or label not in options:
        raise ValueError(f"Invalid {key} {label!r}, expected one of {sorted(options)}")
    return options[label]


def _profile(name, spec):
    _fields(spec, {"scale", "include_categories", "keep_raw", "rank"}, f"profile {name}")
    transform = _choice(spec, "scale", _SCALES)
    rank = _positive(spec, "rank") if "rank" in spec else None
    return transform, _flag(spec, "keep_raw"), _flag(spec, "include_categories"), rank


def _member(position, entry, profiles):
    _fields(entry, {"profile", "categories", "order", "dates", "products", "signature"},
            f"member {position}")
    transform, keep, joint, rank = _choice(entry, "profile", profiles)
    distribution = {
        "worker_tags": [transform],
        "original_flag": keep,
        "discrete_flag": joint,
        "svd_tag": "svd" if rank is not None else None,
    }
    if rank is not None:
        distribution["svd_max_components"] = rank
    encoding = _choice(entry, "categories", _CATEGORIES, "permuted")
    category = {"encoding_strategy": encoding}
    if encoding == "onehot":
        category["onehot_size_fallback"] = False

    plan = {
        "RebalanceFeatureDistribution": distribution,
        "CategoricalFeatureEncoder": category,
        "FeatureShuffler": {"mode": _choice(entry, "order", _ORDERS, "fixed")},
        "DatetimePreprocessing": {
            "enabled": _flag(entry, "dates"),
            "detection_scope": "train",
            "fit_scope": "train",
        },
    }
    if "products" in entry:
        plan["PolynomialInteractionGenerator"] = {
            "max_interaction_features": _positive(entry, "products")
        }
    if _flag(entry, "signature"):
        plan["FingerprintFeatureEncoder"] = True
    return plan


def read_plans(source):
    """Keep the declared order because it determines per-member random seeds."""
    document = source if isinstance(source, dict) else json.loads(Path(source).read_text("utf-8"))
    if not isinstance(document, dict):
        raise TypeError("Expected a JSON object for the ensemble")
    if "pipelines" in document and "version" not in document:
        return _expanded_plans(document)
    _fields(document, {"version", "profiles", "members"}, "ensemble")
    if type(document.get("version")) is not int or document["version"] != 1:
        raise ValueError("Unsupported ensemble version")
    profiles, members = document.get("profiles"), document.get("members")
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("Expected a nonempty profiles object")
    if not isinstance(members, list) or not members:
        raise ValueError("Expected an ordered, nonempty members array")
    bank = {name: _profile(name, spec) for name, spec in profiles.items()}
    return [_member(i, entry, bank) for i, entry in enumerate(members, 1)]


def _expanded_plans(config):
    """Accept previously exported, fully expanded inference configurations."""
    if not config.get("pipelines") or config.get("feature_encoder_mode") != "train_unknown_nan":
        raise ValueError("Expected nonempty train_unknown_nan pipelines")
    if (
        config.get("feature_view_strategy", "disabled") != "disabled"
        or config.get("fixed_feature_views", {}).get("enabled")
    ):
        raise ValueError("The supplied recipe requires unsupported feature views")
    # This legacy field budgets the component count, independently of solver selection.
    if (config.get("adaptive_svd") or {}).get("enabled"):
        raise ValueError("Memory-based SVD rank reduction is not supported")
    valid = {
        "RebalanceFeatureDistribution",
        "FeatureShuffler",
        "CategoricalFeatureEncoder",
        "PolynomialInteractionGenerator",
        "FingerprintFeatureEncoder",
        "DatetimePreprocessing",
    }
    for item in config["pipelines"]:
        policy = item.get("DatetimePreprocessing")
        if policy is not None:
            if not isinstance(policy, dict) or not isinstance(policy.get("enabled", False), bool):
                raise TypeError("Expected a date policy with a boolean enabled flag.")
            if set(policy) - {"enabled", "detection_scope", "fit_scope"}:
                raise ValueError("Unknown date preprocessing option.")
            if any(policy.get(key, "train") != "train" for key in ("detection_scope", "fit_scope")):
                raise ValueError("Dates must be detected and fitted on the training rows.")
        if extra := set(item) - valid:
            raise ValueError(f"Unsupported recipe steps: {sorted(extra)}")
    return config["pipelines"]
