"""Read ordered ensemble members and expand shared preprocessing profiles."""

import json
from pathlib import Path


# The execution engine consumes a fresh plan for each member.
_SCALES = {
    "identity": None,
    "power": "power",
    "robust": "robust",
    "kernel_uniform": "kernel_uniform",
    "kernel_normal": "kernel_normal",
    "uniform_5": "uniform_5",
    "uniform_10": "uniform_10",
    "uniform_full": "uniform_full",
    "normal_5": "normal_5",
    "normal_10": "normal_10",
    "normal_full": "normal_full",
}
_CATEGORIES = {
    "ordinal": "ordinal",
    "permuted": "permuted",
    "frequent": "frequent",
    "indicators": "indicators",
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
    plan = {
        "feature_transform": {"transforms": [transform], "keep_raw": keep, "include_categories": joint, "rank": rank},
        "categories": _choice(entry, "categories", _CATEGORIES, "permuted"),
        "order": _choice(entry, "order", _ORDERS, "fixed"),
        "dates": _flag(entry, "dates"),
    }
    if "products" in entry:
        plan["products"] = _positive(entry, "products")
    if _flag(entry, "signature"):
        plan["row_signature"] = True
    return plan


def read_plans(source):
    """Keep the declared order because it determines per-member random seeds."""
    document = source if isinstance(source, dict) else json.loads(Path(source).read_text("utf-8"))
    if not isinstance(document, dict):
        raise TypeError("Expected a JSON object for the ensemble")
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
