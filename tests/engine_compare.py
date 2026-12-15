"""Helpers for checking that two vidigi implementations produce the same output.

Used by the parity tests (one engine against its "legacy" twin) and by
``dev/engine_baseline.py`` (the current code against a capture taken from the
released vidigi 2.0.0). Kept free of pytest and of any vidigi import, so the
baseline script can load it under any vidigi version.

What "the same" means here:

- **DataFrames** - ``pandas.testing.assert_frame_equal(check_exact=True)``, which
  also checks dtypes, column order and the index.
- **Figures** - the ``fig.to_dict()`` content after :func:`normalise_figure`.
  Types are compared strictly (``5`` is not ``5.0``, ``True`` is not ``1``) and
  NaN equals NaN. Only the order of keys inside an object is ignored: plotly
  orders a validated trace's properties by its constructor, while a figure that
  has properties assigned afterwards appends them, so the serialised text can
  differ in key order with no effect on what is drawn.
- **Errors** - the same exception type and message.
- **Warnings** - the same categories and messages, in the same order.
"""

from __future__ import annotations

import base64
import math
import warnings

import numpy as np
import pandas as pd

MAX_DIFFS = 12


def call(fn, *args, **kwargs) -> dict:
    """Run ``fn`` and record what happened, so an error is an outcome to compare
    rather than something that stops the run.

    Returns ``{"kind": "ok", "value": ..., "warnings": [...]}`` or
    ``{"kind": "error", "type": ..., "message": ..., "warnings": [...]}``.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            value = fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - the point is to record it
            return {
                "kind": "error",
                "type": type(exc).__name__,
                "message": str(exc),
                "warnings": _warning_summary(caught),
            }
    return {"kind": "ok", "value": value, "warnings": _warning_summary(caught)}


def _warning_summary(caught) -> list[tuple[str, str]]:
    return [(w.category.__name__, str(w.message)) for w in caught]


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #


def normalise_figure(fig) -> dict:
    """``fig.to_dict()`` with every array unpacked to plain Python values.

    Plotly 6 serialises numeric arrays as ``{"dtype", "bdata"}`` (base64) while
    plotly 5 leaves them as lists, and a figure can hold numpy arrays, tuples or
    lists for the same data. All of those become nested lists of Python scalars.
    """
    return _normalise(fig.to_dict())


def _normalise(obj):
    if isinstance(obj, dict):
        if "bdata" in obj and "dtype" in obj:
            return _decode_bdata(obj)
        return {str(key): _normalise(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalise(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return [_normalise(value) for value in obj.tolist()]
    if isinstance(obj, np.generic):
        return _normalise(obj.item())
    return obj


def _decode_bdata(encoded: dict):
    array = np.frombuffer(
        base64.b64decode(encoded["bdata"]), dtype=np.dtype(encoded["dtype"])
    )
    shape = encoded.get("shape")
    if shape is not None:
        if isinstance(shape, str):
            shape = [int(part) for part in shape.split(",")]
        array = array.reshape(shape)
    return _normalise(array.tolist())


def diff_values(expected, actual, path: str = "") -> list[str]:
    """Describe where two normalised structures differ (empty if they do not).

    Stops after ``MAX_DIFFS`` differences so one early divergence cannot flood
    the output with everything downstream of it.
    """
    diffs: list[str] = []
    _diff(expected, actual, path or "<root>", diffs)
    return diffs


def _diff(expected, actual, path, diffs):
    if len(diffs) >= MAX_DIFFS:
        return
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in expected.keys() - actual.keys():
            diffs.append(f"{path}.{key}: missing from actual")
        for key in actual.keys() - expected.keys():
            diffs.append(f"{path}.{key}: not in expected")
        for key in expected.keys() & actual.keys():
            _diff(expected[key], actual[key], f"{path}.{key}", diffs)
        return
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            diffs.append(f"{path}: length {len(expected)} != {len(actual)}")
            return
        for i, (e, a) in enumerate(zip(expected, actual)):
            _diff(e, a, f"{path}[{i}]", diffs)
        return
    if type(expected) is not type(actual):
        diffs.append(
            f"{path}: type {type(expected).__name__} != {type(actual).__name__}"
            f" ({expected!r} vs {actual!r})"
        )
        return
    if isinstance(expected, float) and math.isnan(expected) and math.isnan(actual):
        return
    if expected != actual:
        diffs.append(f"{path}: {expected!r} != {actual!r}")


# --------------------------------------------------------------------------- #
# DataFrames
# --------------------------------------------------------------------------- #


def diff_frames(expected: pd.DataFrame, actual: pd.DataFrame) -> list[str]:
    """Describe where two DataFrames differ (empty if they do not)."""
    try:
        pd.testing.assert_frame_equal(expected, actual, check_exact=True)
    except AssertionError as exc:
        return [" ".join(str(exc).split())[:600]]
    return []


# --------------------------------------------------------------------------- #
# Outcomes
# --------------------------------------------------------------------------- #


def diff_outcomes(expected: dict, actual: dict) -> list[str]:
    """Compare two results of :func:`call`; returns a list of differences."""
    diffs: list[str] = []

    if expected["kind"] != actual["kind"]:
        return [f"expected {_describe(expected)} but got {_describe(actual)}"]

    if expected["kind"] == "error":
        if (expected["type"], expected["message"]) != (
            actual["type"],
            actual["message"],
        ):
            diffs.append(f"expected {_describe(expected)} but got {_describe(actual)}")
    else:
        e_value, a_value = expected["value"], actual["value"]
        if isinstance(e_value, pd.DataFrame) and isinstance(a_value, pd.DataFrame):
            diffs.extend(diff_frames(e_value, a_value))
        elif isinstance(e_value, dict) and isinstance(a_value, dict):
            diffs.extend(diff_values(e_value, a_value))
        elif type(e_value) is not type(a_value):
            diffs.append(
                f"value type {type(e_value).__name__} != {type(a_value).__name__}"
            )

    if expected["warnings"] != actual["warnings"]:
        diffs.append(
            f"[warnings] expected {expected['warnings']} but got {actual['warnings']}"
        )
    return diffs


def _describe(outcome: dict) -> str:
    if outcome["kind"] == "error":
        return f"{outcome['type']}({outcome['message'][:150]!r})"
    return "a result"
