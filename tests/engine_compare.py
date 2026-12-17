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
- **Warnings** - the same categories, messages and source files, in the same
  order. The file is recorded so a change to ``stacklevel`` (which moves a
  warning from pointing at the caller to pointing at vidigi) is noticed.
- **Inputs** - a function must leave the frames it was given as it found them
  (``inputs_modified``), and, where pandas could otherwise make that a hazard,
  must not return arrays that share memory with them (``output_shares_input_memory``).
  Neither is required to be false - 2.0.0's ``generate_animation_df`` rewrites
  its input in place - only to be *the same* as the code being compared against.
"""

from __future__ import annotations

import base64
import copy
import math
import os
import warnings

import numpy as np
import pandas as pd

MAX_DIFFS = 12


def call(fn, *args, **kwargs) -> dict:
    """Run ``fn`` and record what happened, so an error is an outcome to compare
    rather than something that stops the run.

    Returns ``{"kind": "ok", "value": ..., ...}`` or ``{"kind": "error", "type":
    ..., "message": ..., ...}``, and in both cases:

    - ``warnings``: ``(category, message, file)`` for each warning, in order;
    - ``inputs_modified``: positions of the DataFrame arguments the call changed;
    - ``output_shares_input_memory``: whether the returned DataFrame holds arrays
      that are views of an argument's (always ``False`` under copy-on-write,
      where sharing is by design and safe).
    """
    frames = [(i, a) for i, a in enumerate(args) if isinstance(a, pd.DataFrame)]
    before = [
        (frame.copy(deep=True), copy.deepcopy(frame.attrs)) for _, frame in frames
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            value = fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - the point is to record it
            outcome = {
                "kind": "error",
                "type": type(exc).__name__,
                "message": str(exc),
            }
        else:
            outcome = {"kind": "ok", "value": value}

    outcome["warnings"] = _warning_summary(caught)
    outcome["inputs_modified"] = [
        i
        for (i, frame), (snapshot, attrs) in zip(frames, before)
        if diff_frames(snapshot, frame) or attrs != frame.attrs
    ]
    outcome["output_shares_input_memory"] = outcome["kind"] == "ok" and _shares_memory(
        outcome["value"], [frame for _, frame in frames]
    )
    return outcome


def _warning_summary(caught) -> list[tuple[str, str, str]]:
    return [
        (w.category.__name__, str(w.message), os.path.basename(w.filename))
        for w in caught
    ]


def _copy_on_write() -> bool:
    if int(pd.__version__.split(".")[0]) >= 3:
        return True
    return getattr(pd.options.mode, "copy_on_write", False) is True


def _shares_memory(value, frames) -> bool:
    if not isinstance(value, pd.DataFrame) or _copy_on_write():
        return False
    for frame in frames:
        for i in range(value.shape[1]):
            out = value.iloc[:, i].to_numpy()
            for j in range(frame.shape[1]):
                if np.may_share_memory(out, frame.iloc[:, j].to_numpy()):
                    return True
    return False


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


def sort_points_by_id(figure: dict) -> dict:
    """A normalised figure with each trace's points put in ``ids`` order.

    ``generate_animation`` orders points with a single-key ``sort_values``, whose
    default quicksort is not stable, so the order of points that tie on the key
    is whatever numpy's sort produced - which can depend on the numpy build and
    the CPU. Comparing figures this way separates "same figure, points listed in
    a different order" (harmless to what is drawn) from a real difference.
    """
    out = copy.deepcopy(figure)
    traces = list(out.get("data", []))
    for frame in out.get("frames", []):
        traces.extend(frame.get("data", []))
    for trace in traces:
        ids = trace.get("ids")
        if not isinstance(ids, list):
            continue
        n = len(ids)
        order = sorted(range(n), key=lambda i: repr(ids[i]))

        def reorder(value, n=n, order=order):
            if isinstance(value, list) and len(value) == n:
                return [value[i] for i in order]
            return value

        for key, value in list(trace.items()):
            if isinstance(value, dict):
                trace[key] = {k: reorder(v) for k, v in value.items()}
            else:
                trace[key] = reorder(value)
    return out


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


def diff_outcomes(
    expected: dict, actual: dict, ignore_point_order: bool = False
) -> list[str]:
    """Compare two results of :func:`call`; returns a list of differences.

    ``ignore_point_order`` puts each figure trace's points in ``ids`` order first
    (see :func:`sort_points_by_id`); it is for diagnosing a figure difference, not
    for deciding that two engines agree.
    """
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
            if ignore_point_order:
                e_value, a_value = (
                    sort_points_by_id(e_value),
                    sort_points_by_id(a_value),
                )
            diffs.extend(diff_values(e_value, a_value))
        elif type(e_value) is not type(a_value):
            diffs.append(
                f"value type {type(e_value).__name__} != {type(a_value).__name__}"
            )

    for key in ("warnings", "inputs_modified", "output_shares_input_memory"):
        if expected.get(key) != actual.get(key):
            diffs.append(
                f"[{key}] expected {expected.get(key)} but got {actual.get(key)}"
            )
    return diffs


def _describe(outcome: dict) -> str:
    if outcome["kind"] == "error":
        return f"{outcome['type']}({outcome['message'][:150]!r})"
    return "a result"
