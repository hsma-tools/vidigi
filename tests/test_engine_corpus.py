"""Tests for the support code behind the engine parity checks.

``tests/engine_compare.py`` and ``tests/engine_corpus.py`` decide whether a faster
implementation is allowed to replace an existing one, so a bug in either - a
comparison that is too lenient, a case that silently stops being run - would
quietly weaken every check built on them. These pin their behaviour.
"""

import base64

import numpy as np
import pandas as pd
import pytest

from tests import engine_corpus as corpus
from tests.engine_compare import (
    call,
    diff_frames,
    diff_outcomes,
    diff_values,
    normalise_figure,
)

# --------------------------------------------------------------------------- #
# Comparison helpers
# --------------------------------------------------------------------------- #


def test_types_are_compared_strictly():
    """5 and 5.0 draw the same but are different outputs; a lenient comparison
    would let a change of dtype through."""
    assert diff_values({"a": [5]}, {"a": [5.0]})
    assert diff_values({"a": True}, {"a": 1})
    assert diff_values({"a": "1"}, {"a": 1})


def test_nan_equals_nan_and_key_order_is_ignored():
    assert not diff_values({"a": float("nan"), "b": 2}, {"b": 2, "a": float("nan")})


def test_missing_and_extra_keys_are_reported_both_ways():
    assert diff_values({"a": 1, "b": 2}, {"a": 1})
    assert diff_values({"a": 1}, {"a": 1, "b": 2})


def test_lists_of_different_length_are_reported():
    assert diff_values({"a": [1, 2]}, {"a": [1, 2, 3]})


def test_base64_arrays_decode_to_the_values_a_list_would_hold():
    """Plotly 6 serialises numeric arrays as base64; plotly 5 as lists."""
    encoded = {
        "dtype": "f8",
        "bdata": base64.b64encode(np.array([1.5, 2.5]).tobytes()).decode(),
    }
    assert diff_values({"x": [1.5, 2.5]}, {"x": _decode(encoded)}) == []


def _decode(encoded):
    from tests.engine_compare import _normalise

    return _normalise(encoded)


def test_a_figure_is_normalised_whatever_array_type_holds_its_data():
    import plotly.graph_objects as go

    from_array = go.Figure(go.Scatter(x=np.array([1.0, 2.0]), y=np.array([3, 4])))
    from_list = go.Figure(go.Scatter(x=[1.0, 2.0], y=[3, 4]))

    assert diff_values(normalise_figure(from_array), normalise_figure(from_list)) == []


def test_frames_differing_only_by_dtype_are_reported():
    left = pd.DataFrame({"a": [1, 2]})

    assert diff_frames(left, left.copy()) == []
    assert diff_frames(left, left.astype("float64"))
    assert diff_frames(left, left.iloc[::-1])
    assert diff_frames(left, left.rename(columns={"a": "b"}))


def test_call_records_an_error_as_an_outcome():
    def fails():
        raise KeyError("missing")

    outcome = call(fails)

    assert outcome["kind"] == "error"
    assert (outcome["type"], outcome["message"]) == ("KeyError", "'missing'")


def test_call_records_warnings_in_order():
    import warnings

    def warns():
        warnings.warn("first", UserWarning)
        warnings.warn("second", DeprecationWarning)
        return 1

    assert call(warns)["warnings"] == [
        ("UserWarning", "first"),
        ("DeprecationWarning", "second"),
    ]


def test_outcomes_differ_on_error_type_message_and_warnings():
    def ok():
        return pd.DataFrame({"a": [1]})

    def raises(exc):
        def fn():
            raise exc

        return fn

    assert not diff_outcomes(call(ok), call(ok))
    assert diff_outcomes(call(ok), call(raises(ValueError("x"))))
    assert not diff_outcomes(
        call(raises(ValueError("x"))), call(raises(ValueError("x")))
    )
    assert diff_outcomes(call(raises(ValueError("x"))), call(raises(KeyError("x"))))
    assert diff_outcomes(call(raises(ValueError("x"))), call(raises(ValueError("y"))))


# --------------------------------------------------------------------------- #
# Corpus integrity
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "cases",
    [
        corpus.RESHAPE_CASES,
        corpus.POSITIONED_CASES,
        corpus.FIGURE_CASES,
        corpus.END_TO_END_CASES,
        corpus.ANALYSIS_CASES,
    ],
    ids=["reshape", "positioned", "figures", "end_to_end", "analysis"],
)
def test_case_names_are_unique(cases):
    """Results are keyed by name, so a duplicate would silently overwrite a case."""
    names = [case.name for case in cases]

    assert len(names) == len(set(names))


def test_every_case_refers_to_something_that_exists():
    for case in corpus.RESHAPE_CASES:
        assert case.log in corpus.LOG_BUILDERS, case.name
    for case in corpus.POSITIONED_CASES:
        assert case.reshape in corpus.RESHAPE_BY_NAME, case.name
        corpus.positions(case.positions)
    for case in corpus.FIGURE_CASES:
        assert case.frame in corpus.POSITIONED_BY_NAME, case.name
    for case in [*corpus.END_TO_END_CASES, *corpus.ANALYSIS_CASES]:
        assert case.log in corpus.LOG_BUILDERS, case.name


def test_logs_are_reproducible():
    """The same seed must give the same log, or a capture and a later run would
    be comparing different data."""
    pd.testing.assert_frame_equal(corpus.clinic_log(1), corpus.clinic_log(1))
    pd.testing.assert_frame_equal(corpus.heavy_ties_log(), corpus.heavy_ties_log())


def test_get_log_returns_a_copy():
    first = corpus.get_log("heavy_ties")
    first.loc[:, "time"] = -1

    assert (corpus.get_log("heavy_ties")["time"] >= 0).all()


def test_the_adversarial_logs_have_the_properties_they_exist_for():
    """Each awkward log must still be awkward - a refactor that quietly made one
    ordinary would leave its case testing nothing."""
    base = corpus.get_log("overloaded")
    shuffled = corpus.get_log("overloaded_shuffled_keep_index")
    assert len(base) == len(shuffled)
    assert not shuffled.index.is_monotonic_increasing
    assert sorted(shuffled.index) == list(base.index)

    assert (
        corpus.get_log("overloaded_ties")["time"]
        .eq(corpus.get_log("overloaded_ties")["time"].round(0))
        .all()
    )
    assert corpus.get_log("heavy_ties")["time"].dtype.kind == "i"
    assert corpus.get_log("heavy_ties")["time"].duplicated().any()

    assert corpus.get_log("overloaded_string_ids")["entity_id"].map(type).eq(str).all()
    assert corpus.get_log("overloaded_nan_events")["event"].isna().any()
    assert corpus.get_log("overloaded_index_duplicated").index.duplicated().any()
    assert corpus.get_log("stable_named_index").index.name == "idx"
    assert corpus.get_log("stable_late_start")["time"].min() >= 95

    stable = corpus.get_log("stable")
    missing = corpus.get_log("stable_missing_departs")
    assert (missing["event"] == "depart").sum() < (stable["event"] == "depart").sum()

    # Some entities must still be in the system when the run ends.
    arrived = set(stable.loc[stable["event"] == "arrival", "entity_id"])
    departed = set(stable.loc[stable["event"] == "depart", "entity_id"])
    assert arrived - departed


def test_overflow_cases_really_overflow():
    """The capped cases must hide somebody, or they test no capping logic."""
    from vidigi.prep import reshape_for_animations

    case = corpus.RESHAPE_BY_NAME["overloaded__cap5"]
    result = reshape_for_animations(corpus.get_log(case.log), **case.kwargs)

    assert result["additional"].notna().any()
