"""Tests for the support code behind the engine parity checks.

``tests/engine_compare.py`` and ``tests/engine_corpus.py`` decide whether a faster
implementation is allowed to replace an existing one, so a bug in either - a
comparison that is too lenient, a case that silently stops being run - would
quietly weaken every check built on them. These pin their behaviour.
"""

import base64
import os
import warnings

import numpy as np
import pandas as pd
import pytest

from tests import engine_corpus as corpus
from tests.engine_compare import (
    _normalise,
    call,
    diff_frames,
    diff_outcomes,
    diff_values,
    normalise_figure,
    sort_points_by_id,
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


def test_nan_is_not_equal_to_a_number_either_way_round():
    """NaN on one side only must be a difference, whichever side it is on."""
    assert diff_values({"a": float("nan")}, {"a": 1.0})
    assert diff_values({"a": 1.0}, {"a": float("nan")})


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
    assert diff_values({"x": [1.5, 2.5]}, {"x": _normalise(encoded)}) == []


def _bdata(array: np.ndarray, **extra) -> dict:
    return {
        "dtype": array.dtype.str.lstrip("<|="),
        "bdata": base64.b64encode(array.tobytes()).decode(),
        **extra,
    }


def test_base64_arrays_keep_their_dtype_and_shape():
    """A decoder that assumed float64, or flattened a 2-D array, would turn
    different data into the same list (or the same data into different ones)."""
    ints = np.array([[0, 1, 2], [3, 4, 5]], dtype="i2")

    assert _normalise(_bdata(ints, shape="2, 3")) == [[0, 1, 2], [3, 4, 5]]
    assert _normalise(_bdata(ints, shape=[2, 3])) == [[0, 1, 2], [3, 4, 5]]
    assert _normalise(_bdata(ints)) == [0, 1, 2, 3, 4, 5]
    assert all(type(v) is int for v in _normalise(_bdata(ints)))
    # The same bytes read as another dtype are not the same values.
    assert _normalise({**_bdata(ints), "dtype": "u1"}) != _normalise(_bdata(ints))


def test_arrays_tuples_and_numpy_scalars_become_plain_python():
    """Plotly 5 leaves numpy arrays, tuples and numpy scalars in ``to_dict()``;
    they must compare equal to the lists and Python numbers plotly 6 produces."""
    out = _normalise(
        {
            "array": np.array([[1, 2], [3, 4]]),
            "tuple": (1, (2, 3)),
            "float": np.float64(1.5),
            "int": np.int64(2),
            "bool": np.bool_(True),
        }
    )

    assert out == {
        "array": [[1, 2], [3, 4]],
        "tuple": [1, [2, 3]],
        "float": 1.5,
        "int": 2,
        "bool": True,
    }
    assert type(out["float"]) is float
    assert type(out["int"]) is int
    assert type(out["bool"]) is bool
    assert type(out["array"][0][0]) is int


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


def test_frames_are_compared_exactly_not_to_a_tolerance():
    """pandas' default float comparison allows a relative error of 1e-5; an engine
    that changed the arithmetic would pass it."""
    left = pd.DataFrame({"a": [1.0, 2.0]})

    assert diff_frames(left, pd.DataFrame({"a": [1.0, 2.0 + 1e-9]}))
    assert diff_frames(left, pd.DataFrame({"a": [1.0, 2.0 * (1 + 1e-7)]}))


def test_frames_with_the_same_values_under_a_different_index_are_reported():
    left = pd.DataFrame({"a": [1, 2]})

    assert diff_frames(left, left.set_axis([5, 6]))
    assert diff_frames(left, left.set_axis(["x", "y"]))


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
        ("UserWarning", "first", "test_engine_corpus.py"),
        ("DeprecationWarning", "second", "test_engine_corpus.py"),
    ]


def _ok():
    return pd.DataFrame({"a": [1]})


def _raises(exc):
    def fn():
        raise exc

    return fn


def _warns(*messages, category=UserWarning, stacklevel=1):
    def fn():
        for message in messages:
            warnings.warn(message, category, stacklevel=stacklevel)
        return pd.DataFrame({"a": [1]})

    return fn


def test_outcomes_differ_on_error_type_message_and_warnings():
    ok, raises = _ok, _raises

    assert not diff_outcomes(call(ok), call(ok))
    assert diff_outcomes(call(ok), call(raises(ValueError("x"))))
    assert not diff_outcomes(
        call(raises(ValueError("x"))), call(raises(ValueError("x")))
    )
    assert diff_outcomes(call(raises(ValueError("x"))), call(raises(RuntimeError("x"))))
    assert diff_outcomes(call(raises(ValueError("x"))), call(raises(ValueError("y"))))


def test_outcomes_differ_when_only_the_warnings_differ():
    plain = call(_ok)

    assert diff_outcomes(plain, call(_warns("careful")))
    assert diff_outcomes(call(_warns("careful")), plain)
    assert not diff_outcomes(call(_warns("careful")), call(_warns("careful")))
    assert diff_outcomes(call(_warns("careful")), call(_warns("careless")))
    assert diff_outcomes(
        call(_warns("careful")), call(_warns("careful", category=FutureWarning))
    )
    assert diff_outcomes(call(_warns("careful")), call(_warns("careful", "careful")))
    assert diff_outcomes(call(_warns("a", "b")), call(_warns("b", "a")))


def test_a_warning_records_which_file_it_points_at():
    """``stacklevel`` decides whether a warning points at the user's code or at
    vidigi's; losing a level there is a change a user would see."""
    here = call(_warns("x", stacklevel=1))["warnings"][0]
    caller = call(_warns("x", stacklevel=2))["warnings"][0]

    assert here == ("UserWarning", "x", "test_engine_corpus.py")
    assert caller == ("UserWarning", "x", "engine_compare.py")
    assert diff_outcomes(
        call(_warns("x", stacklevel=1)), call(_warns("x", stacklevel=2))
    )


def test_a_repeated_warning_is_recorded_each_time_it_is_raised():
    """Python normally shows a warning once per location; the comparison needs to
    see every one."""

    def repeats():
        for _ in range(2):
            warnings.warn("again", UserWarning)

    with warnings.catch_warnings():
        warnings.simplefilter("default")
        outcome = call(repeats)

    assert [w[:2] for w in outcome["warnings"]] == [("UserWarning", "again")] * 2


def test_outcomes_differ_when_the_kind_or_value_type_differs():
    assert diff_outcomes(call(_ok), call(_raises(ValueError("x"))))
    assert diff_outcomes(call(_raises(ValueError("x"))), call(_ok))
    assert diff_outcomes(call(lambda: 1), call(lambda: "1"))
    assert diff_outcomes(call(lambda: {"a": 1}), call(lambda: pd.DataFrame()))
    assert diff_outcomes(call(lambda: {"a": 1}), call(lambda: {"a": 1.0}))
    assert not diff_outcomes(call(lambda: {"a": 1}), call(lambda: {"a": 1}))


# --------------------------------------------------------------------------- #
# What a call did to its inputs
# --------------------------------------------------------------------------- #


def test_call_reports_a_dataframe_argument_changed_in_place():
    frame = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]})
    other = pd.DataFrame({"c": [1]})

    def edits_values(df, other):
        df.loc[0, "a"] = 99

    def edits_the_second(df, other):
        other["c"] = 5

    def edits_the_index(df, other):
        df.index = [7, 8]

    def edits_attrs(df, other):
        df.attrs["note"] = "x"

    def adds_a_column(df, other):
        df["new"] = 0

    def leaves_them_alone(df, other):
        return df.assign(a=0)

    for fn, changed in [
        (edits_values, [0]),
        (edits_the_second, [1]),
        (edits_the_index, [0]),
        (edits_attrs, [0]),
        (adds_a_column, [0]),
        (leaves_them_alone, []),
    ]:
        assert call(fn, frame.copy(), other.copy())["inputs_modified"] == changed, fn

    def edits_and_returns(df, other):
        df.loc[0, "a"] = 99
        return pd.DataFrame({"a": [1]})

    def only_returns(df, other):
        return pd.DataFrame({"a": [1]})

    # Same value, same warnings: the only difference is that one edited its input.
    assert diff_outcomes(
        call(edits_and_returns, frame.copy(), other.copy()),
        call(only_returns, frame.copy(), other.copy()),
    )


def test_call_reports_a_modification_made_before_an_error():
    def edits_then_fails(df):
        df.loc[0, "a"] = 99
        raise ValueError("late")

    outcome = call(edits_then_fails, pd.DataFrame({"a": [1]}))

    assert outcome["kind"] == "error"
    assert outcome["inputs_modified"] == [0]


def test_call_reports_output_that_shares_memory_with_its_input():
    """A returned frame built from views of the input can be corrupted by anyone
    who later edits the input (2.0.0's ``generate_animation_df`` does exactly
    that to its argument). Under copy-on-write, sharing is by design and safe, so
    it is not reported there."""
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})

    assert (
        call(lambda df: df.copy(deep=True), frame)["output_shares_input_memory"]
        is False
    )
    assert (
        call(lambda df: df.assign(c=1).iloc[:, 2:], frame)["output_shares_input_memory"]
        is False
    )
    assert call(lambda df: 5, frame)["output_shares_input_memory"] is False

    from tests.engine_compare import _copy_on_write

    # A shared column anywhere in the output counts, not just the first.
    def shares_the_second_column(df):
        out = df.copy(deep=False)
        out.insert(0, "new", 0.0)
        return out

    assert call(shares_the_second_column, frame)["output_shares_input_memory"] is (
        not _copy_on_write()
    )
    shallow = call(lambda df: df.copy(deep=False), frame)
    assert shallow["output_shares_input_memory"] is (not _copy_on_write())
    if not _copy_on_write():
        assert diff_outcomes(shallow, call(lambda df: df.copy(deep=True), frame))


@pytest.mark.skipif(
    int(pd.__version__.split(".")[0]) >= 3, reason="copy-on-write is always on"
)
def test_sharing_is_not_reported_under_copy_on_write():
    frame = pd.DataFrame({"a": [1.0, 2.0]})

    with pd.option_context("mode.copy_on_write", True):
        outcome = call(lambda df: df.copy(deep=False), frame)

    assert outcome["output_shares_input_memory"] is False


# --------------------------------------------------------------------------- #
# Point order
# --------------------------------------------------------------------------- #


def _figure_dict(ids, xs, colours=None):
    trace = {
        "ids": list(ids),
        "x": list(xs),
        "customdata": [[i, "c"] for i in ids],
        "marker": {"color": list(colours) if colours else "red", "size": 5},
        "mode": "markers",
    }
    return {"data": [trace], "frames": [{"name": "0", "data": [dict(trace)]}]}


def test_sorting_points_by_id_reorders_every_per_point_array_together():
    figure = _figure_dict(["b", "a", "c"], [2, 1, 3], colours=["B", "A", "C"])

    sorted_figure = sort_points_by_id(figure)

    for trace in (sorted_figure["data"][0], sorted_figure["frames"][0]["data"][0]):
        assert trace["ids"] == ["a", "b", "c"]
        assert trace["x"] == [1, 2, 3]
        assert trace["customdata"] == [["a", "c"], ["b", "c"], ["c", "c"]]
        assert trace["marker"] == {"color": ["A", "B", "C"], "size": 5}
        assert trace["mode"] == "markers"
    assert figure["data"][0]["ids"] == ["b", "a", "c"]  # the input is untouched


def test_figures_that_differ_only_in_point_order_are_told_apart_from_real_differences():
    one = {"kind": "ok", "value": _figure_dict(["a", "b"], [1, 2]), "warnings": []}
    reordered = {
        "kind": "ok",
        "value": _figure_dict(["b", "a"], [2, 1]),
        "warnings": [],
    }
    different = {
        "kind": "ok",
        "value": _figure_dict(["b", "a"], [2, 9]),
        "warnings": [],
    }

    assert diff_outcomes(one, reordered)
    assert not diff_outcomes(one, reordered, ignore_point_order=True)
    assert diff_outcomes(one, different, ignore_point_order=True)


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


def test_cases_that_must_fail_are_the_ones_named_err():
    """``err`` in a case's name is how it says it is meant to raise; everything
    else must succeed. A case that fails by accident, or one that was meant to
    fail but no longer does, is caught by comparing this with what happens."""
    assert corpus.RESHAPE_BY_NAME["stable__err_every0"].expect == "error"
    assert corpus.RESHAPE_BY_NAME["stable__default"].expect == "ok"
    # Only warns, so it is not an error case (and is not named like one).
    assert corpus.RESHAPE_BY_NAME["stable__unknown_override_event_warns"].expect == "ok"
    assert corpus.FIGURE_BY_NAME["err_bad_backend"].expect == "error"
    assert corpus.FIGURE_BY_NAME["backend_go"].expect == "ok"
    assert corpus.POSITIONED_BY_NAME["stable__default::plain"].expect == "ok"


@pytest.mark.parametrize(
    "case", corpus.RESHAPE_CASES, ids=[case.name for case in corpus.RESHAPE_CASES]
)
def test_every_reshape_case_ends_the_way_it_is_meant_to(case):
    """Each case must raise or succeed as intended, and must leave its input alone.

    Matching the other engine is not enough on its own: if an unrelated change
    made both raise the same new error, every parity check would still agree.
    """
    outcome = corpus.reshape_outcome(case.name)

    assert outcome["kind"] == case.expect, outcome.get("message", "")[:200]
    assert outcome["inputs_modified"] == []
    assert outcome["output_shares_input_memory"] is False


def test_reshape_outcomes_are_computed_once():
    assert corpus.reshape_outcome("stable__default") is corpus.reshape_outcome(
        "stable__default"
    )


# Cases that exist to test capping must hide somebody, with enough hidden for the
# "+ N more" count to be more than a token: a cap that hides nobody tests nothing.
CAPPED_CASES = {
    # name: the most people that must be hidden behind one "+ N more" somewhere
    "stable__cap1": 1,
    "overloaded__cap5": 3,
    "overloaded__cap1": 3,
    "crowded_missing_departs__cap1": 3,
    "crowded_missing_departs__cap2": 3,
    "heavy_ties__cap1_every1": 3,
    "overloaded_index_tied__cap5": 3,
    "overloaded_index_tied_shuffled__cap5": 3,
    "overloaded_ties_index_tied_shuffled__cap5": 3,
    "heavy_ties_index_tied_shuffled__cap2_every5": 1,
    "overloaded_nan_resource_events__cap5": 3,
    "overloaded_nan_times__cap5": 3,
    "overloaded_depart_before_arrival__cap5": 3,
}


@pytest.mark.parametrize("name", CAPPED_CASES)
def test_capped_cases_hide_people_across_several_snapshots(name):
    result = corpus.reshape_outcome(name)["value"]

    boundary = result[result["additional"].notna()]
    assert boundary["snapshot_time"].nunique() >= 3
    assert boundary["additional"].max() >= CAPPED_CASES[name]


def test_the_cap_exemption_for_resource_rows_decides_what_is_kept():
    """With more people in service than the cap, the rows for resource use (and
    for a finished treatment whose entity has not left) outnumber the cap and are
    kept only because they are exempt from it."""
    case = corpus.RESHAPE_BY_NAME["crowded_missing_departs__cap1"]
    result = corpus.reshape_outcome(case.name)["value"]
    over_cap = result["rank"] > case.kwargs["step_snapshot_max"] + 1

    assert ((result["event_type"] == "resource_use") & over_cap).sum() >= 10
    assert ((result["event_type"] == "resource_use_end") & over_cap).sum() >= 10


@pytest.mark.parametrize(
    "name",
    [
        "overloaded_index_tied__cap5",
        "overloaded_index_tied_shuffled__cap5",
        "overloaded_ties_index_tied_shuffled__cap5",
        "heavy_ties_index_tied_shuffled__cap2_every5",
    ],
)
def test_tied_index_cases_put_rows_with_one_label_in_the_same_group(name):
    """Ranks are by index label, ties broken by row order; this only tests that
    if several rows in one (snapshot, event) group share a label."""
    result = corpus.reshape_outcome(name)["value"]

    assert result.duplicated(["snapshot_time", "event", "index"]).sum() >= 5


def test_the_nan_and_reversed_time_logs_reach_reshape_intact():
    nan_events = corpus.reshape_outcome("overloaded_nan_resource_events__cap5")["value"]
    assert nan_events["event"].isna().any()
    assert (
        nan_events.loc[nan_events["event"].isna(), "event_type"]
        .eq("resource_use")
        .all()
    )

    # Rows with no time are dropped; losing an arrival row this way leaves its
    # entity undrawn, which reshape warns about.
    nan_times = corpus.reshape_outcome("overloaded_nan_times__cap5")
    assert any("no 'arrival' event" in w[1] for w in nan_times["warnings"])

    base = corpus.reshape_outcome("overloaded__cap5")["value"]
    reversed_stays = corpus.reshape_outcome("overloaded_depart_before_arrival__cap5")[
        "value"
    ]
    # Someone who departs before arriving is silently never drawn.
    assert reversed_stays["entity_id"].nunique() < base["entity_id"].nunique()


# --------------------------------------------------------------------------- #
# Templates and the chunk-size hook
# --------------------------------------------------------------------------- #


def test_plotly_template_sets_and_restores_both_defaults():
    import plotly.express as px
    import plotly.io as pio

    before = pio.templates.default, px.defaults.template
    with corpus.plotly_template("plotly_dark", "seaborn"):
        assert (pio.templates.default, px.defaults.template) == (
            "plotly_dark",
            "seaborn",
        )
    with corpus.plotly_template():
        assert (pio.templates.default, px.defaults.template) == ("plotly", None)
    assert (pio.templates.default, px.defaults.template) == before


def test_the_synthetic_template_differs_from_the_default_in_what_figures_use():
    import plotly.io as pio

    with corpus.plotly_template(corpus.SYNTHETIC_TEMPLATE):
        synthetic = pio.templates[pio.templates.default].layout
    plain = pio.templates["plotly"].layout

    assert list(synthetic.colorway) != list(plain.colorway)
    assert synthetic.paper_bgcolor != plain.paper_bgcolor


def test_the_chunk_size_hook_sets_and_restores_the_module_setting(monkeypatch):
    import vidigi.prep as prep

    monkeypatch.setattr(prep, "_RESHAPE_CHUNK_PAIRS", 2_000_000, raising=False)

    with corpus.reshape_chunk_pairs(3):
        assert prep._RESHAPE_CHUNK_PAIRS == 3
    assert prep._RESHAPE_CHUNK_PAIRS == 2_000_000


def test_the_chunk_size_hook_fails_loudly_if_the_setting_does_not_exist(monkeypatch):
    import vidigi.prep as prep

    monkeypatch.delattr(prep, "_RESHAPE_CHUNK_PAIRS", raising=False)

    with pytest.raises(AttributeError):
        with corpus.reshape_chunk_pairs(3):
            pass


# --------------------------------------------------------------------------- #
# Random logs
# --------------------------------------------------------------------------- #

# How many seeds to run: a modest number in CI; set VIDIGI_FUZZ_SEEDS for more
# (and VIDIGI_FUZZ_START to move the window) when hunting for something.
FUZZ_SEEDS = range(
    int(os.environ.get("VIDIGI_FUZZ_START", 0)),
    int(os.environ.get("VIDIGI_FUZZ_START", 0))
    + int(os.environ.get("VIDIGI_FUZZ_SEEDS", 20)),
)


def test_random_logs_are_reproducible_and_do_vary():
    first, kwargs = corpus.fuzz_reshape_case(5)
    again, same_kwargs = corpus.fuzz_reshape_case(5)
    other, other_kwargs = corpus.fuzz_reshape_case(6)

    pd.testing.assert_frame_equal(first, again)
    assert kwargs == same_kwargs
    assert not (first.equals(other) and kwargs == other_kwargs)


def test_random_logs_cover_the_awkward_features_they_exist_for():
    """Over the seeds a default run uses, the generator must actually produce
    ties, shared labels, NaNs, missing departures and hidden people; otherwise the
    differential tests built on it would pass without testing any of that."""
    seeds = range(60)
    cases = [corpus.fuzz_reshape_case(seed) for seed in seeds]
    results = [corpus.fuzz_outcome(seed) for seed in seeds]

    assert sum(not log.index.is_unique for log, _ in cases) >= 5
    assert sum(not log.index.is_monotonic_increasing for log, _ in cases) >= 10
    assert sum(log["event"].isna().any() for log, _ in cases) >= 5
    assert sum(log["time"].isna().any() for log, _ in cases) >= 1
    assert sum(log["time"].duplicated().any() for log, _ in cases) >= 30
    assert sum(r["kind"] == "ok" and "additional" in r["value"] for r in results) >= 10
    assert sum(r["kind"] == "error" for r in results) <= len(results) // 4


def _shuffled(log, seed):
    return log.sample(frac=1.0, random_state=seed)


ENGINES = ("pandas", "numpy")


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("seed", FUZZ_SEEDS)
def test_reshape_does_not_depend_on_row_order_when_index_labels_are_unique(
    seed, engine
):
    """Ranks and "latest event" are decided by time and index label, so with
    distinct labels the rows can be in any order and the answer is the same."""
    log, kwargs = corpus.fuzz_reshape_case(seed)
    if not log.index.is_unique:
        pytest.skip("tied labels: row order is the tie-break, by design")

    expected = corpus.fuzz_outcome(seed, {"engine": engine})
    actual = call(
        corpus.reshape_for_animations, _shuffled(log, seed), **kwargs, engine=engine
    )

    assert diff_outcomes(expected, actual) == []


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("seed", FUZZ_SEEDS)
def test_reshape_does_not_depend_on_the_numeric_value_of_the_index(seed, engine):
    """Shifting every index label by a constant changes the ``index`` column by
    that constant and nothing else."""
    log, kwargs = corpus.fuzz_reshape_case(seed)
    if log.index.dtype.kind not in "iu":
        pytest.skip("not an integer index")
    shift = 1_000

    expected = corpus.fuzz_outcome(seed, {"engine": engine})
    moved = log.copy()
    moved.index = moved.index + shift
    actual = call(corpus.reshape_for_animations, moved, **kwargs, engine=engine)

    if expected["kind"] == "ok" and actual["kind"] == "ok":
        actual["value"]["index"] = actual["value"]["index"] - shift
    assert diff_outcomes(expected, actual) == []
