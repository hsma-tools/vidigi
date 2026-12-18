"""``generate_animation``: the vectorised row engine must match the legacy one exactly.

``row_engine`` chooses how the hover text and the time labels are built. The legacy
engine is the original code, which calls a Python function for every row; the
vectorised engine computes the same values without that. The library's promise is
that the choice changes speed and nothing else - not a value, a dtype, an error
message or a warning. Every comparison here is exact (``tests/engine_compare.py``).

Layers:

* the two hover helpers and ``_format_each`` compared directly on DataFrames and
  Series, where a dtype or index difference is visible;
* the figure each engine produces, on the corpus cases that reach the row code;
* the whole pipeline from a raw log;
* the switch itself: names, validation, defaults and which code runs.
"""

import datetime as dt
import inspect
from functools import lru_cache
from typing import get_args

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

import vidigi.animation as animation
from tests import engine_corpus as corpus
from tests.engine_compare import diff_outcomes
from tests.test_engine_corpus import FUZZ_SEEDS
from vidigi.animation import (
    RowEngine,
    _add_hover_columns_legacy,
    _add_hover_columns_vectorised,
    _format_each,
    animate_activity_log,
    generate_animation,
)
from vidigi.prep import generate_animation_df, reshape_for_animations

LEGACY = {"row_engine": "legacy"}
VECTORISED = {"row_engine": "vectorised"}

COLUMNS = dict(
    entity_col_name="entity_id",
    time_col_name="time",
    event_type_col_name="event_type",
)


# --------------------------------------------------------------------------- #
# The hover columns
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=None)
def _positioned(name: str):
    case = corpus.POSITIONED_BY_NAME[name]
    source = corpus.reshape_outcome(case.reshape)
    if source["kind"] != "ok":
        return None
    outcome = corpus.run_positioned(source["value"], case)
    return outcome["value"] if outcome["kind"] == "ok" else None


def _prepared(positioned: pd.DataFrame) -> pd.DataFrame:
    """The frame as `generate_animation` hands it to the hover code: with the
    columns it adds first (kept in step with the start of that block)."""
    df = positioned.copy()
    df["snapshot_time_base"] = df["snapshot_time"]
    df["event_start"] = df.groupby(["entity_id", "event"])["time"].transform("min")
    df["time_in_event"] = df["snapshot_time_base"] - df["event_start"]
    return df


def _run_hover(helper, frame: pd.DataFrame):
    out = frame.copy()
    try:
        helper(out, **COLUMNS)
    except Exception as exc:  # compared as an outcome, like any other
        return ("error", type(exc), str(exc))
    return ("ok", out)


def _assert_same_hover_columns(frame: pd.DataFrame):
    legacy = _run_hover(_add_hover_columns_legacy, frame)
    vectorised = _run_hover(_add_hover_columns_vectorised, frame)

    assert legacy[0] == vectorised[0]
    if legacy[0] == "ok":
        assert_frame_equal(legacy[1], vectorised[1], check_exact=True)
    else:
        assert legacy[1:] == vectorised[1:]


POSITIONED_NAMES = [case.name for case in corpus.POSITIONED_CASES]
# The column-dtype transforms are for the figure tests; the hover helpers are
# compared here on the shapes that change which rows and columns exist.
DTYPE_PREFIXES = ("string_dtype", "categorical_", "object_x", "boolean_")
FRAME_SHAPES = [
    None,
    *(name for name in corpus.FRAME_TRANSFORMS if not name.startswith(DTYPE_PREFIXES)),
]


@pytest.mark.parametrize("shape", FRAME_SHAPES, ids=str)
@pytest.mark.parametrize("name", POSITIONED_NAMES)
def test_hover_columns_match_on_every_positioned_frame(name, shape):
    positioned = _positioned(name)
    if positioned is None:
        pytest.skip("this case is meant to fail before a frame exists")
    if shape is not None:
        try:
            positioned = corpus.FRAME_TRANSFORMS[shape](positioned.copy())
        except KeyError:
            pytest.skip("this frame has no column for the shape to change")

    _assert_same_hover_columns(_prepared(positioned))


@pytest.mark.filterwarnings("ignore:.*no matching `event_position_df`")
@pytest.mark.parametrize("seed", FUZZ_SEEDS)
def test_hover_columns_match_on_random_logs(seed):
    log, kwargs = corpus.fuzz_reshape_case(seed)
    try:
        positioned = generate_animation_df(
            reshape_for_animations(log, **kwargs), corpus.positions("clinic")
        )
    except Exception:
        pytest.skip("this random log fails before the hover code is reached")

    _assert_same_hover_columns(_prepared(positioned))


@pytest.mark.parametrize("name", POSITIONED_NAMES)
def test_the_vectorised_hover_route_handles_every_frame_the_pipeline_makes(
    name, monkeypatch
):
    """The vectorised helper hands a frame it cannot process to the legacy one, so
    agreement alone would also hold if it quietly did that for everything."""
    positioned = _positioned(name)
    if positioned is None or positioned.empty:
        pytest.skip("no frame, or one that is handed to the legacy code on purpose")
    handed_over = []
    real = animation._add_hover_columns_legacy

    def spy(*args, **kwargs):
        handed_over.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(animation, "_add_hover_columns_legacy", spy)

    _add_hover_columns_vectorised(_prepared(positioned), **COLUMNS)

    assert handed_over == []


def test_a_frame_without_rank_or_queue_rows_still_works_by_default():
    """Hand-built frames: the per-row code reads `rank` only on a queue row, so a
    frame with neither worked in 2.1.0 and must still."""
    frame = _overflow_frame()
    frame = corpus.FRAME_TRANSFORMS["without_rank_or_queue_rows"](frame)

    for helper in (_add_hover_columns_legacy, _add_hover_columns_vectorised):
        out = frame.copy()
        helper(out, **COLUMNS)
        assert (out["queue_position"] == "").all()


def _overflow_frame() -> pd.DataFrame:
    frame = _positioned("overloaded__cap5::plain")
    assert (frame["additional"] > 1).any(), "the case no longer has overflow rows"
    return _prepared(frame)


def test_hover_columns_are_built_from_the_frames_own_index_labels():
    """A column built without the frame's index would land on the wrong rows, or on
    none, once the labels repeat or are out of order."""
    frame = corpus.FRAME_TRANSFORMS["shuffled_duplicated_index"](_overflow_frame())
    legacy = frame.copy()
    vectorised = frame.copy()

    _add_hover_columns_legacy(legacy, **COLUMNS)
    _add_hover_columns_vectorised(vectorised, **COLUMNS)

    for column in ("queue_position", "entity_display_hover", "time_hover"):
        assert vectorised[column].index.equals(frame.index)
        assert_series_equal(legacy[column], vectorised[column], check_exact=True)


def test_hover_columns_hide_overflow_rows_behind_n_a():
    """Pins what the helpers produce, so that agreement between them cannot hide
    both being wrong the same way."""
    frame = _overflow_frame()
    out = frame.copy()
    _add_hover_columns_vectorised(out, **COLUMNS)

    overflow = out["additional"] > 1.0
    assert overflow.any()
    for column in ("entity_display_hover", "time_hover", "time_in_event"):
        assert (out.loc[overflow, column] == "N/A").all()
        assert not (out.loc[~overflow, column] == "N/A").any()
    assert (out.loc[overflow, "queue_position"] == "").all()

    queued = ~overflow & (out["event_type"] == "queue")
    assert queued.any()
    expected = out.loc[queued, "rank"].map(lambda r: f"<br>Queue Position: {r:.0f}")
    assert out.loc[queued, "queue_position"].equals(expected)


def test_a_frame_without_an_additional_column_gets_only_queue_positions():
    frame = _prepared(_positioned("stable__default::plain")).drop(
        columns=["additional"], errors="ignore"
    )

    legacy = frame.copy()
    vectorised = frame.copy()
    _add_hover_columns_legacy(legacy, **COLUMNS)
    _add_hover_columns_vectorised(vectorised, **COLUMNS)

    assert "entity_display_hover" not in vectorised
    assert set(vectorised.columns) - set(frame.columns) == {"queue_position"}
    assert_frame_equal(legacy, vectorised, check_exact=True)


# --------------------------------------------------------------------------- #
# The time labels
# --------------------------------------------------------------------------- #

FORMATS = [
    "%d %B %Y\n%H:%M:%S",
    "%d %B %Y\n%I:%M %p",
    "%A %d %B %Y",
    "%Y-%m-%d",
    "%B %Y",
    "%Y",
    "%H",
]


def _timestamps(name: str) -> pd.Series:
    """Snapshot times as datetimes, the way `generate_animation` makes them."""
    snapshots = _positioned(name)["snapshot_time"]
    return pd.Timestamp("2025-01-01") + pd.to_timedelta(snapshots, unit="m")


@pytest.mark.parametrize("shape", [None, "shuffled_duplicated_index"], ids=str)
@pytest.mark.parametrize("name", ["stable__default::plain", "overloaded__cap5::plain"])
@pytest.mark.parametrize("fmt", FORMATS)
def test_labels_match_for_every_format(name, fmt, shape):
    times = _timestamps(name)
    if shape is not None:
        times = corpus.FRAME_TRANSFORMS[shape](times.to_frame())["snapshot_time"]
    assert times.duplicated().any(), "a case with no repeated times proves little"

    def formatter(value):
        return dt.datetime.strftime(value, fmt)

    assert_series_equal(
        _format_each(times, formatter, "legacy"),
        _format_each(times, formatter, "vectorised"),
        check_exact=True,
    )


@pytest.mark.parametrize(
    "series",
    [
        pd.Series(
            [
                pd.Timestamp("2025-01-01 12:00", tz="UTC"),
                pd.Timestamp("2025-01-01 12:00", tz="Asia/Tokyo").tz_convert("UTC"),
                pd.Timestamp("2025-01-01 03:00", tz="UTC").tz_convert("Asia/Tokyo"),
            ],
            dtype=object,
        ),
        pd.Series([1, 1.0, True, 2], dtype=object),
        pd.Series(pd.to_datetime(["2025-01-01", "2025-01-02"])).astype("category"),
        pd.Series(pd.to_datetime(["2025-01-01", "2025-01-01"])).dt.tz_localize("UTC"),
    ],
    ids=["mixed-zone-objects", "equal-numbers-object", "categorical", "tz-aware"],
)
@pytest.mark.parametrize("formatter", [str, lambda value: value], ids=["str", "same"])
def test_labels_match_for_series_the_pipeline_never_produces(series, formatter):
    """Only a datetime column is mapped through its distinct values; anything else
    goes to `apply`, so these must be identical, not merely close."""
    assert_series_equal(
        _format_each(series, formatter, "legacy"),
        _format_each(series, formatter, "vectorised"),
        check_exact=True,
    )


def test_labels_keep_the_series_name_and_index():
    times = _timestamps("stable__default::plain").rename("snapshot_time")
    times.index = [f"row{i}" for i in range(len(times))]

    for engine in ("legacy", "vectorised"):
        out = _format_each(times, str, engine)
        assert out.name == "snapshot_time"
        assert out.index.equals(times.index)


def test_labels_match_for_an_empty_series():
    empty = _timestamps("stable__default::plain").iloc[0:0]

    assert_series_equal(
        _format_each(empty, str, "legacy"),
        _format_each(empty, str, "vectorised"),
        check_exact=True,
    )


def test_labels_match_when_a_time_is_missing():
    times = pd.Series(pd.to_datetime(["2025-01-01", None, "2025-01-01", None]))

    assert_series_equal(
        _format_each(times, str, "legacy"),
        _format_each(times, str, "vectorised"),
        check_exact=True,
    )


def test_the_vectorised_engine_formats_each_distinct_time_once_in_order():
    times = pd.to_datetime(
        ["2025-01-03", "2025-01-01", "2025-01-03", "2025-01-02", "2025-01-01"]
    ).to_series(index=list("abcde"))
    legacy_calls, vectorised_calls = [], []

    _format_each(times, lambda v: legacy_calls.append(v) or "x", "legacy")
    _format_each(times, lambda v: vectorised_calls.append(v) or "x", "vectorised")

    assert legacy_calls == list(times)
    assert vectorised_calls == [
        pd.Timestamp("2025-01-03"),
        pd.Timestamp("2025-01-01"),
        pd.Timestamp("2025-01-02"),
    ]


def test_a_formatter_that_fails_fails_the_same_way_in_both_engines():
    times = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-02"])
    times = pd.Series(times)

    def formatter(value):
        if value == pd.Timestamp("2025-01-02"):
            raise ValueError(f"cannot format {value}")
        return "ok"

    outcomes = []
    for engine in ("legacy", "vectorised"):
        with pytest.raises(ValueError) as caught:
            _format_each(times, formatter, engine)
        outcomes.append(str(caught.value))

    assert outcomes[0] == outcomes[1]


# --------------------------------------------------------------------------- #
# The figure
# --------------------------------------------------------------------------- #

# The figure cases that send different data through the row code: every time
# display, every kind of overflow row, hover on and off, and the odd frames.
# Colour, font, annotation and layout cases don't touch it and are covered by the
# release-gate comparison against the released version instead.
ROW_CASE_PREFIXES = (
    "hover_",
    "time_",
    "err_",
    "overflow",
    "reveal",
    "backend_go",
    "empty_frame",
    "shuffled_",
    "no_rank",
    "nan_events",
    "string_ids",
    "late_start",
    "integer_times",
    "default",
    "single_frame",
)
# Raises on pandas 2 (300 years in nanoseconds overflows a timedelta) but not on 3,
# which keeps wider datetimes. Both engines still have to agree, whichever happens.
DEPENDS_ON_THE_PANDAS_VERSION = {
    "err_years_overflow_timedelta",
    # Plotly Express 6 rejects a repeated `custom_data` column and 5.12 accepts it.
    "err_hover_custom_data_duplicated",
}
ROW_CASES = [
    case
    for case in corpus.FIGURE_CASES
    if case.name.startswith(ROW_CASE_PREFIXES) and case.name != "default_no_scenario"
]


@pytest.mark.parametrize("case", ROW_CASES, ids=lambda case: case.name)
def test_the_figure_is_the_same_whichever_row_engine_builds_it(case):
    if not corpus.case_available(case):
        pytest.skip("needs a plotly or streamlit version this environment lacks")
    positioned_case = corpus.POSITIONED_BY_NAME[case.frame]
    positioned = _positioned(case.frame)
    assert positioned is not None

    expected = corpus.run_figure(positioned, case, positioned_case, LEGACY)
    actual = corpus.run_figure(positioned, case, positioned_case, VECTORISED)

    assert diff_outcomes(expected, actual) == []
    # Agreement alone would pass if both engines started raising the same new
    # error; the case also has to do what its name says.
    if case.name not in DEPENDS_ON_THE_PANDAS_VERSION:
        assert expected["kind"] == case.expect


@pytest.mark.parametrize("case", corpus.END_TO_END_CASES, ids=lambda case: case.name)
def test_the_whole_animation_is_the_same_whichever_row_engine_builds_it(case):
    log = corpus.get_log(case.log)

    expected = corpus.run_end_to_end(log, case, LEGACY)
    actual = corpus.run_end_to_end(log, case, VECTORISED)

    assert diff_outcomes(expected, actual) == []


# --------------------------------------------------------------------------- #
# The switch
# --------------------------------------------------------------------------- #


def test_the_engines_are_vectorised_and_legacy_and_vectorised_is_the_default():
    assert get_args(RowEngine) == ("vectorised", "legacy")
    for function in (generate_animation, animate_activity_log):
        default = inspect.signature(function).parameters["row_engine"].default
        assert default == "vectorised"


def _a_figure_case():
    case = corpus.FIGURE_BY_NAME["time_dhm"]
    return case, corpus.POSITIONED_BY_NAME[case.frame], _positioned(case.frame)


@pytest.mark.parametrize("engine", ["Legacy", "VECTORISED"])
def test_engine_matching_is_case_insensitive(engine):
    case, positioned_case, positioned = _a_figure_case()

    lower = corpus.run_figure(
        positioned, case, positioned_case, {"row_engine": engine.lower()}
    )
    mixed = corpus.run_figure(positioned, case, positioned_case, {"row_engine": engine})

    assert lower["kind"] == "ok"
    assert diff_outcomes(lower, mixed) == []


@pytest.mark.parametrize("bad", ["numpy", "vectorized", "", None, 1])
def test_an_unknown_engine_is_rejected_naming_the_options(bad):
    case, positioned_case, positioned = _a_figure_case()

    outcome = corpus.run_figure(positioned, case, positioned_case, {"row_engine": bad})

    assert outcome["kind"] == "error"
    assert outcome["type"] == "ValueError"
    assert "Invalid row_engine" in outcome["message"]
    assert "'vectorised'" in outcome["message"]
    assert "'legacy'" in outcome["message"]


def test_the_engine_is_checked_before_the_frame_is_looked_at():
    with pytest.raises(ValueError, match="Invalid row_engine"):
        generate_animation("not a frame", None, row_engine="numpy")


def test_animate_activity_log_rejects_an_unknown_row_engine_before_reshaping(
    monkeypatch,
):
    def fail(*args, **kwargs):
        raise AssertionError("the log was reshaped before the engine was checked")

    monkeypatch.setattr(animation, "reshape_for_animations", fail)
    case = corpus.END_TO_END_CASES[0]

    outcome = corpus.run_end_to_end(
        corpus.get_log(case.log), case, {"row_engine": "numpy"}
    )

    assert outcome["kind"] == "error"
    assert outcome["type"] == "ValueError"
    assert "Invalid row_engine" in outcome["message"]


def _record_which_hover_helper_runs(monkeypatch):
    called = []
    for name in ("_add_hover_columns_legacy", "_add_hover_columns_vectorised"):
        real = getattr(animation, name)

        def spy(*args, _name=name, _real=real, **kwargs):
            called.append(_name.removeprefix("_add_hover_columns_"))
            return _real(*args, **kwargs)

        monkeypatch.setattr(animation, name, spy)
    return called


def _record_the_engine_formatting_labels(monkeypatch):
    seen = []
    real = animation._format_each

    def spy(series, formatter, row_engine):
        seen.append(row_engine)
        return real(series, formatter, row_engine)

    monkeypatch.setattr(animation, "_format_each", spy)
    return seen


def test_each_engine_name_runs_its_own_implementation(monkeypatch):
    hover = _record_which_hover_helper_runs(monkeypatch)
    labels = _record_the_engine_formatting_labels(monkeypatch)
    case, positioned_case, positioned = _a_figure_case()

    for engine in ("legacy", "vectorised", "LEGACY", "Vectorised"):
        corpus.run_figure(positioned, case, positioned_case, {"row_engine": engine})

    assert hover == ["legacy", "vectorised", "legacy", "vectorised"]
    # Two label columns per figure, both built by the chosen engine.
    assert (
        labels
        == ["legacy"] * 2 + ["vectorised"] * 2 + ["legacy"] * 2 + ["vectorised"] * 2
    )


def test_animate_activity_log_row_engine_selects_the_implementation(monkeypatch):
    hover = _record_which_hover_helper_runs(monkeypatch)
    labels = _record_the_engine_formatting_labels(monkeypatch)
    case = next(c for c in corpus.END_TO_END_CASES if "time_display_units" in c.kwargs)
    log = corpus.get_log(case.log)

    for engine in ("legacy", "vectorised"):
        corpus.run_end_to_end(log, case, {"row_engine": engine})

    assert hover == ["legacy", "vectorised"]
    assert labels == ["legacy"] * 2 + ["vectorised"] * 2


def test_custom_hover_data_skips_the_default_hover_columns(monkeypatch):
    hover = _record_which_hover_helper_runs(monkeypatch)
    case = corpus.FIGURE_BY_NAME["hover_custom_data"]

    outcome = corpus.run_figure(
        _positioned(case.frame),
        case,
        corpus.POSITIONED_BY_NAME[case.frame],
        VECTORISED,
    )

    assert outcome["kind"] == "ok"
    assert hover == []


def test_generate_animation_still_checks_that_plotly_height_is_an_integer():
    """Adding helpers above `generate_animation` once left its `plotly_height`
    decorator attached to one of them, so the check silently stopped running."""
    case = corpus.FIGURE_BY_NAME["default"]

    outcome = corpus.run_figure(
        _positioned(case.frame),
        case,
        corpus.POSITIONED_BY_NAME[case.frame],
        {"plotly_height": "tall"},
    )

    assert outcome["kind"] == "error"
    assert outcome["type"] == "TypeError"
    assert "plotly_height" in outcome["message"]
