"""``generate_animation``: the ``go_figure`` figure engine must match ``px_scatter`` exactly.

``figure_engine`` chooses how the animated figure is assembled. ``px_scatter`` is the
original build: every row goes through ``px.scatter``, and the result is then patched
trace by trace. ``go_figure`` calls ``px.scatter`` on one row per colour group only,
for the layout, colours and controls, and builds the frames itself. The library's
promise is that the choice changes speed and nothing else - not a value, an array
dtype, an error message or a warning. Every comparison here is exact
(``tests/engine_compare.py``).

Layers:

* the figure each engine produces, for every corpus case, including the dtype of
  every array (which ``fig.to_dict()`` comparisons are blind to);
* the faster build really handling the corpus itself, so agreement is not just
  both engines running the original code, and falling back where it must;
* the guards of the faster build, and what happens when it gives up;
* what the rest of the library needs from the figure object;
* the whole pipeline from a raw log;
* the switch itself: names, validation, defaults and which code runs.
"""

import inspect
from functools import lru_cache
from typing import get_args
from unittest import mock

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pytest

import vidigi.animation as animation
from tests import engine_corpus as corpus
from tests.engine_compare import diff_outcomes, diff_values, normalise_figure
from vidigi.animation import (
    FigureEngine,
    add_repeating_overlay,
    add_subplot_panels,
    add_synchronised_trace,
    animate_activity_log,
    generate_animation,
)

PX = {"figure_engine": "px_scatter"}
GO = {"figure_engine": "go_figure"}

# Raises on pandas 2 (300 years in nanoseconds overflows a timedelta) but not on 3,
# which keeps wider datetimes. Both engines still have to agree, whichever happens.
# Plotly Express 6 rejects a repeated `custom_data` column; 5.12 accepts it, and the
# faster build hands that frame to it either way (see HANDED_OVER).
DEPENDS_ON_THE_LIBRARY_VERSIONS = {
    "err_years_overflow_timedelta",
    "err_hover_custom_data_duplicated",
}

EXPRESS_BACKENDS = ("express", "px", "plotly express")


@lru_cache(maxsize=None)
def _positioned(name: str):
    case = corpus.POSITIONED_BY_NAME[name]
    source = corpus.reshape_outcome(case.reshape)
    if source["kind"] != "ok":
        return None
    outcome = corpus.run_positioned(source["value"], case)
    return outcome["value"] if outcome["kind"] == "ok" else None


def _array_signature(fig: go.Figure) -> list:
    """Where every array in a figure is, with its dtype and shape.

    ``normalise_figure`` turns arrays into lists so that plotly 5 and 6 compare
    equal, which also hides an int array that became floats, or an object array
    that became strings. This is the part of the figure it cannot see.
    """
    signature = []

    def walk(where, traces):
        for number, trace in enumerate(traces):
            for key, value in trace.to_plotly_json().items():
                if isinstance(value, np.ndarray):
                    signature.append(
                        (where, number, key, str(value.dtype), value.shape)
                    )
                elif isinstance(value, dict) and "bdata" in value:
                    signature.append(
                        (where, number, key, value["dtype"], value.get("shape"))
                    )

    walk("data", fig.data)
    for number, frame in enumerate(fig.frames):
        walk(f"frame {number}", frame.data)
    return signature


def _is_express(case) -> bool:
    return str(case.kwargs.get("backend", "express")).lower() in EXPRESS_BACKENDS


def _run(case, engine, keep_figure=False):
    """A corpus case under one figure engine.

    Returns the outcome (as ``corpus.run_figure`` does), the array signature of
    the figure, and what the faster build did: how often it ran, and whether it
    gave up.
    """
    positioned_case = corpus.POSITIONED_BY_NAME[case.frame]
    positioned = _positioned(case.frame)
    assert positioned is not None

    seen = {"signature": None, "figure": None, "calls": 0, "fell_back": False}
    real_outcome = corpus.as_figure_outcome
    real_build = animation._build_go_figure

    def capture(outcome):
        if outcome["kind"] == "ok" and isinstance(outcome["value"], go.Figure):
            seen["signature"] = _array_signature(outcome["value"])
            if keep_figure:
                seen["figure"] = outcome["value"]
        return real_outcome(outcome)

    def watch(*args, **kwargs):
        seen["calls"] += 1
        try:
            return real_build(*args, **kwargs)
        except Exception:
            seen["fell_back"] = True
            raise

    with (
        mock.patch.object(corpus, "as_figure_outcome", capture),
        mock.patch.object(animation, "_build_go_figure", watch),
    ):
        outcome = corpus.run_figure(
            positioned, case, positioned_case, {"figure_engine": engine}
        )
    return outcome, seen


@lru_cache(maxsize=None)
def _cached_run(name, engine):
    outcome, seen = _run(corpus.FIGURE_BY_NAME[name], engine)
    return outcome, seen["signature"], seen["calls"], seen["fell_back"]


def _available(case):
    if not corpus.case_available(case):
        pytest.skip("needs a plotly or streamlit version this environment lacks")


# --------------------------------------------------------------------------- #
# The figure
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("case", corpus.FIGURE_CASES, ids=lambda case: case.name)
def test_the_figure_is_the_same_whichever_figure_engine_builds_it(case):
    _available(case)

    expected, expected_signature, _, _ = _cached_run(case.name, "px_scatter")
    actual, actual_signature, _, _ = _cached_run(case.name, "go_figure")

    assert diff_outcomes(expected, actual) == []
    assert actual_signature == expected_signature
    # Agreement alone would pass if both engines started raising the same new
    # error; the case also has to do what its name says.
    if case.name not in DEPENDS_ON_THE_LIBRARY_VERSIONS:
        assert expected["kind"] == case.expect


# The corpus figures that the faster build hands to the original one, on purpose:
# a frame with no rows has no frames to build, and a repeated `custom_data` column
# is something Plotly Express rejects or accepts depending on its version. (On a
# version that rejects it the case never gets as far as the build.)
HANDED_OVER = {
    "err_hover_custom_data_duplicated",
    "empty_frame",
    "empty_frame_dhm",
    "empty_frame_day_clock",
    "empty_frame_no_additional",
    "empty_frame_no_additional_dhm",
    "empty_frame_no_additional_day_clock",
}


@pytest.mark.parametrize("case", corpus.FIGURE_CASES, ids=lambda case: case.name)
def test_the_faster_build_makes_the_corpus_figures_itself(case):
    """Without this, the parity test above would also pass if the faster build gave
    up on everything and ``px.scatter`` drew every figure."""
    _available(case)
    outcome, _, calls, fell_back = _cached_run(case.name, "go_figure")
    if not _is_express(case) or outcome["kind"] != "ok":
        pytest.skip("this case never reaches the figure build")

    assert calls == 1
    assert fell_back is (case.name in HANDED_OVER)


def test_the_original_engine_never_runs_the_faster_build():
    _, _, calls, _ = _cached_run("default", "px_scatter")

    assert calls == 0


def test_the_go_backend_ignores_the_figure_engine():
    for engine in ("px_scatter", "go_figure"):
        _, _, calls, _ = _cached_run("backend_go", engine)
        assert calls == 0


# --------------------------------------------------------------------------- #
# When the faster build gives up
# --------------------------------------------------------------------------- #


def _small_frame(**changes):
    """The columns `_build_go_figure` reads, for a few rows in two frames."""
    frame = pd.DataFrame(
        {
            "x_final": [1.0, 2.0, 3.0, 4.0],
            "y_final": [5.0, 6.0, 7.0, 8.0],
            "snapshot_time_display": [0.0, 0.0, 1.0, 1.0],
            "entity_id": [1, 2, 1, 2],
            "icon_display": list("abcd"),
            "event": list("wxyz"),
            "group": ["u", "v", "u", "v"],
        }
    )
    return frame.assign(**changes)


def _small_kwargs(**changes):
    kwargs = dict(
        x="x_final",
        y="y_final",
        animation_frame="snapshot_time_display",
        animation_group="entity_id",
        text="icon_display",
        opacity=0,
    )
    kwargs.update(changes)
    return kwargs


def _build_small(frame, group_column=None, **kwargs):
    if group_column is not None:
        kwargs["color"] = group_column
    return animation._build_go_figure(
        frame,
        _small_kwargs(**kwargs),
        group_column=group_column,
        categories=None if group_column is None else ["u", "v"],
        hover_text=None,
        style_frame_trace=None,
    )


def test_the_helper_builds_a_small_figure_when_nothing_is_unusual():
    fig, annotation = _build_small(_small_frame(), group_column="group")

    assert annotation is None
    assert [frame.name for frame in fig.frames] == ["0.0", "1.0"]
    assert [trace.name for trace in fig.data] == ["u", "v"]


@pytest.mark.parametrize(
    "frame, kwargs, group_column",
    [
        (_small_frame().iloc[0:0], {}, None),
        (_small_frame(snapshot_time_display=[0.0, np.nan, 1.0, 1.0]), {}, None),
        (_small_frame(snapshot_time_display=[True, True, False, False]), {}, None),
        (
            _small_frame(snapshot_time_display=pd.to_datetime(["2025-01-01"] * 4)),
            {},
            None,
        ),
        (_small_frame(snapshot_time_display=["a", "a", 3, "b"]), {}, None),
        (_small_frame(group=["u", None, "u", "v"]), {}, "group"),
        (_small_frame(group=["u", "v", "u", "other"]), {}, "group"),
        (
            _small_frame(),
            {"hover_name": "event", "custom_data": ["group", "group"]},
            None,
        ),
    ],
    ids=[
        "no rows",
        "missing frame label",
        "boolean frame label",
        "datetime frame label",
        "mixed frame labels",
        "missing group",
        "unexpected group",
        "repeated custom_data",
    ],
)
def test_the_helper_gives_up_on_input_it_cannot_match(frame, kwargs, group_column):
    with pytest.raises(animation._CannotMatchPx):
        _build_small(frame, group_column=group_column, **kwargs)


def test_the_points_of_a_large_group_keep_the_order_plotly_express_gives_them():
    """A sort that is not stable moves tied keys about once a group is large
    enough, which no corpus frame is. The order of the points within a trace is
    the order of the frame's rows, whichever way they were sorted before."""
    rng = np.random.default_rng(3)
    n = 400
    frame = pd.DataFrame(
        {
            "x_final": rng.random(n),
            "y_final": rng.random(n),
            "snapshot_time_display": rng.choice([0.0, 1.0, 2.0], n),
            "entity_id": rng.permutation(n),
            "icon_display": ["i"] * n,
            "group": rng.choice(["u", "v"], n),
        }
    )

    fig, _ = _build_small(frame, group_column="group")
    expected = px.scatter(frame, color="group", **_small_kwargs())

    for frame_built, frame_expected in zip(fig.frames, expected.frames):
        assert frame_built.name == frame_expected.name
        # Matched by name: the figure's own code fixes the order of the groups.
        wanted = {trace.name: list(trace.ids) for trace in frame_expected.data}
        built = {trace.name: list(trace.ids) for trace in frame_built.data}
        assert built == wanted


def test_the_annotation_points_of_a_large_frame_keep_the_order_plotly_express_gives_them():
    rng = np.random.default_rng(5)
    n = 400
    frame = pd.DataFrame(
        {
            "x_final": rng.random(n),
            "_entity_annotation_y": rng.random(n),
            "snapshot_time_display": rng.choice([0.0, 1.0], n),
            "entity_id": rng.permutation(n),
            "_entity_annotation_text": ["t"] * n,
        }
    )
    kwargs = _small_kwargs(y="_entity_annotation_y", text="_entity_annotation_text")

    _, frames = animation._annotation_traces(
        frame,
        kwargs,
        lambda trace: trace,
        [str(v) for v in pd.unique(frame["snapshot_time_display"])],
    )
    expected = px.scatter(frame, **kwargs)

    assert [list(trace["ids"]) for trace in frames] == [
        list(frame_expected.data[0].ids) for frame_expected in expected.frames
    ]


def test_the_animation_controls_are_the_ones_plotly_express_builds():
    """`generate_animation` replaces the slider's labels later, so only this checks
    the buttons and steps the faster build produces."""
    frame = _small_frame()
    frame = pd.concat([frame, frame.assign(snapshot_time_display=2.0)])

    fig, _ = _build_small(frame)
    expected = px.scatter(frame, **_small_kwargs())

    layout, expected_layout = (
        fig.layout.to_plotly_json(),
        expected.layout.to_plotly_json(),
    )
    assert diff_values(expected_layout["updatemenus"], layout["updatemenus"]) == []
    assert diff_values(expected_layout["sliders"], layout["sliders"]) == []
    assert len(layout["sliders"][0]["steps"]) == 3


@pytest.mark.parametrize(
    "values, dtype",
    [
        ([1, None, 3, 4], "Int64"),
        ([1.5, None, 3.5, 4.5], "Float64"),
        ([True, None, False, True], "boolean"),
    ],
)
def test_a_nullable_column_with_missing_values_is_handed_to_plotly_express(
    values, dtype
):
    """Plotly converts a nullable column's values per slice, not as a whole: with
    one NA the whole column becomes floats, yet a slice without it stays integers
    when Plotly Express converts that slice by itself."""
    frame = _small_frame(entity_id=pd.array(values, dtype=dtype))

    with pytest.raises(animation._CannotMatchPx):
        _build_small(frame)


def test_a_nullable_column_without_missing_values_is_built_directly():
    frame = _small_frame(entity_id=pd.array([1, 2, 3, 4], dtype="Int64"))

    fig, _ = _build_small(frame)
    expected = px.scatter(frame, **_small_kwargs())

    assert [list(t.ids) for f in fig.frames for t in f.data] == [
        list(t.ids) for f in expected.frames for t in f.data
    ]
    assert [t.ids.dtype for f in fig.frames for t in f.data] == [
        t.ids.dtype for f in expected.frames for t in f.data
    ]


def test_nullable_custom_data_with_missing_values_matches_either_way():
    case = corpus.FIGURE_BY_NAME["hover_custom_data"]
    frame = _positioned(case.frame).copy()
    frame["age"] = frame["age"].astype("Int64")
    frame.loc[frame.index[::7], "age"] = pd.NA

    outcomes = []
    for engine in ("px_scatter", "go_figure"):
        outcomes.append(
            (
                corpus.run_figure(
                    frame,
                    case,
                    corpus.POSITIONED_BY_NAME[case.frame],
                    {"figure_engine": engine},
                ),
            )
        )

    assert diff_outcomes(outcomes[0][0], outcomes[1][0]) == []


def test_the_helper_gives_up_when_plotly_express_adds_a_per_point_attribute():
    """A px that began setting another per-point attribute would have it copied
    into every frame from the skeleton's one row."""
    real = px.scatter

    def with_extra_attribute(*args, **kwargs):
        fig = real(*args, **kwargs)
        fig.update_traces(textposition=["top center"])
        return fig

    with mock.patch.object(px, "scatter", with_extra_attribute):
        with pytest.raises(animation._CannotMatchPx):
            _build_small(_small_frame())


def test_a_figure_is_still_built_when_the_faster_build_fails_unexpectedly():
    case = corpus.FIGURE_BY_NAME["colour_by"]
    expected, _, _, _ = _cached_run("colour_by", "px_scatter")

    with mock.patch.object(animation, "_build_go_figure", side_effect=RuntimeError):
        actual = corpus.run_figure(
            _positioned(case.frame), case, corpus.POSITIONED_BY_NAME[case.frame], GO
        )

    assert diff_outcomes(expected, actual) == []


def test_an_unexpected_failure_of_the_faster_build_is_logged_as_a_warning(caplog):
    case = corpus.FIGURE_BY_NAME["default"]
    with (
        caplog.at_level("DEBUG", logger="vidigi.animation"),
        mock.patch.object(
            animation, "_build_go_figure", side_effect=RuntimeError("boom")
        ),
    ):
        corpus.run_figure(
            _positioned(case.frame), case, corpus.POSITIONED_BY_NAME[case.frame], GO
        )

    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert "px_scatter" in caplog.records[0].getMessage()


def test_a_planned_hand_over_is_only_logged_at_debug_level(caplog):
    case = corpus.FIGURE_BY_NAME["empty_frame"]
    with caplog.at_level("DEBUG", logger="vidigi.animation"):
        corpus.run_figure(
            _positioned(case.frame), case, corpus.POSITIONED_BY_NAME[case.frame], GO
        )

    assert [r.levelname for r in caplog.records] == ["DEBUG"]


def test_a_figure_built_directly_logs_nothing(caplog):
    case = corpus.FIGURE_BY_NAME["default"]
    with caplog.at_level("DEBUG", logger="vidigi.animation"):
        corpus.run_figure(
            _positioned(case.frame), case, corpus.POSITIONED_BY_NAME[case.frame], GO
        )

    assert caplog.records == []


def test_when_the_helper_gives_up_the_original_build_runs_on_the_whole_frame():
    case = corpus.FIGURE_BY_NAME["annotation"]
    scatter_calls = []
    real = px.scatter

    def spy(frame, *args, **kwargs):
        scatter_calls.append(len(frame))
        return real(frame, *args, **kwargs)

    with (
        mock.patch.object(animation, "_build_go_figure", side_effect=RuntimeError),
        mock.patch.object(px, "scatter", spy),
    ):
        corpus.run_figure(
            _positioned(case.frame), case, corpus.POSITIONED_BY_NAME[case.frame], GO
        )

    # The entity trace and the annotation trace, each over every row.
    assert len(scatter_calls) == 2
    assert scatter_calls[0] == scatter_calls[1] > 4


def test_the_faster_build_asks_plotly_express_for_one_row_per_colour_group_only():
    case = corpus.FIGURE_BY_NAME["colour_by"]
    scatter_calls = []
    real = px.scatter

    def spy(frame, *args, **kwargs):
        scatter_calls.append(len(frame))
        return real(frame, *args, **kwargs)

    with mock.patch.object(px, "scatter", spy):
        corpus.run_figure(
            _positioned(case.frame), case, corpus.POSITIONED_BY_NAME[case.frame], GO
        )

    assert len(scatter_calls) == 1
    # The groups of the "colour_by" case: urgent and routine, plus the first frame.
    assert scatter_calls[0] == 3


# --------------------------------------------------------------------------- #
# What a Plotly Express default or the figure object can change
# --------------------------------------------------------------------------- #


@pytest.fixture
def px_defaults():
    saved = (px.defaults.color_discrete_sequence, px.defaults.width)
    px.defaults.color_discrete_sequence = ["#111111", "#222222", "#333333", "#444444"]
    px.defaults.width = 733
    yield
    px.defaults.color_discrete_sequence, px.defaults.width = saved


@pytest.mark.parametrize("name", ["default", "colour_by", "colour_partial_map"])
def test_plotly_express_defaults_reach_the_figure_either_way(name, px_defaults):
    case = corpus.FIGURE_BY_NAME[name]
    positioned_case = corpus.POSITIONED_BY_NAME[case.frame]
    positioned = _positioned(case.frame)

    expected = corpus.run_figure(positioned, case, positioned_case, PX)
    actual = corpus.run_figure(positioned, case, positioned_case, GO)

    assert diff_outcomes(expected, actual) == []
    assert expected["value"]["layout"]["width"] == 733


def _figures(name):
    case = corpus.FIGURE_BY_NAME[name]
    return [
        _run(case, engine, keep_figure=True)[1]["figure"]
        for engine in ("px_scatter", "go_figure")
    ]


def test_both_engines_leave_the_figure_able_to_take_a_trace_in_a_subplot():
    """Plotly Express gives its figures a subplot grid, without which
    ``add_trace(row=, col=)`` raises. It has to survive the faster build."""
    for fig in _figures("default"):
        fig.add_trace(go.Scatter(x=[0], y=[0]), row=1, col=1)

        assert fig.data[-1].xaxis == "x"


def test_both_engines_give_the_figure_the_same_attributes():
    px_fig, go_fig = _figures("colour_by")

    assert set(vars(go_fig)) == set(vars(px_fig))
    assert go_fig._grid_ref == px_fig._grid_ref


@pytest.mark.parametrize("name", ["default", "colour_by", "annotation"])
def test_the_library_functions_that_edit_a_figure_give_the_same_result(name):
    results = []
    for fig in _figures(name):
        add_repeating_overlay(fig, "Closed", 2, 3, 3)
        add_subplot_panels(fig, row_heights=[0.7, 0.3])
        add_synchronised_trace(
            fig,
            lambda frame_name, index: go.Bar(
                x=[index], y=[index], xaxis="x2", yaxis="y2"
            ),
        )
        results.append(normalise_figure(fig))

    assert diff_values(results[0], results[1]) == []


# --------------------------------------------------------------------------- #
# The whole pipeline
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("case", corpus.END_TO_END_CASES, ids=lambda case: case.name)
def test_the_whole_animation_is_the_same_whichever_figure_engine_builds_it(case):
    log = corpus.get_log(case.log)

    expected = corpus.run_end_to_end(log, case, PX)
    actual = corpus.run_end_to_end(log, case, GO)

    assert diff_outcomes(expected, actual) == []


# --------------------------------------------------------------------------- #
# The switch
# --------------------------------------------------------------------------- #


def test_the_engines_are_go_figure_and_px_scatter_and_go_figure_is_the_default():
    assert get_args(FigureEngine) == ("go_figure", "px_scatter")
    for function in (generate_animation, animate_activity_log):
        default = inspect.signature(function).parameters["figure_engine"].default
        assert default == "go_figure"


@pytest.mark.parametrize("engine", ["PX_Scatter", "GO_FIGURE"])
def test_engine_matching_is_case_insensitive(engine):
    case = corpus.FIGURE_BY_NAME["default"]
    positioned_case = corpus.POSITIONED_BY_NAME[case.frame]
    positioned = _positioned(case.frame)

    lower = corpus.run_figure(
        positioned, case, positioned_case, {"figure_engine": engine.lower()}
    )
    mixed = corpus.run_figure(
        positioned, case, positioned_case, {"figure_engine": engine}
    )

    assert diff_outcomes(lower, mixed) == []
    assert mixed["kind"] == "ok"


@pytest.mark.parametrize("bad", ["px", "go", "plotly", "go_figure ", "", None, 1])
def test_an_unknown_engine_is_rejected_naming_the_options(bad):
    case = corpus.FIGURE_BY_NAME["default"]

    outcome = corpus.run_figure(
        _positioned(case.frame),
        case,
        corpus.POSITIONED_BY_NAME[case.frame],
        {"figure_engine": bad},
    )

    assert outcome["kind"] == "error"
    assert outcome["type"] == "ValueError"
    assert "go_figure" in outcome["message"] and "px_scatter" in outcome["message"]


def test_the_engine_is_checked_before_any_work_on_the_frame():
    with pytest.raises(ValueError, match="figure_engine"):
        generate_animation(None, None, figure_engine="nonsense")


def test_animate_activity_log_rejects_a_bad_engine_before_reshaping():
    with mock.patch.object(animation, "reshape_for_animations") as reshape:
        with pytest.raises(ValueError, match="figure_engine"):
            animate_activity_log(pd.DataFrame(), None, figure_engine="nonsense")

    reshape.assert_not_called()


@pytest.mark.parametrize(
    "engine, builds_itself", [("go_figure", True), ("px_scatter", False)]
)
def test_each_name_runs_its_own_build(engine, builds_itself):
    case = corpus.FIGURE_BY_NAME["default"]
    with mock.patch.object(
        animation, "_build_go_figure", wraps=animation._build_go_figure
    ) as build:
        corpus.run_figure(
            _positioned(case.frame),
            case,
            corpus.POSITIONED_BY_NAME[case.frame],
            {"figure_engine": engine},
        )

    assert build.called is builds_itself


@pytest.mark.parametrize(
    "engine, builds_itself", [("go_figure", True), ("px_scatter", False)]
)
def test_animate_activity_log_passes_the_engine_on(engine, builds_itself):
    case = next(c for c in corpus.END_TO_END_CASES if c.name == "default")
    with mock.patch.object(
        animation, "_build_go_figure", wraps=animation._build_go_figure
    ) as build:
        corpus.run_end_to_end(corpus.get_log(case.log), case, {"figure_engine": engine})

    assert build.called is builds_itself
