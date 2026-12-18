"""`reshape_engine` on the functions built on `reshape_for_animations`.

`queue_size_over_time`, `activity_occupancy_stats`, `plot_queue_size`,
`plot_warm_up_diagnostic`, and the `EventLogger` / `TrialLogger` methods that wrap
them (`plot_queue_size`, `plot_warm_up_diagnostic`, and `generate_dfg` with
`occupancy_metrics=True`) all count queues by reshaping the log. Each takes
`reshape_engine` and passes it on as `reshape_for_animations`' `engine`.

The two engines themselves are held to each other in
`test_engine_parity_reshape.py`. These tests cover the plumbing on top:

- every entry point gives identical output under either engine, on the corpus of
  awkward logs and on a multi-run trial;
- the value really reaches `reshape_for_animations`, since the parity tests
  would also pass if the argument were ignored;
- a mistyped value is rejected before any work, including on paths that never
  reshape (a warm-up diagnostic of resource occupancy, a process map without
  occupancy figures), where it would otherwise be silently accepted.
"""

import pytest

import vidigi.analysis
from tests import engine_corpus as corpus
from tests.engine_compare import call, diff_outcomes, normalise_figure
from vidigi.analysis import activity_occupancy_stats, queue_size_over_time
from vidigi.logging import TrialLogger
from vidigi.plots import plot_queue_size, plot_warm_up_diagnostic

ENGINES = ("numpy", "pandas")

# Corpus logs that both functions reject, under either engine: entities with
# two arrivals, index labels that cannot be ranked, a named index that shadows
# the column reset_index creates, and a log with no arrivals. Confirmed by a
# scratch run of every log; listed so a log cannot pass by failing on both sides.
LOGS_THAT_RAISE = {
    "handoff",
    "overloaded_index_categorical",
    "overloaded_index_mixed",
    "stable_named_index",
    "stable_no_arrivals",
}

OVERLOADED = dict(capacity=2, mean_iat=3.0, mean_service=20.0)


def _trial(until=300.0):
    """Three runs of the overloaded clinic, so queues form in every run."""
    return TrialLogger(
        [
            corpus.clinic_logger(seed, run_number=run, until=until, **OVERLOADED)
            for run, seed in enumerate((2, 3, 4), start=1)
        ]
    )


def _figure(fig):
    return normalise_figure(fig)


def _graph(graph):
    # A dict, so that diff_outcomes compares the text rather than only its type.
    return {"source": graph.source}


# --------------------------------------------------------------------------- #
# Identical output
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("case", corpus.ANALYSIS_CASES, ids=lambda case: case.name)
def test_analysis_cases_match_across_engines(case):
    log = corpus.get_log(case.log)

    by_engine = {
        engine: corpus.run_analysis(log, case, {"reshape_engine": engine})
        for engine in ENGINES
    }

    assert by_engine["numpy"]["kind"] == case.expect
    assert diff_outcomes(by_engine["pandas"], by_engine["numpy"]) == []


def _sweep_call(function, log, columns, engine):
    if function == "queue_size_over_time":
        return call(
            queue_size_over_time,
            log,
            ["wait", "review_wait"],
            300,
            every_x_time_units=10,
            reshape_engine=engine,
            **columns,
        )
    return call(
        activity_occupancy_stats,
        log,
        every_x_time_units=10,
        limit_duration=300,
        reshape_engine=engine,
        **columns,
    )


@pytest.mark.parametrize(
    "function", ["queue_size_over_time", "activity_occupancy_stats"]
)
@pytest.mark.parametrize("name", list(corpus.LOG_BUILDERS))
def test_every_corpus_log_matches_across_engines(name, function):
    """Every awkward log, including those where the numpy engine hands over to
    the pandas one, and those that raise: the error and warnings must match too."""
    columns = corpus.RENAMED if name == "review_renamed_columns" else {}

    by_engine = {
        engine: _sweep_call(function, corpus.get_log(name), columns, engine)
        for engine in ENGINES
    }

    expected_kind = "error" if name in LOGS_THAT_RAISE else "ok"
    assert by_engine["numpy"]["kind"] == expected_kind
    assert diff_outcomes(by_engine["pandas"], by_engine["numpy"]) == []


# Each takes a trial and the engine keyword arguments, and returns something
# diff_outcomes can compare.
TRIAL_ENTRY_POINTS = {
    "plot_queue_size": lambda trial, **engine: _figure(
        plot_queue_size(
            trial.to_dataframe(), ["wait"], 300, every_x_time_units=10, **engine
        )
    ),
    "plot_queue_size_go_warm_up": lambda trial, **engine: _figure(
        plot_queue_size(
            trial.to_dataframe(),
            ["wait"],
            300,
            every_x_time_units=10,
            warm_up=50,
            backend="go",
            **engine,
        )
    ),
    "plot_warm_up_diagnostic": lambda trial, **engine: _figure(
        plot_warm_up_diagnostic(
            trial.to_dataframe(),
            series="queue",
            event="wait",
            every_x_time_units=10,
            windows=(2, 4),
            show_runs=True,
            **engine,
        )
    ),
    "TrialLogger.plot_queue_size": lambda trial, **engine: _figure(
        trial.plot_queue_size(["wait"], 300, every_x_time_units=10, **engine)
    ),
    "TrialLogger.plot_warm_up_diagnostic": lambda trial, **engine: _figure(
        trial.plot_warm_up_diagnostic(
            series="queue",
            event="wait",
            every_x_time_units=10,
            windows=(2, 4),
            **engine,
        )
    ),
    "EventLogger.generate_dfg": lambda trial, **engine: _graph(
        trial.get_log_by_run(2).generate_dfg(
            occupancy_metrics=True, occupancy_snapshot_interval=10, **engine
        )
    ),
    "TrialLogger.generate_dfg_one_run": lambda trial, **engine: _graph(
        trial.generate_dfg(
            run_number=3,
            occupancy_metrics=True,
            occupancy_snapshot_interval=10,
            **engine,
        )
    ),
    "TrialLogger.generate_dfg_across_runs": lambda trial, **engine: _graph(
        trial.generate_dfg(
            across_runs=True,
            warm_up=50,
            occupancy_metrics=True,
            occupancy_snapshot_interval=10,
            **engine,
        )
    ),
}


@pytest.mark.parametrize("entry", list(TRIAL_ENTRY_POINTS))
def test_plots_and_process_maps_match_across_engines(entry):
    trial = _trial()

    by_engine = {
        engine: call(TRIAL_ENTRY_POINTS[entry], trial, reshape_engine=engine)
        for engine in ENGINES
    }

    assert by_engine["numpy"]["kind"] == "ok", by_engine["numpy"].get("message")
    assert diff_outcomes(by_engine["pandas"], by_engine["numpy"]) == []
    if entry.endswith(("generate_dfg", "one_run", "across_runs")):
        # The occupancy figures are drawn, so the reshape really took part.
        assert "avg queued" in by_engine["numpy"]["value"]["source"]


# --------------------------------------------------------------------------- #
# The value reaches reshape_for_animations
# --------------------------------------------------------------------------- #


@pytest.fixture
def reshape_calls(monkeypatch):
    """The `engine` of every `reshape_for_animations` call the analysis
    functions make (all of the entry points reach it through
    `vidigi.analysis`)."""
    engines = []
    real = vidigi.analysis.reshape_for_animations

    def spy(*args, **kwargs):
        engines.append(kwargs.get("engine"))
        return real(*args, **kwargs)

    monkeypatch.setattr(vidigi.analysis, "reshape_for_animations", spy)
    return engines


ANALYSIS_ENTRY_POINTS = {
    "queue_size_over_time": lambda trial, **engine: queue_size_over_time(
        trial.to_dataframe(), ["wait"], 100, every_x_time_units=10, **engine
    ),
    "activity_occupancy_stats": lambda trial, **engine: activity_occupancy_stats(
        trial.to_dataframe(), every_x_time_units=10, limit_duration=100, **engine
    ),
}
ALL_ENTRY_POINTS = {**ANALYSIS_ENTRY_POINTS, **TRIAL_ENTRY_POINTS}


@pytest.mark.parametrize(
    "given, expected",
    [(None, "numpy"), ("pandas", "pandas"), ("PANDAS", "pandas"), ("Numpy", "numpy")],
    ids=["default", "pandas", "upper_case", "mixed_case"],
)
@pytest.mark.parametrize("entry", list(ALL_ENTRY_POINTS))
def test_the_engine_reaches_reshape_for_animations(
    entry, given, expected, reshape_calls
):
    engine = {} if given is None else {"reshape_engine": given}

    ALL_ENTRY_POINTS[entry](_trial(until=100.0), **engine)

    # One reshape per run counted (so one or three here), each with the engine
    # asked for.
    assert reshape_calls
    assert reshape_calls == [expected] * len(reshape_calls)


# --------------------------------------------------------------------------- #
# Invalid values
# --------------------------------------------------------------------------- #

# Paths that never reshape, where an unchecked value would be silently ignored.
NON_RESHAPING_ENTRY_POINTS = {
    "activity_occupancy_stats_no_queues": lambda trial, **engine: (
        activity_occupancy_stats(
            trial.to_dataframe(), every_x_time_units=10, include_queues=False, **engine
        )
    ),
    "plot_warm_up_diagnostic_occupancy": lambda trial, **engine: (
        plot_warm_up_diagnostic(
            trial.to_dataframe(),
            series="occupancy",
            event="treat_start",
            every_x_time_units=10,
            windows=(2, 4),
            **engine,
        )
    ),
    "plot_warm_up_diagnostic_duration": lambda trial, **engine: (
        plot_warm_up_diagnostic(
            trial.to_dataframe(),
            series="duration",
            first_event="arrival",
            second_event="depart",
            windows=(2, 4),
            **engine,
        )
    ),
    "EventLogger.generate_dfg_no_occupancy": lambda trial, **engine: (
        trial.get_log_by_run(1).generate_dfg(**engine)
    ),
    "TrialLogger.generate_dfg_no_occupancy": lambda trial, **engine: (
        trial.generate_dfg(**engine)
    ),
    "TrialLogger.generate_dfg_across_runs_no_occupancy": lambda trial, **engine: (
        trial.generate_dfg(across_runs=True, warm_up=0, **engine)
    ),
}


@pytest.mark.parametrize("entry", list(NON_RESHAPING_ENTRY_POINTS))
def test_paths_that_do_not_reshape_accept_either_engine(entry, reshape_calls):
    """The check added for a mistyped value must not reject a valid one."""
    for engine in ("numpy", "PANDAS"):
        NON_RESHAPING_ENTRY_POINTS[entry](_trial(until=100.0), reshape_engine=engine)

    assert reshape_calls == []


@pytest.mark.parametrize("value", ["polars", "", None, 1])
@pytest.mark.parametrize(
    "entry", list({**ALL_ENTRY_POINTS, **NON_RESHAPING_ENTRY_POINTS})
)
def test_an_invalid_engine_is_rejected_before_any_reshape(entry, value, reshape_calls):
    function = {**ALL_ENTRY_POINTS, **NON_RESHAPING_ENTRY_POINTS}[entry]

    with pytest.raises(ValueError, match="Invalid reshape_engine passed") as caught:
        function(_trial(until=100.0), reshape_engine=value)

    assert "'numpy'" in str(caught.value) and "'pandas'" in str(caught.value)
    assert reshape_calls == []


def test_reshape_for_animations_still_names_its_own_argument():
    """The check is shared, but `reshape_for_animations` takes `engine`, so its
    message must keep saying so."""
    with pytest.raises(ValueError, match="Invalid engine passed: 'polars'"):
        vidigi.analysis.reshape_for_animations(
            corpus.get_log("stable"), every_x_time_units=10, engine="polars"
        )
