"""``reshape_for_animations``: the numpy engine must match the pandas engine exactly.

The pandas engine is the original implementation, kept as the reference. The numpy
engine is a vectorised rewrite, and the library's promise is that choosing between
them changes speed and nothing else - not a value, a dtype, a column's position, a
row's position, an error message or a warning. Every comparison here is exact
(``tests/engine_compare.py``).

Three layers:

* the fixed corpus of awkward logs in ``tests/engine_corpus.py``;
* the same corpus again with the numpy engine forced to work through the snapshots
  a few pairs at a time, so the block boundaries are exercised (the real block size
  is far larger than any test log);
* random logs, for the cases nobody thought of. ``VIDIGI_FUZZ_SEEDS=2000`` runs many
  more locally.
"""

import inspect
from pathlib import Path
from typing import get_args

import numpy as np
import pandas as pd
import pytest

from tests import engine_corpus as corpus
from tests.engine_compare import diff_outcomes
from tests.test_engine_corpus import FUZZ_SEEDS
from vidigi.animation import animate_activity_log
import vidigi.prep as prep
from vidigi.prep import ReshapeEngine, _pair_keys, reshape_for_animations

PANDAS = {"engine": "pandas"}
NUMPY = {"engine": "numpy"}

# Block sizes (in entity-snapshot pairs): 1 puts every snapshot in its own block,
# 3 splits snapshots unevenly, 17 is larger than most of the small logs' snapshots.
CHUNK_SIZES = (1, 3, 17)

CASE_IDS = [case.name for case in corpus.RESHAPE_CASES]


@pytest.mark.parametrize("name", CASE_IDS)
def test_numpy_engine_matches_pandas_engine(name):
    expected = corpus.reshape_outcome(name, PANDAS)
    actual = corpus.reshape_outcome(name, NUMPY)

    assert diff_outcomes(expected, actual) == []


@pytest.mark.parametrize("pairs", CHUNK_SIZES)
@pytest.mark.parametrize("name", CASE_IDS)
def test_numpy_engine_is_unchanged_by_how_it_splits_the_snapshots(name, pairs):
    case = corpus.RESHAPE_BY_NAME[name]
    expected = corpus.reshape_outcome(name, PANDAS)

    with corpus.reshape_chunk_pairs(pairs):
        actual = corpus.run_reshape(corpus.get_log(case.log), case.kwargs, NUMPY)

    assert diff_outcomes(expected, actual) == []


@pytest.mark.parametrize("seed", FUZZ_SEEDS)
def test_numpy_engine_matches_pandas_engine_on_random_logs(seed):
    expected = corpus.fuzz_outcome(seed, PANDAS)
    actual = corpus.fuzz_outcome(seed, NUMPY)

    assert diff_outcomes(expected, actual) == []


@pytest.mark.parametrize("pairs", CHUNK_SIZES)
@pytest.mark.parametrize("seed", FUZZ_SEEDS)
def test_numpy_engine_matches_on_random_logs_when_split_into_blocks(seed, pairs):
    expected = corpus.fuzz_outcome(seed, PANDAS)

    with corpus.reshape_chunk_pairs(pairs):
        actual = corpus.run_reshape(*corpus.fuzz_reshape_case(seed), NUMPY)

    assert diff_outcomes(expected, actual) == []


# --------------------------------------------------------------------------- #
# The (entity, snapshot) key
# --------------------------------------------------------------------------- #


def test_pair_keys_sort_by_entity_then_snapshot_and_are_unique():
    entity = np.array([0, 0, 1, 1, 2, 2])
    snapshot = np.array([0, 3, 0, 3, 0, 3])

    keys = _pair_keys(entity, snapshot, n_snapshots=3)

    assert keys.tolist() == [0, 3, 4, 7, 8, 11]
    assert (keys // 4).tolist() == entity.tolist()
    assert (keys % 4).tolist() == snapshot.tolist()


def test_pair_keys_do_not_overflow_32_bits():
    """Pyodide's ``intp`` is 32 bits wide, and factorize and searchsorted return
    it. The product of entity code and grid size passes 2**31 on a large, finely
    gridded run; it must be formed in 64 bits."""
    entity = np.array([50_000], dtype=np.int32)
    snapshot = np.array([60_000], dtype=np.int32)

    keys = _pair_keys(entity, snapshot, n_snapshots=100_000)

    assert keys.dtype == np.int64
    assert keys.tolist() == [50_000 * 100_001 + 60_000]
    assert keys[0] > np.iinfo(np.int32).max
    assert (keys // 100_001).tolist() == [50_000]
    assert (keys % 100_001).tolist() == [60_000]


# --------------------------------------------------------------------------- #
# The switch
# --------------------------------------------------------------------------- #


def test_the_engines_are_numpy_and_pandas_and_numpy_is_the_default():
    assert get_args(ReshapeEngine) == ("numpy", "pandas")
    default = inspect.signature(reshape_for_animations).parameters["engine"].default
    assert default == "numpy"
    default = (
        inspect.signature(animate_activity_log).parameters["reshape_engine"].default
    )
    assert default == "numpy"


@pytest.mark.parametrize("engine", ["NumPy", "PANDAS"])
def test_engine_matching_is_case_insensitive(engine):
    log = corpus.get_log("stable")
    kwargs = dict(every_x_time_units=30, limit_duration=120)

    lower = reshape_for_animations(log, **kwargs, engine=engine.lower())
    mixed = reshape_for_animations(log, **kwargs, engine=engine)

    assert lower.equals(mixed)


@pytest.mark.parametrize("bad", ["polars", "", None, 1])
def test_an_unknown_engine_is_rejected_naming_the_options(bad):
    with pytest.raises(ValueError, match=r"engine.*'numpy'.*'pandas'"):
        reshape_for_animations(corpus.get_log("stable"), engine=bad)


def test_the_engine_is_checked_before_the_log_is_looked_at():
    with pytest.raises(ValueError, match="Invalid engine"):
        reshape_for_animations("not a log", engine="polars")


def test_animate_activity_log_passes_reshape_engine_through(monkeypatch):
    """Spy on what `animate_activity_log` hands to `reshape_for_animations`."""
    import vidigi.animation as animation

    seen = []
    real = animation.reshape_for_animations

    def spy(*args, **kwargs):
        seen.append(kwargs["engine"])
        return real(*args, **kwargs)

    monkeypatch.setattr(animation, "reshape_for_animations", spy)
    case = corpus.END_TO_END_CASES[0]
    log = corpus.get_log(case.log)

    for engine in ("pandas", "numpy"):
        corpus.run_end_to_end(log, case, {"reshape_engine": engine})

    assert seen == ["pandas", "numpy"]


def test_animate_activity_log_rejects_an_unknown_reshape_engine():
    case = corpus.END_TO_END_CASES[0]
    outcome = corpus.run_end_to_end(
        corpus.get_log(case.log), case, {"reshape_engine": "polars"}
    )

    assert outcome["kind"] == "error"
    assert outcome["type"] == "ValueError"
    assert "Invalid engine" in outcome["message"]


@pytest.mark.parametrize("case", corpus.END_TO_END_CASES, ids=lambda c: c.name)
def test_the_whole_animation_is_the_same_whichever_reshape_engine_builds_it(case):
    log = corpus.get_log(case.log)

    expected = corpus.run_end_to_end(log, case, {"reshape_engine": "pandas"})
    actual = corpus.run_end_to_end(log, case, {"reshape_engine": "numpy"})

    assert diff_outcomes(expected, actual) == []


# --------------------------------------------------------------------------- #
# Things the output comparison alone cannot see
# --------------------------------------------------------------------------- #


def test_the_block_size_setting_is_read_when_the_engine_runs(monkeypatch):
    """Output is identical however the snapshots are split, so the parity tests
    above would pass even if the engine ignored the setting. Count the blocks."""
    import vidigi.prep as prep

    case = corpus.RESHAPE_BY_NAME["overloaded__cap5"]
    log = corpus.get_log(case.log)
    calls = []
    real = prep._pair_keys
    monkeypatch.setattr(
        prep, "_pair_keys", lambda *args: calls.append(1) or real(*args)
    )

    corpus.run_reshape(log, case.kwargs, NUMPY)
    one_block = len(calls)
    calls.clear()
    with corpus.reshape_chunk_pairs(1):
        corpus.run_reshape(log, case.kwargs, NUMPY)

    # One call for the log's own rows, then one per block of snapshots.
    assert one_block == 2
    assert len(calls) > 10


@pytest.mark.parametrize(
    "name",
    [
        "stable__default",
        "stable_late_start__default",
        "overloaded__cap5",
        "overloaded_shuffled_keep_index__cap5",
        "overloaded_index_tied_shuffled__cap5",
        "crowded_missing_departs__cap1",
        "overloaded_nan_events__cap5",
    ],
)
def test_the_intermediate_snapshot_frame_is_the_same_whichever_engine_builds_it(
    name, tmp_path
):
    """`save_intermediate_outputs` writes the frame both engines build before the
    shared post-processing, which re-sorts rows and so hides any difference in
    their order. Compare it directly."""
    case = corpus.RESHAPE_BY_NAME[name]
    log = corpus.get_log(case.log)
    written = {}
    for engine in ("pandas", "numpy"):
        prefix = str(tmp_path / engine)
        corpus.run_reshape(
            log,
            {**case.kwargs, "save_intermediate_outputs": prefix},
            {"engine": engine},
        )
        written[engine] = Path(f"{prefix}_2_full_entity_df.csv").read_text(
            encoding="utf-8"
        )

    assert written["numpy"] == written["pandas"]


def test_an_empty_stretch_in_the_middle_keeps_its_placeholder_rows_in_order(tmp_path):
    """A snapshot with nobody present gets a placeholder row. With a quiet stretch
    between two busy ones those rows belong in the middle of the frame, not at
    the end. The shared code re-sorts afterwards, so compare the frame before it."""
    full = corpus.get_log("stable")
    # Entities still in the system at the end never leave, so are present forever.
    base = full[
        full["entity_id"].isin(full.loc[full["event"] == "depart", "entity_id"])
    ]
    later = base.copy()
    later["entity_id"] = later["entity_id"] + 10_000
    later["time"] = later["time"] + base["time"].max() + 300
    log = pd.concat([base, later], ignore_index=True)
    kwargs = dict(
        every_x_time_units=20,
        limit_duration=int(later["time"].max()),
        save_intermediate_outputs="",
    )

    written = {}
    for engine in ("pandas", "numpy"):
        prefix = str(tmp_path / engine)
        corpus.run_reshape(
            log, {**kwargs, "save_intermediate_outputs": prefix}, {"engine": engine}
        )
        written[engine] = pd.read_csv(f"{prefix}_2_full_entity_df.csv")

    frame = written["pandas"]
    empty = frame["entity_id"].isna()
    assert empty.any() and not empty.iloc[0]
    assert not empty[empty.idxmax() :].all()  # busy again after the quiet stretch
    assert frame["snapshot_time"].is_monotonic_increasing
    assert written["numpy"].equals(frame)


def test_an_empty_window_fails_the_same_way_in_both_engines():
    """Pinned 2.0.0 behaviour (pending_fixes.md #5): nobody is present at any
    snapshot, so the first thing to fail is the lookup of the entity column."""
    log = corpus.get_log("stable_late_start")
    kwargs = dict(every_x_time_units=10, limit_duration=50)

    expected = corpus.run_reshape(log, kwargs, PANDAS)
    actual = corpus.run_reshape(log, kwargs, NUMPY)

    assert expected["kind"] == "error"
    assert expected["type"] == "KeyError"
    assert diff_outcomes(expected, actual) == []


# --------------------------------------------------------------------------- #
# Which implementation ran
#
# Every comparison above would pass if "pandas" quietly ran the numpy engine, so
# say which one runs.
# --------------------------------------------------------------------------- #


def _record_which_engine_runs(monkeypatch):
    called = []
    for name in ("_snapshot_rows_pandas", "_snapshot_rows_numpy"):
        real = getattr(prep, name)

        def spy(*args, _name=name, _real=real, **kwargs):
            called.append(_name.removeprefix("_snapshot_rows_"))
            return _real(*args, **kwargs)

        monkeypatch.setattr(prep, name, spy)
    return called


def test_each_engine_name_runs_its_own_implementation(monkeypatch):
    called = _record_which_engine_runs(monkeypatch)
    log = corpus.get_log("stable")

    for engine in ("pandas", "numpy", "PANDAS", "NumPy"):
        reshape_for_animations(
            log, every_x_time_units=30, limit_duration=120, engine=engine
        )

    assert called == ["pandas", "numpy", "pandas", "numpy"]


def test_animate_activity_log_reshape_engine_selects_the_implementation(monkeypatch):
    called = _record_which_engine_runs(monkeypatch)
    case = corpus.END_TO_END_CASES[0]
    log = corpus.get_log(case.log)

    for engine in ("pandas", "numpy"):
        corpus.run_end_to_end(log, case, {"reshape_engine": engine})

    assert called == ["pandas", "numpy"]


# --------------------------------------------------------------------------- #
# Logs the numpy engine hands to the pandas one
# --------------------------------------------------------------------------- #

# Index labels with no order the numpy engine reproduces (it would rank missing
# labels, rank unorderable ones where pandas raises, and return float64 where
# pandas returns Float64), and categorical columns (pandas warns on every
# snapshot). The output must be the pandas engine's, so it is given to it.
HANDED_TO_PANDAS = [
    "overloaded_index_nan_labels__cap5",
    "overloaded_index_nullable_int__cap5",
    "overloaded_index_categorical__err_cap5",
    "overloaded_index_mixed__err_cap5",
    "overloaded_categorical_columns__cap5",
]
# Plain numbers and dates are ranked by the numpy engine itself.
HANDLED_BY_NUMPY = [
    "overloaded__cap5",
    "overloaded_index_floats__cap5",
    "overloaded_index_negative__cap5",
    "overloaded_index_datetimes__cap5",
    "overloaded_index_offset__cap5",
    "overloaded_index_tied__cap5",
]


@pytest.mark.parametrize("name", HANDED_TO_PANDAS)
def test_logs_the_numpy_engine_cannot_reproduce_are_given_to_the_pandas_engine(
    name, monkeypatch
):
    called = _record_which_engine_runs(monkeypatch)
    case = corpus.RESHAPE_BY_NAME[name]

    actual = corpus.run_reshape(corpus.get_log(case.log), case.kwargs, NUMPY)

    assert called == ["pandas"]
    assert diff_outcomes(corpus.reshape_outcome(name, PANDAS), actual) == []


@pytest.mark.parametrize("name", HANDLED_BY_NUMPY)
def test_ordinary_logs_are_not_given_to_the_pandas_engine(name, monkeypatch):
    called = _record_which_engine_runs(monkeypatch)
    case = corpus.RESHAPE_BY_NAME[name]

    corpus.run_reshape(corpus.get_log(case.log), case.kwargs, NUMPY)

    assert called == ["numpy"]


def test_missing_labels_in_a_column_called_index_are_handled_like_missing_index_labels(
    monkeypatch,
):
    called = _record_which_engine_runs(monkeypatch)
    case = corpus.RESHAPE_BY_NAME["stable_index_column__index_column_shadows_index"]
    log = corpus.get_log(case.log)
    log["index"] = log["index"].astype(float)
    log.loc[log.index[::5], "index"] = np.nan

    expected = corpus.run_reshape(log, case.kwargs, PANDAS)
    actual = corpus.run_reshape(log, case.kwargs, NUMPY)

    assert called == ["pandas", "pandas"]
    assert diff_outcomes(expected, actual) == []


# --------------------------------------------------------------------------- #
# Blocks
# --------------------------------------------------------------------------- #


def _block_sizes(monkeypatch):
    """Pair counts handed to `_pair_keys`, after the first call (the log's rows)."""
    sizes = []
    real = prep._pair_keys

    def spy(entity, snapshot, n_snapshots):
        sizes.append(len(entity))
        return real(entity, snapshot, n_snapshots)

    monkeypatch.setattr(prep, "_pair_keys", spy)
    return sizes


@pytest.mark.parametrize("pairs", [1, 3, 17, 200])
def test_blocks_stay_within_the_pair_budget_and_cover_every_pair(monkeypatch, pairs):
    """Output does not depend on how snapshots are grouped, so nothing above can
    notice a block twice the intended size, or pairs lost or counted twice."""
    case = corpus.RESHAPE_BY_NAME["overloaded__cap5"]
    log = corpus.get_log(case.log)
    sizes = _block_sizes(monkeypatch)

    with corpus.reshape_chunk_pairs(pairs):
        corpus.run_reshape(log, case.kwargs, NUMPY)
    sizes = sizes[1:]

    # Present (entity, snapshot) pairs, counted without the engine's own code.
    arrivals = log[log["event"] == "arrival"].set_index("entity_id")["time"]
    departs = log[log["event"] == "depart"].set_index("entity_id")["time"]
    departs = departs.reindex(arrivals.index)
    limit, every = case.kwargs["limit_duration"], case.kwargs["every_x_time_units"]
    per_snapshot = [
        int(((arrivals <= t) & ((departs >= t) | departs.isna())).sum())
        for t in range(0, limit + every, every)
    ]
    assert sum(sizes) == sum(per_snapshot)
    assert max(sizes) <= max(pairs, max(per_snapshot))
    if pairs == 17:
        assert len(sizes) > 1


def _busy_log(n_entities=3000, seed=7):
    """A queue that is long all the time: many entities present at every snapshot."""
    rng = np.random.default_rng(seed)
    arrive = np.sort(rng.uniform(0, 5000, n_entities)).round(1)
    wait = rng.exponential(600, n_entities).round(1)
    ids = np.arange(n_entities)
    return pd.DataFrame(
        {
            "entity_id": np.concatenate([ids, ids, ids]),
            "event_type": ["arrival_departure"] * n_entities
            + ["queue"] * n_entities
            + ["arrival_departure"] * n_entities,
            "event": ["arrival"] * n_entities
            + ["wait"] * n_entities
            + ["depart"] * n_entities,
            "time": np.concatenate([arrive, arrive, arrive + wait]),
        }
    )


def test_a_run_big_enough_for_several_blocks_at_the_real_block_size(monkeypatch):
    """Every other test forces small blocks. This one is simply large: with the
    real setting it must still split into blocks, and still match pandas."""
    log = _busy_log()
    kwargs = dict(every_x_time_units=10, limit_duration=6000, step_snapshot_max=20)
    sizes = _block_sizes(monkeypatch)

    actual = corpus.run_reshape(log, kwargs, NUMPY)
    sizes = sizes[1:]
    expected = corpus.run_reshape(log, kwargs, PANDAS)

    assert len(sizes) >= 2 and sum(sizes) > prep._RESHAPE_CHUNK_PAIRS
    assert max(sizes) <= prep._RESHAPE_CHUNK_PAIRS  # no snapshot has that many
    assert diff_outcomes(expected, actual) == []


# --------------------------------------------------------------------------- #
# 32-bit intp (Pyodide)
# --------------------------------------------------------------------------- #


class _NumpyWithA32BitIntp:
    """`numpy` as a 32-bit build sees it, for the two functions that need `intp`.

    There, `np.intp` is int32, and `np.bincount` and `np.repeat` refuse an int64
    argument ("cannot safely cast"). Nothing here can run in WebAssembly, but this
    catches the engine handing them 64-bit arrays, which is the mistake to make.
    """

    intp = np.int32

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def _require_32_bit(values):
        values = np.asarray(values)
        if values.dtype.kind in "iu" and values.dtype.itemsize > 4:
            raise TypeError(
                f"Cannot cast array data from dtype('{values.dtype}') to "
                "dtype('int32') according to the rule 'safe'"
            )

    def bincount(self, values, *args, **kwargs):
        self._require_32_bit(values)
        return np.bincount(values, *args, **kwargs)

    def repeat(self, values, repeats, *args, **kwargs):
        self._require_32_bit(repeats)
        return np.repeat(values, repeats, *args, **kwargs)


@pytest.mark.parametrize("pairs", [None, 3])
def test_the_numpy_engine_only_gives_intp_sized_arrays_to_bincount_and_repeat(
    monkeypatch, pairs
):
    case = corpus.RESHAPE_BY_NAME["overloaded__cap5"]
    log = corpus.get_log(case.log)
    expected = corpus.reshape_outcome(case.name, PANDAS)
    monkeypatch.setattr(prep, "np", _NumpyWithA32BitIntp())

    if pairs:
        with corpus.reshape_chunk_pairs(pairs):
            actual = corpus.run_reshape(log, case.kwargs, NUMPY)
    else:
        actual = corpus.run_reshape(log, case.kwargs, NUMPY)

    assert actual["kind"] == "ok"
    assert diff_outcomes(expected, actual) == []
