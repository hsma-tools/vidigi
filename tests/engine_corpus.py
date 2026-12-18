"""Seeded event logs, argument sets and runners for comparing vidigi's engines.

This is the shared test data for two consumers:

- the parity tests, which run each new implementation against the existing one
  it replaces and require identical output; and
- ``dev/engine_baseline.py``, which captures the same cases from the released
  vidigi 2.0.0 so that both implementations can be checked against it.

It is not collected by pytest (no ``test_`` prefix) and only uses vidigi
features that already exist in 2.0.0, so it imports under either.

The cases are deliberately adversarial rather than representative - shuffled
rows that keep their original index labels, tied timestamps, missing
departures, string IDs, NaN events, duplicated index labels - because those are
where a re-implementation of the same logic is most likely to drift from the
original. Everything is seeded, so the same cases come out every run.

Four stages, each feeding the next (the baseline script feeds each stage from
the captured output of the one before it, so a difference is always attributable
to one function):

1. ``RESHAPE_CASES``     -> ``vidigi.prep.reshape_for_animations``
2. ``POSITIONED_CASES``  -> ``vidigi.prep.generate_animation_df``
3. ``FIGURE_CASES``      -> ``vidigi.animation.generate_animation``
4. ``END_TO_END_CASES`` and ``ANALYSIS_CASES``, which start from a raw log.

Every case says whether it is meant to succeed or raise (``case.expect``, from an
``err`` in its name), so a case cannot pass vacuously by failing on both sides.
``fuzz_reshape_case`` adds random small logs for the differential and
metamorphic tests; ``reshape_outcome`` and ``fuzz_outcome`` cache results so
tests share one run of the slow pandas engine.
"""

from __future__ import annotations

import contextlib
import functools
import random
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import simpy

from tests.engine_compare import call, normalise_figure
from vidigi.analysis import activity_occupancy_stats, queue_size_over_time
from vidigi.animation import animate_activity_log, generate_animation
from vidigi.logging import EventLogger
from vidigi.prep import generate_animation_df, reshape_for_animations
from vidigi.resources import VidigiStore
from vidigi.utils import EventPosition, create_event_position_df

PRIORITIES = ["urgent", "routine", "routine"]


def _expected_kind(name: str) -> str:
    """Whether a case is meant to succeed or to raise, from its name.

    Cases that must fail are named ``err...`` (``stable__err_every0``,
    ``err_bad_backend``). Stating the expectation is what stops a case passing
    vacuously: if a change made both engines of a pair raise the same new error,
    the comparison would still agree, but the outcome would no longer be what
    the case is for.
    """
    parts = name.replace("::", "__").split("__")
    return "error" if any(part.startswith("err") for part in parts) else "ok"


SCENARIO = {"n_cubicles": 3}
SYNTHETIC_TEMPLATE = "vidigi_synthetic_streamlit_like"
START_DATE = "2025-01-01"

# --------------------------------------------------------------------------- #
# Logs
# --------------------------------------------------------------------------- #


def clinic_log(seed: int, **kwargs) -> pd.DataFrame:
    """The event log of :func:`clinic_logger`, as a DataFrame."""
    return clinic_logger(seed, **kwargs).to_dataframe()


def clinic_logger(
    seed: int,
    *,
    run_number: int = 1,
    capacity: int = 3,
    mean_iat: float = 5.0,
    mean_service: float = 12.0,
    until: float = 300.0,
    review: bool = False,
    pathways: bool = False,
) -> EventLogger:
    """A SimPy clinic logged with ``EventLogger`` and ``VidigiStore``.

    Entities arrive, queue (``wait``), use one of ``capacity`` resources
    (``treat_start`` / ``treat_end``, with a ``resource_id``), optionally queue
    again (``review_wait``) and depart. Anyone still in the system at ``until``
    has no departure, as in a real truncated run. Every row carries ``priority``
    and ``age`` (for colouring and annotating by), and ``pathway`` when asked.
    """
    rng = random.Random(seed)
    env = simpy.Environment()
    logger = EventLogger(env=env, run_number=run_number)
    store = VidigiStore(env, num_resources=capacity, label="cubicle", logger=logger)

    def patient(pid):
        common = {"priority": rng.choice(PRIORITIES), "age": rng.randint(1, 95)}
        pathway = ("A" if rng.random() < 0.6 else "B") if pathways else None
        if pathways:
            common["pathway"] = pathway
        logger.log_arrival(entity_id=pid, **common)
        logger.log_queue(entity_id=pid, event="wait", **common)
        with store.request(
            entity_id=pid, start_event="treat_start", end_event="treat_end", **common
        ) as req:
            yield req
            yield env.timeout(rng.expovariate(1.0 / mean_service))
        if review and pathway != "B":
            logger.log_queue(entity_id=pid, event="review_wait", **common)
            yield env.timeout(rng.expovariate(2.0 / mean_service))
        logger.log_departure(entity_id=pid, **common)

    def arrivals():
        pid = 0
        while True:
            pid += 1
            env.process(patient(pid))
            yield env.timeout(rng.expovariate(1.0 / mean_iat))

    env.process(arrivals())
    env.run(until=until)
    return logger


def heavy_ties_log(seed: int = 7, n: int = 60) -> pd.DataFrame:
    """Integer times with many identical timestamps.

    Several entities arrive at the same time, and some start treatment at the
    very moment they join the queue, so an entity's latest event at a snapshot is
    decided by row order alone. Integer times also keep the ``time`` column
    int64, which a snapshot with nobody in it upcasts to float.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for entity in range(1, n + 1):
        arrive = int(rng.integers(0, 40))
        wait = int(rng.integers(0, 6))
        stay = int(rng.integers(5, 25))
        start, end = arrive + wait, arrive + wait + stay
        resource = 1 + entity % 4
        rows += [
            (arrive, entity, "arrival_departure", "arrival", np.nan),
            (arrive, entity, "queue", "wait", np.nan),
            (start, entity, "resource_use", "treat_start", resource),
            (end, entity, "resource_use_end", "treat_end", resource),
            (end, entity, "arrival_departure", "depart", np.nan),
        ]
    return pd.DataFrame(
        rows, columns=["time", "entity_id", "event_type", "event", "resource_id"]
    )


def handoff_log() -> pd.DataFrame:
    """Entities that leave pathway A and join pathway B at the same instant.

    Each entity has two arrival/departure rows (one per pathway). reshape cannot
    handle that today - an entity on two pathways makes it raise (see
    ``handoff__err_entity_on_two_pathways``) - so this is a pinned failure, not a
    working case: any replacement must fail identically rather than quietly
    succeed with an answer the original never gave.
    """
    rows = []
    for entity in range(1, 9):
        t0 = 3 * entity
        t1, t2 = t0 + 12, t0 + 21
        rows += [
            (t0, entity, "arrival_departure", "arrival", "A"),
            (t0, entity, "queue", "a_wait", "A"),
            (t1, entity, "arrival_departure", "depart", "A"),
            (t1, entity, "arrival_departure", "arrival", "B"),
            (t1, entity, "queue", "b_wait", "B"),
            (t2, entity, "arrival_departure", "depart", "B"),
        ]
    # Never leaves pathway A.
    rows += [
        (5, 9, "arrival_departure", "arrival", "A"),
        (5, 9, "queue", "a_wait", "A"),
    ]
    return pd.DataFrame(
        rows, columns=["time", "entity_id", "event_type", "event", "pathway"]
    )


def _shuffle_keep_index(df, seed=11):
    return df.sample(frac=1.0, random_state=seed)


def _shuffle_reset_index(df, seed=11):
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _round_times(df):
    out = df.copy()
    out["time"] = out["time"].round(0)
    return out


def _drop_departures(df, frac=0.25, seed=13):
    departs = df.index[df["event"] == "depart"]
    chosen = np.random.default_rng(seed).choice(
        departs, size=int(len(departs) * frac), replace=False
    )
    return df.drop(index=chosen)


def _string_ids(df):
    out = df.copy()
    out["entity_id"] = out["entity_id"].map(lambda entity: f"P{entity:04d}")
    return out


def _nan_events(df, seed=17):
    waits = df.index[df["event"] == "wait"]
    chosen = np.random.default_rng(seed).choice(
        waits, size=max(1, len(waits) // 20), replace=False
    )
    out = df.copy()
    out.loc[chosen, "event"] = np.nan
    return out


def _nan_resource_events(df, seed=19):
    """NaN ``event`` on resource-use rows. These are not dropped like NaN-event
    ``wait`` rows are: reshape keeps them, with a NaN rank, so they exercise the
    path where a row has no event to rank within."""
    uses = df.index[df["event_type"] == "resource_use"]
    chosen = np.random.default_rng(seed).choice(
        uses, size=max(1, len(uses) // 10), replace=False
    )
    out = df.copy()
    out.loc[chosen, "event"] = np.nan
    return out


def _nan_times(df, seed=23):
    chosen = np.random.default_rng(seed).choice(
        df.index, size=max(1, len(df) // 50), replace=False
    )
    out = df.copy()
    out.loc[chosen, "time"] = np.nan
    return out


def _depart_before_arrival(df, seed=29):
    """Swap the arrival and departure times of some entities, so they depart
    before they arrive."""
    out = df.copy()
    departed = out.loc[out["event"] == "depart", "entity_id"].unique()
    chosen = np.random.default_rng(seed).choice(
        departed, size=max(1, len(departed) // 10), replace=False
    )
    for entity in chosen:
        mine = out["entity_id"] == entity
        arrive = out.index[mine & (out["event"] == "arrival")]
        depart = out.index[mine & (out["event"] == "depart")]
        arrive_time, depart_time = out.loc[arrive, "time"], out.loc[depart, "time"]
        out.loc[arrive, "time"] = depart_time.to_numpy()
        out.loc[depart, "time"] = arrive_time.to_numpy()
    return out


def _tied_index(df, groups, seed=31):
    """Index labels drawn from only ``groups`` distinct values, so many rows share
    a label. Ranks are decided by label, with ties broken by row order, so this is
    what exercises the tie-break (a label-only or dense/min rank would differ)."""
    out = df.copy()
    out.index = np.random.default_rng(seed).integers(0, groups, len(out))
    return out


def _times_just_off_the_grid(df, grid=10, seed=37):
    """Times snapped to the snapshot grid, then nudged by a billionth either way.

    Real SimPy times land a rounding error either side of a snapshot time, and
    whether a row is "at or before" the snapshot then decides who is present.
    Anything that stores times at lower precision loses the nudge and disagrees.
    """
    out = df.copy()
    nudge = np.random.default_rng(seed).choice([-1e-9, 0.0, 1e-9], size=len(out))
    out["time"] = (out["time"] / grid).round() * grid + nudge
    return out


def _categorical_columns(df):
    out = df.copy()
    for column in ("entity_id", "event"):
        out[column] = out[column].astype("category")
    return out


def _with_additional_column(df):
    out = df.copy()
    out["additional"] = np.arange(len(out)) % 7
    return out


def _shift_times(df, by):
    out = df.copy()
    out["time"] = out["time"] + by
    return out


def _with_index(df, index):
    out = df.copy()
    out.index = index
    return out


def _index_duplicated(df):
    half = len(df) // 2
    return pd.concat([df.iloc[:half], df.iloc[half:].reset_index(drop=True)])


def _named_index(df):
    out = df.copy()
    out.index.name = "idx"
    return out


def _with_index_column(df):
    out = df.copy()
    # Values deliberately unlike the index labels: reshape's own "index" column is
    # displaced by this one, so anything that reads index *labels* instead of the
    # column called "index" would disagree.
    out["index"] = range(len(out), 0, -1)
    return out


def _renamed_columns(df):
    return df.rename(
        columns={
            "entity_id": "patient",
            "time": "clock",
            "event_type": "kind",
            "event": "step",
        }
    )


def _without_arrivals(df):
    return df[df["event_type"] != "arrival_departure"]


# Each builder takes no arguments and returns a fresh log.
LOG_BUILDERS = {
    "stable": lambda: clinic_log(1),
    "overloaded": lambda: clinic_log(2, capacity=2, mean_iat=3.0, mean_service=20.0),
    "review": lambda: clinic_log(
        3, capacity=2, mean_iat=4.0, mean_service=9.0, review=True
    ),
    "pathways": lambda: clinic_log(4, review=True, pathways=True),
    "heavy_ties": heavy_ties_log,
    "handoff": handoff_log,
    "stable_shuffled_keep_index": lambda: _shuffle_keep_index(clinic_log(1)),
    "overloaded_shuffled_keep_index": lambda: _shuffle_keep_index(_log("overloaded")),
    "overloaded_shuffled_reset": lambda: _shuffle_reset_index(_log("overloaded")),
    "heavy_ties_shuffled_keep_index": lambda: _shuffle_keep_index(heavy_ties_log()),
    "overloaded_ties": lambda: _round_times(_log("overloaded")),
    "stable_ties": lambda: _round_times(_log("stable")),
    "stable_missing_departs": lambda: _drop_departures(_log("stable")),
    "overloaded_missing_departs": lambda: _drop_departures(_log("overloaded")),
    "overloaded_string_ids": lambda: _string_ids(_log("overloaded")),
    "stable_nan_events": lambda: _nan_events(_log("stable")),
    "overloaded_nan_events": lambda: _nan_events(_log("overloaded")),
    "stable_late_start": lambda: _shift_times(_log("stable"), 95),
    # Entities that stay in the system with a treat_end as their latest event,
    # and more people in service than the cap, so the rule that exempts resource
    # rows from the cap decides what is kept.
    "crowded_missing_departs": lambda: _drop_departures(
        clinic_log(5, capacity=4, mean_iat=2.0, mean_service=15.0), frac=0.5
    ),
    "overloaded_index_tied": lambda: _tied_index(_log("overloaded"), 60),
    "overloaded_index_tied_shuffled": lambda: _shuffle_keep_index(
        _tied_index(_log("overloaded"), 60)
    ),
    "overloaded_ties_index_tied_shuffled": lambda: _shuffle_keep_index(
        _tied_index(_round_times(_log("overloaded")), 25)
    ),
    "heavy_ties_index_tied_shuffled": lambda: _shuffle_keep_index(
        _tied_index(heavy_ties_log(), 20)
    ),
    "overloaded_nan_resource_events": lambda: _nan_resource_events(_log("overloaded")),
    "overloaded_nan_times": lambda: _nan_times(_log("overloaded")),
    "overloaded_depart_before_arrival": lambda: _depart_before_arrival(
        _log("overloaded")
    ),
    "stable_late_arrivals_only": lambda: _shift_times(_log("stable"), 200),
    "overloaded_index_offset": lambda: _with_index(
        _log("overloaded"), range(1000, 1000 + len(_log("overloaded")))
    ),
    "overloaded_index_descending": lambda: _with_index(
        _log("overloaded"), range(len(_log("overloaded")), 0, -1)
    ),
    "overloaded_index_strings": lambda: _with_index(
        _log("overloaded"), [f"r{i:05d}" for i in range(len(_log("overloaded")))]
    ),
    "overloaded_index_duplicated": lambda: _index_duplicated(_log("overloaded")),
    # Index kinds. Labels are only ever ranked, so what matters is how the
    # engine orders them, and what it does with ones that have no order.
    "overloaded_index_floats": lambda: _with_index(
        _log("overloaded"), np.arange(len(_log("overloaded"))) * 0.5 - 40.0
    ),
    "overloaded_index_negative": lambda: _with_index(
        _log("overloaded"), range(-len(_log("overloaded")), 0)
    ),
    "overloaded_index_datetimes": lambda: _with_index(
        _log("overloaded"),
        pd.date_range("2024-01-01", periods=len(_log("overloaded")), freq="min"),
    ),
    "overloaded_index_nan_labels": lambda: _with_index(
        _log("overloaded"),
        [np.nan if i % 7 == 0 else float(i) for i in range(len(_log("overloaded")))],
    ),
    "overloaded_index_nullable_int": lambda: _with_index(
        _log("overloaded"),
        pd.array(range(len(_log("overloaded"))), dtype="Int64"),
    ),
    "overloaded_index_categorical": lambda: _with_index(
        _log("overloaded"),
        pd.CategoricalIndex(range(len(_log("overloaded")))),
    ),
    "overloaded_index_mixed": lambda: _with_index(
        _log("overloaded"),
        [i if i % 2 else f"r{i}" for i in range(len(_log("overloaded")))],
    ),
    "overloaded_categorical_columns": lambda: _categorical_columns(_log("overloaded")),
    "overloaded_times_off_the_grid": lambda: _times_just_off_the_grid(
        _log("overloaded")
    ),
    "overloaded_additional_column": lambda: _with_additional_column(_log("overloaded")),
    "stable_named_index": lambda: _named_index(_log("stable")),
    "stable_index_column": lambda: _with_index_column(_log("stable")),
    "review_renamed_columns": lambda: _renamed_columns(_log("review")),
    "stable_no_arrivals": lambda: _without_arrivals(_log("stable")),
}


@functools.cache
def _cached_log(name: str) -> pd.DataFrame:
    return LOG_BUILDERS[name]()


def _log(name: str) -> pd.DataFrame:
    return _cached_log(name).copy()


def get_log(name: str) -> pd.DataFrame:
    """A fresh copy of the named log, safe to mutate."""
    return _log(name)


# --------------------------------------------------------------------------- #
# Stage 1: reshape_for_animations
# --------------------------------------------------------------------------- #

RENAMED = dict(
    entity_col_name="patient",
    time_col_name="clock",
    event_type_col_name="kind",
    event_col_name="step",
)


@dataclass(frozen=True)
class ReshapeCase:
    name: str
    log: str
    kwargs: dict = field(default_factory=dict)

    @property
    def expect(self) -> str:
        return _expected_kind(self.name)


def _build_reshape_cases() -> list[ReshapeCase]:
    cases: list[ReshapeCase] = []

    def add(log, variant, **kwargs):
        merged = {"every_x_time_units": 10, "limit_duration": 300, **kwargs}
        cases.append(ReshapeCase(f"{log}__{variant}", log, merged))

    # Ordinary logs, across the arguments that change which snapshots exist.
    add("stable", "default")
    add("stable", "every7_limit250", every_x_time_units=7, limit_duration=250)
    add("stable", "every1_limit100", every_x_time_units=1, limit_duration=100)
    # cap1, not a looser cap: the stable clinic never has more than 3 waiting, so a
    # cap of 3 hides nobody and would test no capping at all.
    add("stable", "cap1", step_snapshot_max=1)
    add("stable", "warm100", warm_up=100)
    add(
        "stable",
        "warm103_every7_anchored",
        warm_up=103,
        every_x_time_units=7,
        limit_duration=250,
    )
    add(
        "stable",
        "warm103_every7_run_start",
        warm_up=103,
        every_x_time_units=7,
        limit_duration=250,
        snapshot_alignment="run_start",
    )
    add("stable", "limit_none", limit_duration=None)
    add("stable", "single_frame", limit_duration=0)
    add("overloaded", "default")
    add("overloaded", "cap5", step_snapshot_max=5)
    add(
        "overloaded",
        "cap5_every7_limit250",
        step_snapshot_max=5,
        every_x_time_units=7,
        limit_duration=250,
    )
    add(
        "overloaded",
        "cap5_every1_limit120",
        step_snapshot_max=5,
        every_x_time_units=1,
        limit_duration=120,
    )
    add(
        "overloaded",
        "cap5_overrides",
        step_snapshot_max=5,
        step_snapshot_max_overrides={"wait": 2},
    )
    add("overloaded", "cap1", step_snapshot_max=1)
    # Resource rows are exempt from the cap. This log has more people in service
    # than the cap, and (with half the departures missing) entities whose latest
    # event is a treat_end, so dropping either exemption changes the output.
    add("crowded_missing_departs", "cap1", step_snapshot_max=1)
    add("crowded_missing_departs", "cap2", step_snapshot_max=2)
    add("review", "default")
    add(
        "review",
        "cap6_overrides",
        step_snapshot_max=6,
        step_snapshot_max_overrides={"wait": 2, "review_wait": 4},
    )
    add("review", "every5_cap4", every_x_time_units=5, step_snapshot_max=4)
    add("pathways", "pathway_col", pathway_col_name="pathway")
    add("pathways", "pathway_col_cap5", pathway_col_name="pathway", step_snapshot_max=5)

    # Row order and index labels - ranks are decided by the index label, not time.
    add("stable_shuffled_keep_index", "default")
    add("overloaded_shuffled_keep_index", "cap5", step_snapshot_max=5)
    add("overloaded_shuffled_reset", "cap5", step_snapshot_max=5)
    add("overloaded_index_offset", "cap5", step_snapshot_max=5)
    add("overloaded_index_descending", "cap5", step_snapshot_max=5)
    add("overloaded_index_strings", "cap5", step_snapshot_max=5)
    add("overloaded_index_duplicated", "cap5", step_snapshot_max=5)
    add("overloaded_index_floats", "cap5", step_snapshot_max=5)
    add("overloaded_index_negative", "cap5", step_snapshot_max=5)
    add("overloaded_index_datetimes", "cap5", step_snapshot_max=5)
    # Missing labels are never ranked, so those rows are dropped (unless they are
    # resource rows, which are exempt from the cap).
    add("overloaded_index_nan_labels", "cap5", step_snapshot_max=5)
    add("overloaded_index_nullable_int", "cap5", step_snapshot_max=5)
    # Labels with no order cannot be ranked.
    add("overloaded_index_categorical", "err_cap5", step_snapshot_max=5)
    add("overloaded_index_mixed", "err_cap5", step_snapshot_max=5)
    # Many rows sharing one label: rank(method="first") then breaks ties by row
    # order, which "min", "dense" or an unstable sort would not reproduce.
    add("overloaded_index_tied", "cap5", step_snapshot_max=5)
    add("overloaded_index_tied_shuffled", "cap5", step_snapshot_max=5)
    add("overloaded_ties_index_tied_shuffled", "cap5", step_snapshot_max=5)
    add(
        "heavy_ties_index_tied_shuffled",
        "cap2_every5",
        every_x_time_units=5,
        limit_duration=60,
        step_snapshot_max=2,
    )

    # Awkward data.
    add("overloaded_ties", "cap5", step_snapshot_max=5)
    add("stable_ties", "default")
    add("stable_missing_departs", "default")
    add("overloaded_missing_departs", "cap5", step_snapshot_max=5)
    add("overloaded_string_ids", "cap5", step_snapshot_max=5)
    add("stable_nan_events", "default")
    add("overloaded_nan_events", "cap5", step_snapshot_max=5)
    add("stable_late_start", "default")
    add("overloaded_nan_resource_events", "cap5", step_snapshot_max=5)
    add("overloaded_nan_times", "cap5", step_snapshot_max=5)
    add("overloaded_depart_before_arrival", "cap5", step_snapshot_max=5)
    add(
        "heavy_ties",
        "cap1_every1",
        every_x_time_units=1,
        limit_duration=60,
        step_snapshot_max=1,
    )
    add(
        "heavy_ties",
        "cap4_every5",
        every_x_time_units=5,
        limit_duration=60,
        step_snapshot_max=4,
    )
    add(
        "heavy_ties",
        "cap4_every1",
        every_x_time_units=1,
        limit_duration=60,
        step_snapshot_max=4,
    )
    add(
        "heavy_ties_shuffled_keep_index",
        "cap4_every5",
        every_x_time_units=5,
        limit_duration=60,
        step_snapshot_max=4,
    )
    add("review_renamed_columns", "renamed", **RENAMED)
    add("overloaded_categorical_columns", "cap5", step_snapshot_max=5)
    add("overloaded_additional_column", "cap5", step_snapshot_max=5)
    # Times a rounding error either side of the snapshot times.
    add("overloaded_times_off_the_grid", "cap5", step_snapshot_max=5)
    add(
        "overloaded_times_off_the_grid",
        "cap5_every7",
        step_snapshot_max=5,
        every_x_time_units=7,
        limit_duration=250,
    )
    # A cap of zero keeps only the "+ N more" row.
    add("overloaded", "cap0", step_snapshot_max=0)
    add(
        "overloaded",
        "cap5_override0",
        step_snapshot_max=5,
        step_snapshot_max_overrides={"wait": 0},
    )

    # Inputs that must fail, and fail the same way.
    add(
        "handoff",
        "err_entity_on_two_pathways",
        every_x_time_units=5,
        limit_duration=60,
        pathway_col_name="pathway",
    )
    add(
        "handoff",
        "err_two_arrivals_without_pathway_col",
        every_x_time_units=5,
        limit_duration=60,
    )
    add("stable", "err_every0", every_x_time_units=0)
    add("stable", "err_warm_after_limit", warm_up=400)
    add("stable", "err_negative_warm", warm_up=-5)
    add("stable", "err_bad_alignment", snapshot_alignment="sideways")
    # Not an error: an override for an event that never occurs only warns.
    add(
        "stable",
        "unknown_override_event_warns",
        step_snapshot_max_overrides={"nope": 3},
    )
    add("stable_no_arrivals", "err_no_arrivals")
    add("stable_late_arrivals_only", "err_nobody_in_window", limit_duration=30)
    add("stable_named_index", "err_named_index")
    add("stable_index_column", "index_column_shadows_index")
    return cases


RESHAPE_CASES = _build_reshape_cases()
RESHAPE_BY_NAME = {case.name: case for case in RESHAPE_CASES}


def run_reshape(log: pd.DataFrame, kwargs: dict, engine_kwargs: dict | None = None):
    """Outcome of ``reshape_for_animations`` on a copy of ``log``."""
    return call(
        reshape_for_animations, log.copy(), **{**kwargs, **(engine_kwargs or {})}
    )


@functools.cache
def _reshape_outcome(case_name: str, engine_items: tuple):
    case = RESHAPE_BY_NAME[case_name]
    return run_reshape(get_log(case.log), case.kwargs, dict(engine_items))


def reshape_outcome(case_name: str, engine_kwargs: dict | None = None):
    """``run_reshape`` for a named case, computed once per process and cached.

    Running the whole reshape corpus through the pandas engine takes tens of
    seconds, and every parity test needs it as its reference, so tests share one
    run per engine setting instead of repeating it. The result is shared: treat
    it as read-only.
    """
    return _reshape_outcome(case_name, tuple(sorted((engine_kwargs or {}).items())))


@contextlib.contextmanager
def reshape_chunk_pairs(pairs: int):
    """Make the numpy reshape engine work through ``pairs`` (entity, snapshot)
    pairs at a time.

    The engine processes the snapshot grid in chunks to bound memory (important
    in Pyodide). With the real chunk size - a hundred thousand pairs - none of
    the corpus is large enough to need more than one chunk, so the chunk
    boundaries would never be exercised. Running the corpus with this set to 1, 3 or 17
    forces many chunks, and the output must not change.

    Patches ``vidigi.prep._RESHAPE_CHUNK_PAIRS`` and raises ``AttributeError`` if
    that does not exist, rather than quietly testing nothing.
    """
    import vidigi.prep as prep

    previous = prep._RESHAPE_CHUNK_PAIRS
    prep._RESHAPE_CHUNK_PAIRS = pairs
    try:
        yield
    finally:
        prep._RESHAPE_CHUNK_PAIRS = previous


# --------------------------------------------------------------------------- #
# Event positions
# --------------------------------------------------------------------------- #


def positions(key: str) -> pd.DataFrame:
    """The ``event_position_df`` for a family of logs."""
    arrival = EventPosition(event="arrival", x=50, y=300, label="Arrival")
    depart = EventPosition(event="depart", x=600, y=70, label="Exit")
    treat = dict(event="treat_start", label="Being treated", resource="n_cubicles")

    if key == "clinic":
        rows = [
            arrival,
            EventPosition(event="wait", x=300, y=250, label="Waiting"),
            EventPosition(x=300, y=150, **treat),
            depart,
        ]
    elif key == "clinic_flip":
        rows = [
            arrival,
            EventPosition(event="wait", x=300, y=250, label="Waiting", flip_icons=True),
            EventPosition(x=300, y=150, flip_icons=True, direction="right", **treat),
            depart,
        ]
    elif key == "review":
        rows = [
            arrival,
            EventPosition(event="wait", x=300, y=250, label="Waiting"),
            EventPosition(x=300, y=150, **treat),
            EventPosition(event="review_wait", x=450, y=200, label="Awaiting review"),
            depart,
        ]
    elif key == "heavy":
        rows = [
            arrival,
            EventPosition(event="wait", x=250, y=250, label="Waiting"),
            EventPosition(event="treat_start", x=250, y=150, label="Being treated"),
            EventPosition(event="depart", x=500, y=70, label="Exit"),
        ]
    else:
        raise KeyError(key)
    return create_event_position_df(rows)


# --------------------------------------------------------------------------- #
# Stage 2: generate_animation_df
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PositionedCase:
    name: str
    reshape: str  # name of the ReshapeCase whose output this takes
    positions: str
    kwargs: dict = field(default_factory=dict)

    @property
    def expect(self) -> str:
        return _expected_kind(self.name)


def _build_positioned_cases() -> list[PositionedCase]:
    cases: list[PositionedCase] = []

    def add(reshape, variant, pos="clinic", **kwargs):
        cases.append(PositionedCase(f"{reshape}::{variant}", reshape, pos, kwargs))

    add("stable__default", "plain")
    add("stable__default", "wrapped", wrap_queues_at=4, wrap_resources_at=2)
    add("stable__default", "right", queue_direction="right")
    add("stable__default", "icon_list", custom_entity_icon_list=["A", "B", "C"])
    add("stable__default", "fun_emojis", include_fun_emojis=True)
    add("stable__cap1", "plain", step_snapshot_max=1)
    add("stable__cap1", "gauges", step_snapshot_max=1, step_snapshot_limit_gauges=True)
    add(
        "stable__cap1",
        "gauges_override",
        step_snapshot_max=1,
        step_snapshot_limit_gauges=True,
        gauge_max_override=20,
        gauge_segments=5,
    )
    add("overloaded__cap5", "plain", step_snapshot_max=5)
    add(
        "overloaded__cap5",
        "gauges",
        step_snapshot_max=5,
        step_snapshot_limit_gauges=True,
    )
    add(
        "overloaded__cap5",
        "reveal",
        step_snapshot_max=5,
        step_snapshot_reveal_pop_in=True,
    )
    add(
        "overloaded__cap5",
        "reveal_no_spawn",
        step_snapshot_max=5,
        step_snapshot_reveal_pop_in=True,
        spawn_in_from_arrival=False,
    )
    add("overloaded__cap5", "wrapped3", step_snapshot_max=5, wrap_queues_at=3)
    add("overloaded__cap5", "flip", pos="clinic_flip", step_snapshot_max=5)
    add(
        "overloaded__cap5_overrides",
        "plain",
        step_snapshot_max=5,
        step_snapshot_max_overrides={"wait": 2},
    )
    add("review__default", "plain", pos="review")
    add("review__default", "right", pos="review", queue_direction="right")
    add(
        "review__cap6_overrides",
        "plain",
        pos="review",
        step_snapshot_max=6,
        step_snapshot_max_overrides={"wait": 2, "review_wait": 4},
    )
    # Not the shuffled-with-original-labels logs: their reshape output is
    # identical to the unshuffled one's, so these would repeat existing cases.
    for source in (
        "overloaded_shuffled_reset__cap5",
        "overloaded_index_offset__cap5",
        "overloaded_index_descending__cap5",
        "overloaded_index_strings__cap5",
        "overloaded_index_duplicated__cap5",
        "overloaded_ties__cap5",
        "overloaded_missing_departs__cap5",
        "overloaded_string_ids__cap5",
        "overloaded_nan_events__cap5",
        "overloaded_index_tied_shuffled__cap5",
        "overloaded_nan_resource_events__cap5",
        "overloaded_nan_times__cap5",
        "overloaded_depart_before_arrival__cap5",
    ):
        add(source, "plain", step_snapshot_max=5)
    add("crowded_missing_departs__cap1", "plain", step_snapshot_max=1)
    add(
        "crowded_missing_departs__cap1",
        "gauges",
        step_snapshot_max=1,
        step_snapshot_limit_gauges=True,
    )
    add("stable_ties__default", "plain")
    add("stable_missing_departs__default", "plain")
    add("stable_nan_events__default", "plain")
    add("stable_late_start__default", "plain")
    add("stable__warm100", "plain")
    add("stable__single_frame", "plain")
    add("heavy_ties__cap4_every5", "plain", pos="heavy", step_snapshot_max=4)
    add("heavy_ties__cap4_every1", "plain", pos="heavy", step_snapshot_max=4)
    add("heavy_ties__cap1_every1", "plain", pos="heavy", step_snapshot_max=1)
    return cases


POSITIONED_CASES = _build_positioned_cases()
POSITIONED_BY_NAME = {case.name: case for case in POSITIONED_CASES}


def run_positioned(full_entity_df: pd.DataFrame, case: PositionedCase):
    """Outcome of ``generate_animation_df`` on a copy of a reshaped frame."""
    return call(
        generate_animation_df,
        full_entity_df.copy(),
        positions(case.positions),
        **case.kwargs,
    )


# --------------------------------------------------------------------------- #
# Stage 3: generate_animation
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FigureCase:
    name: str
    frame: str  # name of the PositionedCase whose output this takes
    kwargs: dict = field(default_factory=dict)
    scenario: bool = True
    template: str | None = None
    min_plotly: str | None = None
    needs_streamlit: bool = False
    px_template: str | None = None
    # A key of FRAME_TRANSFORMS: reshapes the positioned frame before it is drawn.
    transform: str | None = None

    @property
    def expect(self) -> str:
        return _expected_kind(self.name)


def _empty_frame(df):
    return df.iloc[0:0]


def _empty_frame_without_additional(df):
    return df.iloc[0:0].drop(columns=["additional"], errors="ignore")


def _shuffled_duplicated_index(df, seed=41):
    """Rows in a different order under an index that repeats labels, so any step
    that lines a result up by position rather than by label shows up."""
    out = df.sample(frac=1, random_state=seed)
    out.index = np.arange(len(out)) % 7
    return out


def _without_rank_or_queue_rows(df):
    """A hand-built frame: no ``rank`` column and nobody queuing. The per-row hover
    code only reads ``rank`` on a queue row, so this frame works there."""
    return df.drop(columns=["rank"])[df["event_type"] != "queue"]


def _additional_as_string(df):
    return df.assign(additional=df["additional"].astype("string"))


def _duplicated_rank_column(df):
    return pd.concat([df, df[["rank"]]], axis=1)


def _string_dtype_entity_ids(df):
    return df.assign(entity_id=df["entity_id"].astype("string"))


def _categorical_event(df):
    return df.assign(event=df["event"].astype("category"))


def _object_x_with_missing(df):
    x = df["x_final"].astype(object)
    x.iloc[::9] = None
    return df.assign(x_final=x)


def _boolean_age(df):
    return df.assign(age=df["age"] > 40)


FRAME_TRANSFORMS = {
    "string_dtype_entity_ids": _string_dtype_entity_ids,
    "categorical_event": _categorical_event,
    "object_x_with_missing": _object_x_with_missing,
    "boolean_age": _boolean_age,
    "empty": _empty_frame,
    "empty_without_additional": _empty_frame_without_additional,
    "shuffled_duplicated_index": _shuffled_duplicated_index,
    "without_rank_or_queue_rows": _without_rank_or_queue_rows,
    "additional_as_string": _additional_as_string,
    "duplicated_rank_column": _duplicated_rank_column,
}


def _build_figure_cases() -> list[FigureCase]:
    cases: list[FigureCase] = []

    def add(
        name,
        frame,
        scenario=True,
        template=None,
        min_plotly=None,
        needs_streamlit=False,
        px_template=None,
        transform=None,
        **kwargs,
    ):
        cases.append(
            FigureCase(
                name,
                frame,
                kwargs,
                scenario,
                template,
                min_plotly,
                needs_streamlit,
                px_template,
                transform,
            )
        )

    a = "stable__default::plain"
    overflow = "overloaded__cap5::plain"
    gauges = "overloaded__cap5::gauges"
    reveal = "overloaded__cap5::reveal"
    review = "review__default::plain"

    # The base figures: one per kind of frame content.
    add("default", a)
    add("default_no_scenario", a, scenario=False)
    add("overflow_text", overflow)
    add("overflow_gauges", gauges)
    add("reveal_phantoms", reveal)
    add("reveal_no_spawn", "overloaded__cap5::reveal_no_spawn")
    add("review_two_queues", review)
    add("overrides", "overloaded__cap5_overrides::plain")
    add("single_frame", "stable__single_frame::plain")
    add("late_start_empty_frames", "stable_late_start__default::plain")
    add("warm_up_window", "stable__warm100::plain")
    add("flip_per_event", "overloaded__cap5::flip")
    add("flip_all", overflow, flip_entity_icons=True)
    add("integer_times_with_ties", "heavy_ties__cap4_every5::plain", scenario=False)
    add("string_ids", "overloaded_string_ids__cap5::plain")
    add("nan_events", "overloaded_nan_events__cap5::plain")
    add("wrapped_queues", "overloaded__cap5::wrapped3")

    # Hover.
    add("hover_off", a, hover_text_entity=None)
    add("hover_off_overflow", overflow, hover_text_entity=None)
    add(
        "hover_custom_template",
        a,
        hover_text_entity="Entity %{customdata[0]} at %{customdata[2]}",
    )
    add(
        "hover_custom_data",
        a,
        hover_text_entity="%{customdata[0]} / %{customdata[1]}",
        custom_hover_data=["priority", "age"],
    )
    add(
        "hover_custom_data_overflow",
        overflow,
        hover_text_entity="%{customdata[0]} / %{customdata[1]}",
        custom_hover_data=["priority", "age"],
    )
    add("hover_unit_hours", a, simulation_time_unit="hours")

    # Colour groups, fonts and annotations.
    colours = {"urgent": "red", "routine": "blue"}
    add("colour_by", a, entity_colour_by="priority")
    add("colour_full_map", a, entity_colour_by="priority", entity_colour_map=colours)
    add(
        "colour_partial_map",
        a,
        entity_colour_by="priority",
        entity_colour_map={"urgent": "red"},
    )
    add("colour_no_legend", a, entity_colour_by="priority", show_entity_legend=False)
    add("colour_overflow", overflow, entity_colour_by="priority")
    add(
        "colour_late_categories",
        "stable_late_start__default::plain",
        entity_colour_by="priority",
    )
    add("colour_reveal", reveal, entity_colour_by="priority")
    add("colour_hover_off", a, entity_colour_by="priority", hover_text_entity=None)
    add("colour_by_resource_id", a, entity_colour_by="resource_id")
    add("font_raw_family", a, entity_icon_font="Arial")
    add("font_raw_family_overflow", overflow, entity_icon_font="Arial")
    add(
        "font_and_colour",
        overflow,
        entity_icon_font="Arial",
        entity_colour_by="priority",
        entity_colour_map=colours,
    )
    add("font_preset", a, entity_icon_font="font-awesome", min_plotly="5.23.0")
    add("resource_font", a, resource_icon_font="Arial", custom_resource_icon="X")
    add("annotation", a, entity_annotation_by="age")
    add("annotation_overflow", overflow, entity_annotation_by="age")
    add("annotation_reveal", reveal, entity_annotation_by="age")
    add(
        "annotation_font_and_colour",
        a,
        entity_annotation_by="age",
        entity_colour_by="priority",
        entity_icon_font="Arial",
    )
    add("annotation_hover_off", a, entity_annotation_by="age", hover_text_entity=None)
    add(
        "annotation_late_start",
        "stable_late_start__default::plain",
        entity_annotation_by="age",
    )

    # Controls, layout and templates.
    add("no_play_button", a, include_play_button=False)
    add("no_stage_labels", a, display_stage_labels=False)
    add("frame_timing", a, frame_duration=100, frame_transition_duration=50)
    add(
        "sizes",
        a,
        entity_icon_size=30,
        text_size=18,
        resource_icon_size=20,
        plotly_height=500,
        plotly_width=900,
    )
    add("axis_overrides", a, override_x_max=800, override_y_max=400)
    add("background_colours", a, plot_bgcolor="#eeeeee", paper_bgcolor="#dddddd")
    add("resource_icon", a, custom_resource_icon="o", resource_opacity=0.5)
    add("wrapped_resources", a, wrap_resources_at=2)
    add("queue_direction_right", a, queue_direction="right")
    add("setup_mode", a, setup_mode=True)
    add("template_dark", a, template="plotly_dark")
    add("template_seaborn_colour", a, template="seaborn", entity_colour_by="priority")
    # A composite template, and "none" (no template at all).
    add("template_composite", a, template="plotly_white+presentation")
    add("template_none", a, template="none", entity_colour_by="priority")
    # The template plotly express itself would use is px.defaults.template, which
    # can differ from the process-wide default; an implementation that reads only
    # pio.templates.default would miss it.
    add("px_default_template_dark", a, px_template="plotly_dark")
    add(
        "px_default_template_colour",
        a,
        template="plotly_white",
        px_template="seaborn",
        entity_colour_by="priority",
    )
    # Stands in for the Streamlit template in environments without streamlit (CI
    # has none): a non-default template, registered under another name, with a
    # colorway of its own and a font and background that differ from the default.
    add("template_synthetic", a, template=SYNTHETIC_TEMPLATE)
    add(
        "template_synthetic_colour",
        overflow,
        template=SYNTHETIC_TEMPLATE,
        entity_colour_by="priority",
        entity_icon_font="Arial",
    )
    # What a Streamlit or stlite app gets: importing streamlit registers this
    # template and makes it the process-wide default, so it must be read when the
    # figure is built, not captured earlier.
    add("template_streamlit", a, template="streamlit", needs_streamlit=True)
    add(
        "template_streamlit_colour",
        overflow,
        template="streamlit",
        needs_streamlit=True,
        entity_colour_by="priority",
        entity_icon_font="Arial",
    )

    # Time labels.
    for units in (
        "dhms",
        "dhms_ampm",
        "dhm",
        "dhm_ampm",
        "dh",
        "dh_ampm",
        "d",
        "m",
        "y",
        "day_clock",
        "day_clock_ampm",
        "simulation_day_clock",
        "simulation_day_clock_ampm",
        "%d/%m %H:%M",
    ):
        add(f"time_{units}", a, time_display_units=units, start_date=START_DATE)
    add("time_day_clock_no_start_date", a, time_display_units="day_clock")

    # Overflow rows repeat one snapshot label many times and carry the "N/A" hover
    # columns, so these run the time-label and hover code on its busiest input.
    for units in ("day_clock", "dhm", "d"):
        add(
            f"time_{units}_overflow",
            overflow,
            time_display_units=units,
            start_date=START_DATE,
        )
    add(
        "time_day_clock_hover_off",
        a,
        hover_text_entity=None,
        time_display_units="day_clock",
        start_date=START_DATE,
    )
    add(
        "time_day_clock_gauges",
        gauges,
        time_display_units="day_clock",
        start_date=START_DATE,
    )

    # Frames with nothing to show, and with an index that is out of order and
    # repeats - the shapes a per-row implementation could mishandle.
    for suffix, units in (("", None), ("_dhm", "dhm"), ("_day_clock", "day_clock")):
        extra = (
            {}
            if units is None
            else {"time_display_units": units, "start_date": START_DATE}
        )
        add(f"empty_frame{suffix}", overflow, transform="empty", **extra)
        add(
            f"empty_frame_no_additional{suffix}",
            a,
            transform="empty_without_additional",
            **extra,
        )
    add(
        "shuffled_duplicated_index",
        overflow,
        transform="shuffled_duplicated_index",
    )
    add(
        "shuffled_duplicated_index_day_clock",
        overflow,
        transform="shuffled_duplicated_index",
        time_display_units="day_clock",
        start_date=START_DATE,
    )
    # Hand-built frames that a pipeline frame never looks like.
    add("no_rank_no_queue_rows", overflow, transform="without_rank_or_queue_rows")
    add(
        "no_rank_no_queue_rows_no_overflow",
        a,
        transform="without_rank_or_queue_rows",
    )
    # These two fail, with opaque messages, in 2.1.0 and in either row engine; the
    # engines must fail the same way. Pinned existing behaviour, not a verified ideal.
    add("err_additional_as_string", overflow, transform="additional_as_string")
    add("err_duplicated_rank_column", overflow, transform="duplicated_rank_column")
    add(
        "shuffled_duplicated_index_no_overflow",
        a,
        transform="shuffled_duplicated_index",
        time_display_units="dhm",
        start_date=START_DATE,
    )
    add(
        "time_dhm_with_start_time",
        a,
        time_display_units="dhm",
        start_date="2025-03-10",
        start_time="08:30:00",
    )
    add(
        "time_day_clock_with_start_time",
        a,
        time_display_units="day_clock",
        start_date="2025-03-10",
        start_time="22:30:00",
    )
    add(
        "time_seconds_dhms",
        a,
        simulation_time_unit="seconds",
        time_display_units="dhms",
        start_date=START_DATE,
    )
    add(
        "time_hours_dh",
        a,
        simulation_time_unit="hours",
        time_display_units="dh",
        start_date=START_DATE,
    )
    add(
        "time_days_d",
        a,
        simulation_time_unit="days",
        time_display_units="d",
        start_date=START_DATE,
    )
    add(
        "time_weeks_d",
        a,
        simulation_time_unit="weeks",
        time_display_units="d",
        start_date=START_DATE,
    )
    add(
        "time_months_m",
        a,
        simulation_time_unit="months",
        time_display_units="m",
        start_date=START_DATE,
    )
    add(
        "time_years_y",
        "heavy_ties__cap4_every5::plain",
        scenario=False,
        simulation_time_unit="years",
        time_display_units="y",
        start_date=START_DATE,
    )
    add(
        "time_colour_overflow",
        overflow,
        time_display_units="dhm",
        start_date=START_DATE,
        entity_colour_by="priority",
    )

    # What `figure_engine` builds from: a label that repeats (so one frame draws
    # rows from different times, away from each other in the frame), a figure with
    # a single frame, and the optional traces together.
    add("time_minute_of_hour", a, time_display_units="%M", start_date=START_DATE)
    add(
        "time_minute_of_hour_colour",
        overflow,
        time_display_units="%M",
        start_date=START_DATE,
        entity_colour_by="priority",
    )
    single = "stable__single_frame::plain"
    add("colour_single_frame", single, entity_colour_by="priority")
    add("annotation_single_frame", single, entity_annotation_by="age")
    add(
        "annotation_colour_overflow_hover_off",
        overflow,
        entity_colour_by="priority",
        entity_annotation_by="age",
        entity_icon_font="Arial",
        hover_text_entity=None,
    )
    # Plotly Express rejects a repeated custom_data column; the faster build must
    # not quietly accept it instead.
    add(
        "err_hover_custom_data_duplicated",
        a,
        hover_text_entity="%{customdata[0]} / %{customdata[1]}",
        custom_hover_data=["priority", "priority"],
    )
    add("hover_custom_data_empty", a, hover_text_entity="Entity", custom_hover_data=[])

    # Columns of unusual dtype, which Plotly converts to arrays one way or another.
    add("dtype_string_entity_ids", a, transform="string_dtype_entity_ids")
    add("dtype_categorical_event", a, transform="categorical_event")
    add("dtype_object_x_with_missing", a, transform="object_x_with_missing")
    add(
        "dtype_boolean_annotation",
        a,
        transform="boolean_age",
        entity_annotation_by="age",
        entity_colour_by="priority",
    )

    # The experimental go backend, which must be unaffected by any engine option.
    # It only accepts entity IDs that are floats - which they are whenever some
    # snapshot has nobody in it, as in the late-start frame.
    late = "stable_late_start__default::plain"
    add("backend_go", late, backend="go")
    add("backend_go_hover_off", late, backend="go", hover_text_entity=None)
    add("backend_px_uppercase", a, backend="PX")

    # Inputs that must fail, and fail the same way.
    # 300 years in nanoseconds overflows a pandas timedelta.
    add(
        "err_years_overflow_timedelta",
        a,
        simulation_time_unit="years",
        time_display_units="y",
        start_date=START_DATE,
    )
    # The experimental go backend rejects integer, and string, entity IDs; pinned
    # existing failures (float IDs work, above).
    add("err_backend_go_integer_entity_ids", a, backend="go")
    add(
        "err_backend_go_string_entity_ids",
        "overloaded_string_ids__cap5::plain",
        backend="go",
    )
    add("err_bad_backend", a, backend="nonsense")
    add("err_colour_column_missing", a, entity_colour_by="nope")
    add("err_annotation_column_missing", a, entity_annotation_by="nope")
    add("err_bad_time_format", a, time_display_units="%Q%Q", start_date=START_DATE)
    add("err_custom_data_with_default_hover", a, custom_hover_data=["priority"])
    add(
        "err_bad_time_unit",
        a,
        simulation_time_unit="fortnights",
        time_display_units="d",
        start_date=START_DATE,
    )
    return cases


FIGURE_CASES = _build_figure_cases()
FIGURE_BY_NAME = {case.name: case for case in FIGURE_CASES}


def streamlit_installed() -> bool:
    try:
        import streamlit  # noqa: F401
    except ImportError:
        return False
    return True


def _register_synthetic_template() -> None:
    if SYNTHETIC_TEMPLATE not in pio.templates:
        template = go.layout.Template()
        template.layout.colorway = ["#0068c9", "#83c9ff", "#ff2b2b", "#ffabab"]
        template.layout.font = {"family": "Source Sans Pro, sans-serif", "size": 14}
        template.layout.paper_bgcolor = "#fafafa"
        template.layout.plot_bgcolor = "#f0f2f6"
        pio.templates[SYNTHETIC_TEMPLATE] = template


@contextlib.contextmanager
def plotly_template(name: str | None = None, px_template: str | None = None):
    """Build figures under a fixed plotly template, whatever else has happened.

    Importing streamlit registers a "streamlit" template and makes it the
    process-wide default. vidigi imports streamlit lazily (to inject CSS), so
    without this the first flipped-icon or icon-font figure would silently change
    the template of every figure built after it - and results would depend on
    whether streamlit is installed and on the order cases run in. Importing it
    here first, then setting the default explicitly, removes both.

    ``px_template`` sets ``px.defaults.template``, which plotly express prefers
    over the process-wide default; both are restored afterwards.
    """
    import plotly.express as px

    previous = pio.templates.default
    previous_px = px.defaults.template
    streamlit_installed()
    _register_synthetic_template()
    pio.templates.default = name or "plotly"
    px.defaults.template = px_template
    try:
        yield
    finally:
        pio.templates.default = previous
        px.defaults.template = previous_px


def plotly_at_least(minimum: str | None) -> bool:
    if minimum is None:
        return True
    import plotly
    from packaging.version import Version

    return Version(plotly.__version__) >= Version(minimum)


def case_available(case: FigureCase) -> bool:
    """Whether this environment can run a figure case (plotly/streamlit versions)."""
    return plotly_at_least(case.min_plotly) and (
        not case.needs_streamlit or streamlit_installed()
    )


def as_figure_outcome(outcome: dict) -> dict:
    """Replace a returned figure with its normalised content, for comparing."""
    if outcome["kind"] == "ok" and isinstance(outcome["value"], go.Figure):
        return {**outcome, "value": normalise_figure(outcome["value"])}
    return outcome


def run_figure(
    positioned: pd.DataFrame,
    case: FigureCase,
    positioned_case: PositionedCase,
    engine_kwargs: dict | None = None,
):
    """Outcome of ``generate_animation``, with the figure normalised."""
    kwargs = {**case.kwargs, **(engine_kwargs or {})}
    if case.scenario:
        kwargs["scenario"] = SCENARIO
    frame = positioned.copy()
    if case.transform is not None:
        frame = FRAME_TRANSFORMS[case.transform](frame)
    with plotly_template(case.template, case.px_template):
        outcome = call(
            generate_animation,
            frame,
            positions(positioned_case.positions),
            **kwargs,
        )
    return as_figure_outcome(outcome)


# --------------------------------------------------------------------------- #
# Stage 4: from a raw log
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class EndToEndCase:
    name: str
    log: str
    positions: str
    kwargs: dict = field(default_factory=dict)

    @property
    def expect(self) -> str:
        return _expected_kind(self.name)


def _build_end_to_end_cases() -> list[EndToEndCase]:
    base = {"every_x_time_units": 10, "limit_duration": 300, "scenario": SCENARIO}
    cases = []

    def add(name, log, pos="clinic", **kwargs):
        cases.append(EndToEndCase(name, log, pos, {**base, **kwargs}))

    add("default", "stable")
    add(
        "overflow_gauges",
        "overloaded",
        step_snapshot_max=5,
        step_snapshot_limit_gauges=True,
    )
    add(
        "reveal_colour_font",
        "overloaded",
        step_snapshot_max=5,
        step_snapshot_reveal_pop_in=True,
        entity_colour_by="priority",
        entity_icon_font="Arial",
    )
    add(
        "review_overrides_annotation",
        "review",
        pos="review",
        step_snapshot_max=6,
        step_snapshot_max_overrides={"wait": 2, "review_wait": 4},
        entity_annotation_by="age",
    )
    add("time_dhm", "stable", time_display_units="dhm", start_date=START_DATE)
    add(
        "time_day_clock",
        "stable",
        time_display_units="day_clock",
        start_date=START_DATE,
    )
    add(
        "warm_up_alignment",
        "stable",
        warm_up=103,
        every_x_time_units=7,
        limit_duration=250,
        snapshot_alignment="run_start",
    )
    add("hover_off", "stable", hover_text_entity=None)
    add("backend_go", "stable_late_start", backend="go")
    add("shuffled_rows", "overloaded_shuffled_keep_index", step_snapshot_max=5)
    return cases


END_TO_END_CASES = _build_end_to_end_cases()


def run_end_to_end(
    log: pd.DataFrame, case: EndToEndCase, engine_kwargs: dict | None = None
):
    """Outcome of ``animate_activity_log``, with the figure normalised."""
    with plotly_template():
        outcome = call(
            animate_activity_log,
            log.copy(),
            positions(case.positions),
            **{**case.kwargs, **(engine_kwargs or {})},
        )
    return as_figure_outcome(outcome)


@dataclass(frozen=True)
class AnalysisCase:
    name: str
    log: str
    function: str  # "queue_size_over_time" or "activity_occupancy_stats"
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)

    @property
    def expect(self) -> str:
        return _expected_kind(self.name)


ANALYSIS_CASES = [
    AnalysisCase(
        "queue_stable",
        "stable",
        "queue_size_over_time",
        (["wait"], 300),
        {"every_x_time_units": 5},
    ),
    AnalysisCase(
        "queue_overloaded_every1", "overloaded", "queue_size_over_time", (["wait"], 120)
    ),
    AnalysisCase(
        "queue_review_two_queues_warm_up",
        "review",
        "queue_size_over_time",
        (["wait", "review_wait"], 300),
        {"every_x_time_units": 10, "warm_up": 50},
    ),
    AnalysisCase(
        "queue_shuffled_keep_index",
        "overloaded_shuffled_keep_index",
        "queue_size_over_time",
        (["wait"], 300),
        {"every_x_time_units": 10},
    ),
    AnalysisCase(
        "queue_string_ids",
        "overloaded_string_ids",
        "queue_size_over_time",
        (["wait"], 300),
        {"every_x_time_units": 10},
    ),
    AnalysisCase(
        "queue_missing_departs",
        "overloaded_missing_departs",
        "queue_size_over_time",
        (["wait"], 300),
        {"every_x_time_units": 10},
    ),
    AnalysisCase(
        "queue_ties_ints", "heavy_ties", "queue_size_over_time", (["wait"], 60)
    ),
    AnalysisCase(
        "queue_renamed_columns",
        "review_renamed_columns",
        "queue_size_over_time",
        (["wait"], 300),
        {"every_x_time_units": 10, **RENAMED},
    ),
    AnalysisCase(
        "queue_pathway_col",
        "pathways",
        "queue_size_over_time",
        (["wait"], 300),
        {"every_x_time_units": 10, "pathway_col_name": "pathway"},
    ),
    AnalysisCase(
        "occupancy_stable",
        "stable",
        "activity_occupancy_stats",
        (),
        {"every_x_time_units": 5, "limit_duration": 300},
    ),
    AnalysisCase(
        "occupancy_review_warm_up",
        "review",
        "activity_occupancy_stats",
        (),
        {"every_x_time_units": 10, "limit_duration": 300, "warm_up": 50},
    ),
]

_ANALYSIS_FUNCTIONS = {
    "queue_size_over_time": queue_size_over_time,
    "activity_occupancy_stats": activity_occupancy_stats,
}


def run_analysis(
    log: pd.DataFrame, case: AnalysisCase, engine_kwargs: dict | None = None
):
    """Outcome of an analysis function that reshapes internally."""
    return call(
        _ANALYSIS_FUNCTIONS[case.function],
        log.copy(),
        *case.args,
        **{**case.kwargs, **(engine_kwargs or {})},
    )


# --------------------------------------------------------------------------- #
# Random logs
# --------------------------------------------------------------------------- #


@functools.cache
def _fuzz_outcome(seed: int, engine_items: tuple):
    log, kwargs = fuzz_reshape_case(seed)
    return call(reshape_for_animations, log, **{**kwargs, **dict(engine_items)})


def fuzz_outcome(seed: int, engine_kwargs: dict | None = None):
    """``reshape_for_animations`` on the random case for ``seed``, cached like
    :func:`reshape_outcome` (and equally read-only)."""
    return _fuzz_outcome(seed, tuple(sorted((engine_kwargs or {}).items())))


INDEX_STYLES = ("range", "shuffled", "tied", "offset", "descending", "strings")


def fuzz_reshape_case(seed: int) -> tuple[pd.DataFrame, dict]:
    """A small random log and random ``reshape_for_animations`` arguments.

    The fixed corpus above is hand-picked; this is for what nobody thought of.
    Per seed it chooses, at random: integer or tenth-of-a-unit times (ties are
    common either way); who is missing a ``wait`` or a departure; NaN events and
    NaN times; one of several row orders and index-label styles (including
    labels shared by many rows); and the grid, cap, overrides and warm-up. Cases
    that raise are fine - they are compared as outcomes like any other.
    """
    rng = np.random.default_rng(seed)
    n_entities = int(rng.integers(3, 22))
    horizon = int(rng.integers(20, 70))
    decimals = int(rng.choice([0, 0, 1]))
    rows = []
    for entity in range(1, n_entities + 1):
        arrive = round(float(rng.uniform(0, horizon * 0.7)), decimals)
        start = round(arrive + float(rng.uniform(0, horizon * 0.2)), decimals)
        end = round(start + float(rng.uniform(0, horizon * 0.3)), decimals)
        resource = int(rng.integers(1, 4))
        rows.append((arrive, entity, "arrival_departure", "arrival", np.nan))
        if rng.random() < 0.9:
            rows.append((arrive, entity, "queue", "wait", np.nan))
        rows.append((start, entity, "resource_use", "treat_start", resource))
        rows.append((end, entity, "resource_use_end", "treat_end", resource))
        if rng.random() < 0.8:
            rows.append((end, entity, "arrival_departure", "depart", np.nan))
    log = pd.DataFrame(
        rows, columns=["time", "entity_id", "event_type", "event", "resource_id"]
    )
    if decimals == 0:
        log["time"] = log["time"].astype(int)
    log = log.sort_values("time", kind="stable").reset_index(drop=True)

    if rng.random() < 0.3:
        eligible = log.index[log["event_type"] != "arrival_departure"]
        picked = rng.choice(eligible, size=max(1, len(eligible) // 12), replace=False)
        log.loc[picked, "event"] = np.nan
    if rng.random() < 0.1:
        log["time"] = log["time"].astype(float)
        log.loc[rng.integers(0, len(log)), "time"] = np.nan

    style = str(rng.choice(INDEX_STYLES))
    if style == "shuffled":
        log = log.sample(frac=1.0, random_state=int(rng.integers(0, 10_000)))
    elif style == "tied":
        log.index = rng.integers(0, max(2, len(log) // 4), len(log))
        log = log.sample(frac=1.0, random_state=int(rng.integers(0, 10_000)))
    elif style == "offset":
        log.index = range(500, 500 + len(log))
    elif style == "descending":
        log.index = range(len(log), 0, -1)
    elif style == "strings":
        log.index = [f"r{i:04d}" for i in range(len(log))]

    every = int(rng.choice([2, 3, 5, 7, 10]))
    kwargs: dict = {
        "every_x_time_units": every,
        "limit_duration": int(rng.integers(horizon // 2, horizon + 15)),
    }
    if rng.random() < 0.5:
        kwargs["warm_up"] = int(rng.integers(0, horizon // 3))
        kwargs["snapshot_alignment"] = str(rng.choice(["warm_up", "run_start"]))
    if rng.random() < 0.7:
        kwargs["step_snapshot_max"] = int(rng.choice([1, 2, 3, 5]))
        if rng.random() < 0.4:
            kwargs["step_snapshot_max_overrides"] = {
                str(rng.choice(["wait", "treat_start"])): int(rng.choice([1, 2, 4]))
            }
    return log, kwargs
