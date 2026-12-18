import hashlib
import time
import warnings
from typing import Literal, TypeAlias, get_args

import numpy as np
import pandas as pd

from vidigi.utils import (
    PHANTOM_ICON,
    QueueDirection,
    _check_one_arrival_per_entity,
    _check_single_run,
    _coerce_event_log,
    _enforce_int_params,
    _resolve_direction_sign,
    _resolve_step_snapshot_overrides,
    _warn_on_duplicate_event_positions,
)

# Sentinel so a deprecated parameter can tell "caller passed a value" apart from
# "caller left it alone", without warning everyone who simply uses the default.
_UNSET = object()

# Where the snapshot grid counts from when a warm-up period is set. Shared with
# animation.py so the two signatures cannot drift apart. Editors offer these as
# completions; the value is still validated at runtime, since annotations are not
# enforced.
SnapshotAlignment: TypeAlias = Literal["warm_up", "run_start"]

# How `reshape_for_animations` builds its snapshots. Both give identical output;
# "pandas" is the original implementation, kept so the two can be compared. Matching
# is case-insensitive, and the value is validated at runtime, since annotations are
# not enforced.
ReshapeEngine: TypeAlias = Literal["numpy", "pandas"]


def _validate_reshape_engine(engine, argument: str = "engine") -> str:
    """The engine, lower-cased, or a `ValueError` naming `argument` and the options.

    Also called by the functions built on `reshape_for_animations`, which take the
    engine as `reshape_engine`, so that a mistyped value is caught even on a path
    that never reshapes.
    """
    if not isinstance(engine, str) or engine.lower() not in get_args(ReshapeEngine):
        raise ValueError(
            f"Invalid {argument} passed: '{engine}'. Options are: 'numpy' (the "
            f"default) or 'pandas' (the original, slower implementation). Matching "
            f"is case-insensitive."
        )
    return engine.lower()


def _warn_on_entities_without_an_arrival(
    event_log: pd.DataFrame,
    pivoted_log: pd.DataFrame,
    entity_col_name: str,
    event_col_name: str,
) -> None:
    """Warn about entities that have events but no 'arrival', so are never drawn.

    Whether an entity is present at a snapshot is decided by comparing its arrival and
    departure times, so an entity with no arrival row is absent from every frame no
    matter how many other events it has. Nothing else in the pipeline notices.

    Almost always this means the log has been truncated by time to discard a warm-up
    period, which strips the arrival rows of everyone who was already in the system.
    Those are precisely the entities a steady-state animation is meant to show, so the
    queue is drawn far shorter than the model actually had it.

    A warning rather than an error: a model that legitimately never logs an arrival for
    some entities is unusual but not impossible, and this does not corrupt anything for
    the entities that *are* drawn.
    """
    entities_with_an_arrival = set(
        pivoted_log.loc[pivoted_log["arrival"].notna(), entity_col_name]
    )
    seen_entities = event_log[entity_col_name].dropna().drop_duplicates()

    # Kept in log order rather than sorted, so mixed id types cannot raise on comparison.
    missing = [
        entity for entity in seen_entities if entity not in entities_with_an_arrival
    ]
    if not missing:
        return

    examples = ", ".join(repr(entity) for entity in missing[:5])
    if len(missing) > 5:
        examples += ", ..."

    warnings.warn(
        f"{len(missing)} entities ({examples}) have events in the event log but no "
        f"'arrival' event, so they will be missing from every frame of the animation.\n"
        "\n"
        f"vidigi works out who is present at each snapshot from the arrival and "
        f"departure rows, so an entity without an arrival is never drawn.\n"
        "\n"
        f"The usual cause is discarding a warm-up period by filtering the log, e.g. "
        f"`event_log[event_log['time'] >= warm_up]`, which removes the arrival rows of "
        f"everyone already in the system - including entities that are still queuing.\n"
        "\n"
        f"To skip a warm-up period, pass the whole event log and set `warm_up` to "
        f"the end of the warm-up instead. That trims the animation window without "
        f"discarding the history it needs.",
        UserWarning,
        stacklevel=4,
    )


def _warn_on_unpositioned_rendered_events(
    full_entity_df_plus_pos: pd.DataFrame,
    entity_col_name: str,
    event_col_name: str,
) -> None:
    """Warn about an event with no `event_position_df` row that got rendered anyway.

    `generate_animation_df` resolves each snapshot's coordinates by left-merging onto
    `event_position_df` on the event name. An event with no matching row picks up `NaN`
    x/y - and a point with no coordinates can't be drawn, so it is dropped from that
    frame outright instead of being placed somewhere sensible. The entity's icon just
    disappears, then reappears once a positioned event takes over again.

    This deliberately checks the merged, per-snapshot frame rather than the raw event
    log. Checking the raw log would flag any event name missing from
    `event_position_df` regardless of whether it is ever actually shown, and models
    routinely log events - `arrival`, a `resource_use_end` step - at the exact same
    instant as the very next step. Because only an entity's latest event at or before
    each snapshot is ever selected for rendering, such an event is never chosen and
    never needs a position; checking the raw log would warn on every single animation
    that uses this (extremely common) pattern. Checking here, after the merge and after
    that selection has already happened, only fires on an event that was actually
    picked to represent some entity's state and had nothing to show for it.
    """
    real_rows = full_entity_df_plus_pos[
        full_entity_df_plus_pos[entity_col_name].notna()
    ]
    unpositioned = real_rows[real_rows["x"].isna()]
    if unpositioned.empty:
        return

    affected = (
        unpositioned.groupby(event_col_name)[entity_col_name]
        .nunique()
        .sort_values(ascending=False)
    )
    listed = ", ".join(
        f"{event!r} ({n} entit{'y' if n == 1 else 'ies'})"
        for event, n in affected.items()
    )
    warnings.warn(
        f"{len(unpositioned)} row(s) across {len(affected)} event(s) with no matching "
        f"`event_position_df` row were rendered anyway: {listed}.\n"
        "\n"
        f"An event with no position gets no coordinates, and a point with no "
        f"coordinates can't be drawn - the entity's icon disappears for that frame, "
        f"then flies in from the top-left corner once a positioned event takes over "
        f"again.\n"
        "\n"
        f"Add a row to `event_position_df` for each event listed above.",
        UserWarning,
        stacklevel=4,
    )


def _snapshot_rows_pandas(
    event_log,
    pivoted_log,
    caps,
    *,
    warm_up,
    limit_duration,
    every_x_time_units,
    grid_origin,
    step_snapshot_max,
    time_col_name,
    entity_col_name,
    event_type_col_name,
    event_col_name,
):
    """The original snapshot loop of `reshape_for_animations` (`engine="pandas"`).

    Filters, sorts and groups the whole log once per snapshot. Kept as it was in
    2.0.0, and the reference `_snapshot_rows_numpy` is tested against.
    """
    entity_dfs = []

    ################################################################################
    # Iterate through every matching minute
    # and generate snapshot df of position of any entities present at that moment
    # (i.e. dataframe per 'snapshot time' of the most recent position of every
    # entity present in the model at that time)
    # e.g. if they joined the treatment queue at time 72, and started treatment at
    # time 85, then departed at time 93
    # - at snapshot_time 80, they would have a last event of joined_treatment_queue
    # - at snapshot_time 90, they would have a last event of started_treatment
    # - at snapshot_time 100, they would not appear (as they have departed)
    ################################################################################
    # Note that we want to do this for everything up to AND INCLUDING the full duration we've passed
    # as the limit
    # By default the snapshot grid is anchored on `warm_up` rather than on zero, so the
    # first frame lands exactly on the requested start instead of at whichever interval
    # boundary happens to follow it. At the default `warm_up=0` both alignments give
    # the same grid as before.
    for time_unit in range(warm_up, limit_duration + every_x_time_units):
        # Get entities who
        # - arrived before the current minute
        # - and who left the system after the current minute
        # (or arrived but didn't reach the point of being seen before the model run ended)
        if (time_unit - grid_origin) % every_x_time_units == 0:
            # Work out which entities - if any - were present in the simulation at the current time
            # They will have arrived at or before the minute in question, and they will depart at
            # or after the minute in question, or never depart during our model run
            # (which can happen if they arrive towards the end, or there is a bottleneck)
            # Both 'arrival' and 'depart' are guaranteed to exist as columns by this point.
            current_entities_in_moment = pivoted_log[
                (
                    pivoted_log["arrival"] <= time_unit
                )  # Arrived before or at the current time
                & (
                    (
                        pivoted_log["depart"] >= time_unit
                    )  # Left after or at the current time
                    | (
                        pivoted_log["depart"].isnull()
                    )  # Or never left (due to model ending first)
                )
            ][entity_col_name].values

            # If we do have any entities, they will have been passed as a list
            # so now just filter our event log down to the events these entities have been
            # involved in
            if len(current_entities_in_moment) > 0:
                # Grab just those entities from the filtered log (the unpivoted version)

                # Filter out any events that have taken place after the minute we are interested in

                entity_minute_df = event_log[
                    (event_log[entity_col_name].isin(current_entities_in_moment))
                    & (event_log[time_col_name] <= time_unit)
                ]

                # Each entity can only be in a single place at once

                # TODO: Are there instances where this assumption may be broken, and how would we
                # handle them? e.g. someone who is in a ward but waiting for an x-ray to be read
                # could need to be represented in both queues simultaneously

                # We have filtered out events that occurred *later* than the current minute,
                # so now take the latest/most recent event that has taken place for each entity
                most_recent_events_time_unit_ungrouped = (
                    entity_minute_df.reset_index(drop=False)
                    .sort_values([time_col_name, "index"], ascending=True)
                    .groupby([entity_col_name])
                    .tail(1)
                )

                # Now rank entities within a given event by the order
                # in which they turned up to that event (so we are effectively calculating their
                # visual queue position, which ensures consistent positioning and a 'queue-like'
                # progression through the animation)
                most_recent_events_time_unit_ungrouped["rank"] = (
                    most_recent_events_time_unit_ungrouped.groupby([event_col_name])[
                        "index"
                    ].rank(method="first")
                )

                # Calculate the total number of entities observed in this step
                most_recent_events_time_unit_ungrouped["max"] = (
                    most_recent_events_time_unit_ungrouped.groupby(event_col_name)[
                        "rank"
                    ].transform("max")
                )

                # ----------------------------------------------------------------------------- #

                # Now limit the rows to anything below or equal to the step_snapshot_max
                # (so we shed excessive rows here to help manage the size of the resulting
                # output and, eventually, the animation)

                # First we exclude event types that should not be part of snapshot logic
                excluded_types = ["resource_use", "resource_use_end"]

                # ----------------------------------------------------------------------------- #
                # Vectorized Cap Logic (Replaces process_event_group and groupby.apply)
                # ----------------------------------------------------------------------------- #
                excluded_types = ["resource_use", "resource_use_end"]

                # 1. Separate data into what needs capping and what doesn't
                to_process_mask = ~most_recent_events_time_unit_ungrouped[
                    event_type_col_name
                ].isin(excluded_types)

                # 2. Filter out rows where rank exceeds the cap + 1 (only for non-excluded
                # types). The cap is per-event: `step_snapshot_max` unless the event has
                # an entry in `step_snapshot_max_overrides`.
                row_cap = (
                    most_recent_events_time_unit_ungrouped[event_col_name]
                    .map(caps)
                    .fillna(step_snapshot_max)
                )
                keep_mask = (~to_process_mask) | (
                    most_recent_events_time_unit_ungrouped["rank"] <= (row_cap + 1)
                )
                most_recent_events_time_unit_ungrouped = (
                    most_recent_events_time_unit_ungrouped[keep_mask].copy()
                )

                # 3. Calculate the 'additional' column value only for the boundary rows
                # (Re-evaluate masks - and the per-event cap - on the trimmed dataframe)
                still_processing_mask = ~most_recent_events_time_unit_ungrouped[
                    event_type_col_name
                ].isin(excluded_types)
                row_cap = (
                    most_recent_events_time_unit_ungrouped[event_col_name]
                    .map(caps)
                    .fillna(step_snapshot_max)
                )
                boundary_row_mask = still_processing_mask & (
                    most_recent_events_time_unit_ungrouped["rank"]
                    == (row_cap + 1).astype(float)
                )

                most_recent_events_time_unit_ungrouped.loc[
                    boundary_row_mask, "additional"
                ] = (
                    most_recent_events_time_unit_ungrouped.loc[boundary_row_mask, "max"]
                    - most_recent_events_time_unit_ungrouped.loc[
                        boundary_row_mask, "rank"
                    ]
                )

                most_recent_events_time_unit_ungrouped = (
                    most_recent_events_time_unit_ungrouped.reset_index(drop=True)
                )

                # Clean up and store snapshot in our list of snapshots, which will all be
                # concatenated into one large dataframe at the end
                entity_dfs.append(
                    most_recent_events_time_unit_ungrouped.drop(
                        columns="max", errors="ignore"
                    ).assign(snapshot_time=time_unit)
                )

            else:
                # If no entities, append a DataFrame with just the snapshot_time
                # This creates a row with NaN for all other columns, preserving the time step so we
                # don't get odd time skips in the final animation.
                empty_df = pd.DataFrame([{"snapshot_time": time_unit}])
                entity_dfs.append(empty_df)

    # Join together all entity dfs - so the dataframe created per time snapshot - are put into
    # one large dataframe
    full_entity_df = (pd.concat(entity_dfs, ignore_index=True)).reset_index(drop=True)

    return full_entity_df


# Target for the (entity, snapshot) pairs the numpy snapshot engine holds in memory
# at once. Snapshots are processed in blocks of whole snapshots holding no more than
# this (a single snapshot is never split, so one with more present than this is a
# block of its own), which keeps the temporary arrays small enough for Pyodide's
# limited heap on long, finely-spaced runs. Read at call time, so tests can lower it
# to force many small blocks.
_RESHAPE_CHUNK_PAIRS = 100_000


def _pair_keys(entity, snapshot, n_snapshots):
    """Fold (entity code, snapshot position) into one int64 key, entity-major.

    `snapshot` runs from 0 to `n_snapshots` inclusive, hence the `+ 1`. The cast
    comes first because `np.intp` - what `factorize` and `searchsorted` return - is
    only 32 bits wide under Pyodide, where the product would overflow.
    """
    return np.asarray(entity, dtype=np.int64) * (n_snapshots + 1) + np.asarray(
        snapshot, dtype=np.int64
    )


def _numpy_engine_is_exact_for(event_log, entity_col_name, event_col_name):
    """Whether `_snapshot_rows_numpy` is known to match the pandas loop on this log.

    The loop ranks rows by their index label with pandas' own `rank`, whose
    treatment of labels it cannot order (missing, mixed, categorical, extension
    dtypes such as `Int64`) is reproduced here only for plain numbers, dates and
    strings. Categorical entity or event columns make the loop emit one pandas
    `FutureWarning` per snapshot, which the numpy engine would not. Anything
    else is left to the loop rather than approximated.
    """
    labels = event_log["index"] if "index" in event_log.columns else event_log.index
    if isinstance(labels, pd.DataFrame):  # more than one column called "index"
        return False
    dtype = labels.dtype
    if not isinstance(dtype, np.dtype) or labels.isna().any():
        return False
    if dtype.kind == "O" and pd.api.types.infer_dtype(labels, skipna=False) != "string":
        return False
    if dtype.kind not in "iufbMO":
        return False
    return not any(
        isinstance(event_log[name].dtype, pd.CategoricalDtype)
        for name in (entity_col_name, event_col_name)
    )


def _snapshot_rows_numpy(
    event_log,
    pivoted_log,
    caps,
    *,
    warm_up,
    limit_duration,
    every_x_time_units,
    grid_origin,
    step_snapshot_max,
    time_col_name,
    entity_col_name,
    event_type_col_name,
    event_col_name,
):
    """Vectorised twin of `_snapshot_rows_pandas` (`engine="numpy"`).

    Returns the same frame as the pandas loop: the same rows in the same order, the
    same columns, dtypes and index. Where the pandas loop re-filters, re-sorts and
    re-groups the whole log once per snapshot, this works out every (entity, snapshot)
    pair at once with `searchsorted`, then ranks and caps with `lexsort`.
    """
    # The loop's own expression, so the grid is the same one (including whichever
    # quirks it has for a `warm_up` that is not on the grid).
    grid = np.array(
        [
            t
            for t in range(warm_up, limit_duration + every_x_time_units)
            if (t - grid_origin) % every_x_time_units == 0
        ],
        dtype=np.int64,
    )
    n_grid = len(grid)

    # Who is present when. An entity is present at snapshot `g` if it arrived at or
    # before `grid[g]` and has not departed before it (or never departs). Both bounds
    # are positions on the grid, so each entity is a half-open run `lo <= g < hi`.
    entity_codes, entity_uniques = pd.factorize(event_log[entity_col_name])
    entity_codes = entity_codes.astype(np.int64)
    pivot_entity = pd.Index(entity_uniques).get_indexer(pivoted_log[entity_col_name])
    arrival = pivoted_log["arrival"].to_numpy(dtype="float64", na_value=np.nan)
    depart = pivoted_log["depart"].to_numpy(dtype="float64", na_value=np.nan)
    lo = np.searchsorted(grid, arrival, side="left")
    hi = np.where(np.isnan(depart), n_grid, np.searchsorted(grid, depart, side="right"))
    present = (pivot_entity >= 0) & ~np.isnan(arrival) & (lo < hi)
    pivot_entity = pivot_entity[present].astype(np.int64)
    lo = lo[present].astype(np.int64)
    hi = hi[present].astype(np.int64)

    # How many entities are present at each snapshot. No-one present means a
    # placeholder row. (`np.bincount` and `np.repeat` insist on `np.intp`, which is
    # narrower than int64 under Pyodide, so the arguments are cast to it - the
    # values are positions on the grid, far below the limit.)
    per_snapshot = np.cumsum(
        np.bincount(lo.astype(np.intp), minlength=n_grid + 1)
        - np.bincount(hi.astype(np.intp), minlength=n_grid + 1)
    )[:n_grid]
    has_entities = per_snapshot > 0

    if not has_entities.any():
        return pd.DataFrame({"snapshot_time": grid})

    # As in the pandas loop, the index is only reset once someone is present.
    log = event_log.reset_index(drop=False)
    n_rows = len(log)

    time_values = log[time_col_name].to_numpy(dtype="float64", na_value=np.nan)
    index_codes = pd.factorize(log["index"], sort=True)[0].astype(np.int64)
    usable = np.flatnonzero(~np.isnan(time_values) & (entity_codes >= 0))

    # The pandas loop sorts each snapshot's rows by (time, index label); the sort is
    # stable, so remaining ties keep their row order. `lexsort` is stable too.
    row_order = usable[np.lexsort((index_codes[usable], time_values[usable]))]
    row_position = np.empty(n_rows, dtype=np.int64)
    row_position[row_order] = np.arange(len(row_order), dtype=np.int64)

    # Each entity's rows in that order, keyed by the first snapshot that includes
    # them. The most recent event of an entity at snapshot `g` is then the last row
    # whose key is no greater than the entity's own `g` key.
    by_entity = row_order[np.argsort(entity_codes[row_order], kind="stable")]
    row_keys = _pair_keys(
        entity_codes[by_entity],
        np.searchsorted(grid, time_values[by_entity], side="left"),
        n_grid,
    )

    event_codes, event_uniques = pd.factorize(log[event_col_name])
    event_codes = event_codes.astype(np.int64)
    # The cap per event code. The extra last slot is what code -1 (a missing event)
    # indexes, so those rows get the scalar cap, as `.map(caps).fillna(...)` does.
    event_cap = np.array(
        [caps.get(e, step_snapshot_max) for e in event_uniques] + [step_snapshot_max],
        dtype=np.float64,
    )
    is_excluded = (
        log[event_type_col_name].isin(["resource_use", "resource_use_end"]).to_numpy()
    )

    # Whole blocks of snapshots, each holding at most `_RESHAPE_CHUNK_PAIRS` pairs.
    max_pairs = max(1, _RESHAPE_CHUNK_PAIRS)
    blocks, start, held = [], 0, 0
    for g, count in enumerate(per_snapshot.tolist()):
        if held and held + count > max_pairs:
            blocks.append((start, g))
            start, held = g, 0
        held += count
    blocks.append((start, n_grid))

    kept_rows, kept_snapshots, kept_rank, kept_max = [], [], [], []
    for g0, g1 in blocks:
        first = np.maximum(lo, g0)
        counts = np.maximum(np.minimum(hi, g1) - first, 0)
        total = int(counts.sum())
        if total == 0:
            continue

        # Expand each entity's run of snapshots into (entity, snapshot) pairs. An
        # entity can only appear twice by being on two pathways, which makes the
        # reshape raise further down (`handoff__err_entity_on_two_pathways` in the
        # test corpus), so there is nothing to de-duplicate here.
        owner = np.repeat(
            np.arange(len(counts), dtype=np.int64), counts.astype(np.intp)
        )
        offset = np.arange(total, dtype=np.int64) - (np.cumsum(counts) - counts)[owner]
        pair_entity = pivot_entity[owner]
        pair_snapshot = first[owner] + offset
        pair_keys = _pair_keys(pair_entity, pair_snapshot, n_grid)

        # An entity is only present from its arrival row, which is one of its own
        # rows, so there is always a row at or before the snapshot.
        found = np.searchsorted(row_keys, pair_keys, side="right") - 1
        rows = by_entity[found]
        snapshots = pair_snapshot

        # Rank within each (snapshot, event) by index label, then by order of
        # appearance - `rank(method="first")` on the "index" column.
        events = event_codes[rows]
        by_rank = np.lexsort((row_position[rows], index_codes[rows], events, snapshots))
        s_snapshot, s_event = snapshots[by_rank], events[by_rank]
        new_group = np.ones(len(by_rank), dtype=bool)
        new_group[1:] = (s_snapshot[1:] != s_snapshot[:-1]) | (
            s_event[1:] != s_event[:-1]
        )
        group_start = np.flatnonzero(new_group)
        group_id = np.cumsum(new_group) - 1
        group_size = np.diff(np.append(group_start, len(by_rank)))
        sorted_rank = (np.arange(len(by_rank)) - group_start[group_id] + 1).astype(
            np.float64
        )
        sorted_max = group_size[group_id].astype(np.float64)
        # A row with no event is in no group: NaN rank and NaN max.
        sorted_rank[s_event < 0] = np.nan
        sorted_max[s_event < 0] = np.nan
        rank = np.empty(len(rows), dtype=np.float64)
        maximum = np.empty(len(rows), dtype=np.float64)
        rank[by_rank] = sorted_rank
        maximum[by_rank] = sorted_max

        # Keep up to one row past the cap (that one becomes the "+ N more" row);
        # resource rows are never capped.
        cap = event_cap[events]
        keep = np.flatnonzero(is_excluded[rows] | (rank <= cap + 1))
        in_order = keep[np.lexsort((row_position[rows[keep]], snapshots[keep]))]
        kept_rows.append(rows[in_order])
        kept_snapshots.append(snapshots[in_order])
        kept_rank.append(rank[in_order])
        kept_max.append(maximum[in_order])

    rows = np.concatenate(kept_rows)
    snapshots = np.concatenate(kept_snapshots)
    rank = np.concatenate(kept_rank)
    maximum = np.concatenate(kept_max)

    body = log.take(rows).reset_index(drop=True)
    body["rank"] = rank
    body["max"] = maximum
    # Only the boundary row of a capped event says how many more there are.
    boundary = ~is_excluded[rows] & (rank == event_cap[event_codes[rows]] + 1)
    if "additional" not in body.columns:
        body["additional"] = np.nan
    body.loc[boundary, "additional"] = (maximum - rank)[boundary]
    body = body.drop(columns="max", errors="ignore")
    body["snapshot_time"] = grid[snapshots]

    if has_entities.all():
        return body

    # A snapshot with no-one present still gets a row, so that the frames do not skip.
    # These rows are what turn integer columns into floats. Concatenation orders the
    # columns by first appearance, so the order of the pieces follows snapshot 0.
    placeholders = pd.DataFrame({"snapshot_time": grid[~has_entities]})
    pieces = [body, placeholders] if has_entities[0] else [placeholders, body]
    return (
        pd.concat(pieces, ignore_index=True)
        .sort_values("snapshot_time", kind="stable")
        .reset_index(drop=True)
    )


@_enforce_int_params(
    ["every_x_time_units", "limit_duration", "step_snapshot_max", "warm_up"],
    allow_none=["limit_duration"],
)
def reshape_for_animations(
    event_log: pd.DataFrame,
    every_x_time_units: int = 10,
    limit_duration: int | None = 10 * 60 * 24,
    step_snapshot_max: int = 60,
    step_snapshot_max_overrides: dict | None = None,
    time_col_name: str = "time",
    entity_col_name: str = "entity_id",
    event_type_col_name: str = "event_type",
    event_col_name: str = "event",
    pathway_col_name: str | None = None,
    debug_mode: bool = False,
    save_intermediate_outputs: bool | str | None = False,
    run_number: int | None = None,
    run_col_name: str | None = "auto",
    warm_up: int = 0,
    snapshot_alignment: SnapshotAlignment = "warm_up",
    engine: ReshapeEngine = "numpy",
) -> pd.DataFrame:
    """
    Reshape event log data for animation purposes.

    This function processes an event log to create a series of snapshots at regular time intervals,
    suitable for creating animations of patient flow through a system.

    Parameters
    ----------
    event_log : pd.DataFrame, EventLogger, or TrialLogger
        The input event log containing entity events and timestamps in the form of a number of time
        units since the simulation began. A `vidigi.logging.EventLogger` or
        `TrialLogger` may be passed directly, in which case its `.to_dataframe()`
        is called for you.
    every_x_time_units : int, optional
        The time interval between snapshots in preferred time units (default is 10).
    limit_duration : int, optional
        The time at which the animation stops, in preferred time units (default is 10
        days). Together with `warm_up` this defines the animation window, which runs
        from `warm_up` to `limit_duration`.
    step_snapshot_max : int, optional
        The maximum number of entities to include in each snapshot for each event (default is 60).
        Acts as the fallback for any event not named in `step_snapshot_max_overrides`.
    step_snapshot_max_overrides : dict, optional
        A mapping of event name to a per-event `step_snapshot_max`, e.g.
        ``{"waiting_for_bed": 250}``. Any event not listed uses the scalar
        `step_snapshot_max`. Default `None` (every event uses `step_snapshot_max`).
        A key that matches no event in the log raises a warning.
    time_col_name : str, default="time"
        Name of the column in `event_log` that contains the timestamp of each event.
        Timestamps should represent the number of time units since the simulation began.
    entity_col_name : str, default="entity_id"
        Name of the column in `event_log` that contains the unique identifier for each entity
        (e.g., "entity_id", "entity", "patient", "patient_id", "customer", "ID").
    event_type_col_name : str, default="event_type"
        Name of the column in `event_log` that specifies the category of the event.
        Supported event types include 'arrival_departure', 'resource_use',
        'resource_use_end', and 'queue'.
    event_col_name : str, default="event"
        Name of the column in `event_log` that specifies the actual event that occurred.
    pathway_col_name : str, optional, default=None
        Name of the column in `event_log` that identifies the specific pathway or
        process flow the entity is following. If `None`, it is assumed that pathway
        information is not present.
    debug_mode : bool, optional
        If True, print debug information during processing (default is False).
    save_intermediate_outputs: bool or str, optional
        For debugging purposes.
        If True or a string, output a series of csvs with intermediate transformed dataframes.
        If a string is passed, this will be interpreted as the path to prefix the dataframes with.
        Default is False.
    run_number : int, optional
        Selects a single replication from a `TrialLogger` passed as `event_log`.
        Only valid with a `TrialLogger`: passing it alongside a DataFrame or an
        `EventLogger` raises `ValueError`, as does passing a multi-run `TrialLogger`
        without it.
    run_col_name : str or None, optional
        Name of the column identifying which simulation run (replication) each row
        belongs to, used to reject event logs containing more than one replication.
        Default is "auto", which looks for a column named (case-insensitively) one of
        'run', 'run_number', 'replication', 'rep' or 'run_id'. Pass an explicit column
        name to override the search, or `None` to disable the check.
    warm_up : int, optional
        The time at which the animation starts, in preferred time units (default is 0,
        the beginning of the run). Snapshots then run up to `limit_duration`, spaced
        `every_x_time_units` apart; `snapshot_alignment` controls exactly where that
        grid falls.

        This is how to discard a warm-up period. Pass the **whole** event log and set
        `warm_up` to the end of your warm-up; do not filter the log by time first.
        Filtering removes the 'arrival' rows of every entity that arrived during the
        warm-up, and since this function works out who is present from arrival and
        departure rows, those entities then vanish from every frame - including ones
        still queuing. `warm_up` trims the window while leaving that history intact.
    snapshot_alignment : {"warm_up", "run_start"}, optional
        Which point the snapshot grid counts from when `warm_up` is non-zero. Ignored
        when `warm_up` is 0, as the two are then identical.

        - "warm_up" (default): snapshots are taken at `warm_up`,
          `warm_up + every_x_time_units`, and so on, so the first frame lands exactly
          on the boundary and shows the state of the system as the warm-up ends.
        - "run_start": snapshots stay on the grid that runs from time 0, and those
          before `warm_up` are simply dropped. Frame times are then the same ones you
          would get with no warm-up at all, which keeps them round numbers when
          `warm_up` is not a multiple of `every_x_time_units`. This matches the
          longstanding workaround of filtering the reshaped frame by `snapshot_time`,
          except that a snapshot falling exactly on `warm_up` is kept rather than
          dropped.

        The two produce identical grids whenever `warm_up` is a multiple of
        `every_x_time_units`.
    engine : {"numpy", "pandas"}, optional
        How the snapshots are built (matching is case-insensitive). Both return
        the same output; the difference is speed.

        - "numpy" (default): works out every entity's position at every snapshot in
          one vectorised pass. For an event log whose index labels have no
          dependable order to rank by (missing labels, or anything other than
          plain numbers, dates or strings), or whose entity or event column is
          categorical, it quietly uses the "pandas" implementation instead, so
          that the output - including its errors and warnings - is the same.
        - "pandas": the original implementation, which re-filters, re-sorts and
          re-groups the event log once per snapshot, so is slower the more snapshots
          there are. Kept as a reference, and as a fallback.

    Returns
    -------
    DataFrame
        A reshaped DataFrame containing snapshots of entity positions at regular time intervals,
        sorted by minute and event.

    Notes
    -----
    - **This function animates a single replication only.** An event log containing more
      than one run is rejected with a `ValueError`, because the runs would otherwise be
      blended together into an animation representing no run of your model. Filter your
      log first, e.g. `event_log[event_log["run"] == 1]`.
    - The function creates snapshots of entity positions at specified time intervals.
    - It handles entities who are present in the system at each snapshot time.
    - Entities are ranked within each event based on their arrival order.
    - A maximum number of patients per event can be set to limit the number of entities who will be
      displayed on screen within any one event type at a time. This is `step_snapshot_max`,
      optionally overridden per event by `step_snapshot_max_overrides`.
    - This function assumes entities only exist in one place/queue at a time. Simulations where this
      assumption does not hold may display unexpected behaviour.
    - An 'exit' event is added for each entity at the end of their journey.
    - Intermediate frames are deleted as soon as they are no longer needed, to limit memory use.
    - Includes a `hidden_run_before` column: for each row, the number of consecutive
      snapshots immediately before it where the entity was present but hidden by
      `step_snapshot_max`. `0` for a genuine new arrival and for ordinary continuous
      movement; positive only where an entity re-emerges as an individually-drawn icon
      after being capped out. Consumed by `generate_animation_df`'s
      `step_snapshot_reveal_pop_in`.
    - **To skip a warm-up period, use `warm_up` rather than filtering the event log.**
      Presence at each snapshot is derived from arrival and departure rows, so a log
      truncated with something like `event_log[event_log["time"] >= warm_up]` has lost
      the arrival row of everyone who was already in the system, and those entities are
      then absent from every frame. A warning is raised if the log looks truncated this
      way, but `warm_up` avoids the problem entirely.

    TODO
    ----
    - Add behavior for when limit_duration is None.
    - Implement pathway order and precedence columns.
    - Fix the automatic exit at the end of the simulation run for all entities.
    """
    # Validate the engine before doing any work.
    engine = _validate_reshape_engine(engine)

    # Accept an EventLogger / TrialLogger in place of a DataFrame; `run_number`
    # picks one replication out of a TrialLogger.
    event_log = _coerce_event_log(event_log, run_number=run_number)

    # Reject multi-replication logs before doing any work. Both checks run: the run
    # column catches a log whose entity IDs happen to be unique across runs, and the
    # duplicate-arrival check catches a log whose run column is named something we do
    # not recognise, or absent entirely.
    _check_single_run(event_log, run_col_name=run_col_name, frame_arg="event_log")
    _check_one_arrival_per_entity(
        event_log,
        entity_col_name=entity_col_name,
        event_type_col_name=event_type_col_name,
        event_col_name=event_col_name,
        pathway_col_name=pathway_col_name,
        frame_arg="event_log",
    )

    # Resolve the per-event snapshot caps once, up front. `caps` is a plain dict of
    # event name -> cap; any event not in it falls back to the scalar `step_snapshot_max`
    # inside the snapshot engine.
    caps = _resolve_step_snapshot_overrides(
        step_snapshot_max_overrides,
        valid_events=event_log[event_col_name].unique(),
    )

    # Begin logic

    if save_intermediate_outputs is not False:
        if isinstance(save_intermediate_outputs, str):
            extra_path = save_intermediate_outputs
        else:
            extra_path = ""

    # First, we convert our event log from a long format (one row per event) to a wide format
    # By using the entity ID and the event type as the index, we will obtain a dataframe where
    # the arrival time and departure time for an individual are side-by-side, allowing us to more
    # easily filter for entities that meet arrival/departure time criteria and get their IDs, which
    # we can then use for later filtering

    # If a pathway column is provided, make this part of the index
    # (note - this is a hang over from the early development of the package, and it is likely
    # to be removed as a behaviour at a later date as the concept of 'pathways' was tied up in
    # some specific use cases and isn't really necessary for things to function)
    if pathway_col_name is not None:
        pivoted_log = (
            event_log[event_log[event_type_col_name] == "arrival_departure"]
            .pivot_table(
                values=time_col_name,
                index=[entity_col_name, event_type_col_name, pathway_col_name],
                columns=event_col_name,
            )
            .reset_index()
            .copy()
        )

    # If no pathway column is provided, index is just the entity ID and the event type
    # This is expected to be the code actually used in most cases
    else:
        pivoted_log = (
            event_log[event_log[event_type_col_name] == "arrival_departure"]
            .pivot_table(
                values=time_col_name,
                index=[entity_col_name, event_type_col_name],
                columns=event_col_name,
            )
            .reset_index()
            .copy()
        )

    # The pivot above turns the 'arrival' and 'depart' event names into columns. If the
    # log contains no arrival_departure rows at all we cannot work out who is present at
    # any given moment, so say so rather than silently animating nothing.
    if "arrival" not in pivoted_log.columns:
        raise ValueError(
            f"No 'arrival' events were found in the event log. `reshape_for_animations` "
            f"identifies who is present at each snapshot using rows where "
            f"`{event_type_col_name}` is 'arrival_departure' and `{event_col_name}` is "
            f"'arrival' or 'depart'. Check that your event log contains these, and that "
            f"the `event_type_col_name` and `event_col_name` arguments match your columns."
        )

    # If nobody has departed - a truncated run, or a model whose entities never leave -
    # there is no 'depart' column to compare against. Treat every entity as still in the
    # system, which is what an absent departure means.
    if "depart" not in pivoted_log.columns:
        pivoted_log["depart"] = np.nan

    # Presence is decided further down by `pivoted_log["arrival"] <= time_unit`, and
    # `NaN <= t` is False, so an entity with no arrival row is silently absent from
    # every frame however many other events it has. The usual cause is a log truncated
    # by time to discard a warm-up period, which strips the arrival rows of everyone
    # already in the system - exactly the entities the modeller is trying to look at.
    _warn_on_entities_without_an_arrival(
        event_log,
        pivoted_log,
        entity_col_name=entity_col_name,
        event_col_name=event_col_name,
    )

    # Add in behaviour for if limit_duration is None (which strictly speaking it shouldn't be,
    # but should improve behaviour if users try to do this)
    if limit_duration is None:
        limit_duration = int(round(event_log[time_col_name].max(), 0))
        warnings.warn(
            f"`None` was provided for the limit_duration argument."
            f"This is not an officially supported input, so has been set to {limit_duration}.",
            UserWarning,
            stacklevel=3,
        )

    if warm_up < 0:
        raise ValueError(
            f"`warm_up` must not be negative, but {warm_up} was passed. It is the "
            f"time at which the animation begins, measured from the start of the run."
        )

    if warm_up > limit_duration:
        raise ValueError(
            f"`warm_up` ({warm_up}) is after `limit_duration` ({limit_duration}), "
            f"so the animation window is empty and no frames can be produced. These "
            f"bound the window between them: the animation runs from `warm_up` to "
            f"`limit_duration`."
        )

    # Which point the snapshot grid counts from. Anchoring on `warm_up` puts the first
    # frame exactly on the boundary; anchoring on the start of the run keeps the frame
    # times a caller would have got without a warm-up, and simply drops the early ones.
    # The two coincide whenever `warm_up` is a multiple of `every_x_time_units`.
    if snapshot_alignment == "warm_up":
        grid_origin = warm_up
    elif snapshot_alignment == "run_start":
        grid_origin = 0
    else:
        raise ValueError(
            f"Invalid snapshot_alignment option provided: '{snapshot_alignment}'. "
            f"Valid options are: 'warm_up' (snapshots start exactly at `warm_up`) and "
            f"'run_start' (snapshots stay on the grid running from time 0, and those "
            f"before `warm_up` are dropped)."
        )

    # Snapshot rows: for every snapshot time, the most recent event of each entity
    # present at that moment, ranked and capped. Two interchangeable implementations.
    snapshot_kwargs = dict(
        warm_up=warm_up,
        limit_duration=limit_duration,
        every_x_time_units=every_x_time_units,
        grid_origin=grid_origin,
        step_snapshot_max=step_snapshot_max,
        time_col_name=time_col_name,
        entity_col_name=entity_col_name,
        event_type_col_name=event_type_col_name,
        event_col_name=event_col_name,
    )
    if engine == "numpy" and not _numpy_engine_is_exact_for(
        event_log, entity_col_name, event_col_name
    ):
        engine = "pandas"
    if engine == "pandas":
        full_entity_df = _snapshot_rows_pandas(
            event_log, pivoted_log, caps, **snapshot_kwargs
        )
    else:
        full_entity_df = _snapshot_rows_numpy(
            event_log, pivoted_log, caps, **snapshot_kwargs
        )

    if debug_mode:
        print(
            f"Snapshot rows built ({engine} engine) {time.strftime('%H:%M:%S', time.localtime())}"
        )

    # For each surviving row, how many *consecutive* snapshots immediately before it
    # was this entity present (per `arrival`/`depart`) but dropped by the
    # `step_snapshot_max` cap above - i.e. genuinely hidden, not just absent. Used by
    # `generate_animation_df`'s `step_snapshot_reveal_pop_in` to stop a long-hidden
    # entity animating in from the top-left of the plot the moment it becomes
    # individually visible again, the same way it already would for a genuine new
    # arrival - which is `0` here, and left alone.
    #
    # A gap in an entity's own *surviving, individually-rendered* rows only ever
    # means "capped out": the snapshot loop above places a row for every entity
    # that is both present and within the cap, and appends an all-NaN placeholder
    # row for an otherwise-empty snapshot, so every grid snapshot has *some* row -
    # a real entity's absence from `full_entity_df` at a snapshot it was present
    # for is only ever the cap's doing.
    #
    # "Individually-rendered" excludes the boundary row (`rank == cap + 1` for that
    # event, marked by a non-null `additional` here already) - `generate_animation_df`
    # relabels that row's entity id to a stable synthetic overflow id before
    # drawing it, so an entity playing that role never has *its own* id rendered,
    # even though its row survives in this dataframe. Left in the continuity chain,
    # a boundary-role entity that later becomes individually visible would wrongly
    # look continuous (no gap) and so miss out on a phantom, despite its own icon
    # appearing on screen for the first time exactly like any other reveal.
    grid = np.sort(full_entity_df["snapshot_time"].dropna().unique())
    grid_idx = pd.Series(np.arange(len(grid)), index=grid)

    arrival_grid_idx = pivoted_log.set_index(entity_col_name)["arrival"].apply(
        lambda a: np.searchsorted(grid, a, side="left")
    )

    real_rows = full_entity_df[full_entity_df[entity_col_name].notna()]
    if "additional" in full_entity_df.columns:
        chain_rows = real_rows[real_rows["additional"].isna()]
    else:
        chain_rows = real_rows
    chain_rows = chain_rows.sort_values([entity_col_name, "snapshot_time"])

    cur_grid_idx = chain_rows["snapshot_time"].map(grid_idx)
    prev_grid_idx = cur_grid_idx.groupby(chain_rows[entity_col_name]).shift(1)

    is_first_surviving_row = prev_grid_idx.isna()
    baseline_grid_idx = chain_rows[entity_col_name].map(arrival_grid_idx)
    hidden_run_before = np.where(
        is_first_surviving_row,
        cur_grid_idx - baseline_grid_idx,
        cur_grid_idx - prev_grid_idx - 1,
    )

    # Boundary rows are left at `0` - moot regardless, since
    # `step_snapshot_reveal_pop_in` excludes them from phantom eligibility anyway
    # (they already have their own stable-id fix for this same problem).
    full_entity_df["hidden_run_before"] = 0
    full_entity_df.loc[chain_rows.index, "hidden_run_before"] = np.clip(
        hidden_run_before, 0, None
    ).astype(int)

    if debug_mode:
        print(
            f"Snapshot df concatenation complete at {time.strftime('%H:%M:%S', time.localtime())}"
        )

    if save_intermediate_outputs is not False:
        event_log.to_csv(path_or_buf=f"{extra_path}_0_event_log.csv", index=True)
        pivoted_log.to_csv(path_or_buf=f"{extra_path}_1_pivoted_log.csv", index=True)
        full_entity_df.to_csv(
            path_or_buf=f"{extra_path}_2_full_entity_df.csv", index=True
        )

    # Add a final exit step for each entity

    # This is helpful as it ensures all entities are visually seen to exit rather than
    # just disappearing after their final step

    # It makes it easier to track the split of people going on to an optional step when
    # this step is at the end of the pathway

    # First, get the last step for every single entity
    final_step = (
        full_entity_df.sort_values([entity_col_name, "snapshot_time"], ascending=True)
        .groupby(entity_col_name)
        .tail(1)
        .copy()
    )

    # Propose their 'exit' time
    final_step["snapshot_time"] = final_step["snapshot_time"] + every_x_time_units
    final_step[event_col_name] = "depart"

    # This is a straight copy of each entity's last surviving row, so it would
    # otherwise carry that row's `hidden_run_before` forward unchanged. If that row
    # was itself a reveal (hidden_run_before > 0), the copy would spuriously look
    # like a *second* reveal right before this synthetic exit snapshot, even though
    # the entity was already individually visible the snapshot before - there is no
    # real gap here to pop in from.
    final_step["hidden_run_before"] = 0

    # Only keep rows for people whose exit step will happen *before* the simulation end
    final_step = final_step[final_step["snapshot_time"] <= (limit_duration)]

    # Change the event_type of the final step to more accurately reflect what it is.
    # This must use the caller's event type column - writing to a literal "event_type"
    # creates a second, mostly-empty type column when a custom name is in use.
    final_step[event_type_col_name] = "exit"

    full_entity_df = pd.concat([full_entity_df, final_step], ignore_index=True)

    # We no longer need this dataframe as we have concatenated it to our main dataframe, so
    # delete it and clear up the memory it was using asap
    del final_step

    return (
        full_entity_df.sort_values(["snapshot_time", event_col_name])
        .reset_index(drop=True)
        .dropna(axis=1, how="all")
    )


@_enforce_int_params(
    [
        "step_snapshot_max",
        "gap_between_entities",
        "gap_between_resources",
        "gap_between_resource_rows",
        "gap_between_queue_rows",
    ]
)
def generate_animation_df(
    full_entity_df: pd.DataFrame,
    event_position_df: pd.DataFrame,
    wrap_queues_at: int | None = 20,
    wrap_resources_at: int | None = 20,
    step_snapshot_max: int = 60,
    step_snapshot_max_overrides: dict | None = None,
    gap_between_entities: int = 10,
    gap_between_resources: int = 10,
    gap_between_resource_rows: int = 30,
    gap_between_queue_rows: int = 30,
    queue_direction: QueueDirection = "left",
    time_col_name: str = "time",
    entity_col_name: str = "entity_id",
    event_type_col_name: str = "event_type",
    event_col_name: str = "event",
    resource_col_name: str = "resource_id",
    debug_mode: bool = False,
    custom_entity_icon_list: list[str] | None = None,
    include_fun_emojis: bool = False,
    entity_icon_by: str | None = None,
    entity_icon_map: dict | None = None,
    save_intermediate_outputs: bool | str | None = False,
    minimize_output_df=_UNSET,
    run_col_name: str | None = "auto",
    step_snapshot_limit_gauges=False,
    gauge_segments: int = 10,
    gauge_max_override: float | None = None,
    step_snapshot_reveal_pop_in: bool = False,
    spawn_in_from_arrival: bool = True,
):
    """
    Generate a DataFrame for animation purposes by adding position information to entity data.

    This function takes entity event data and adds positional information for visualization,
    handling both queuing and resource use events.

    Parameters
    ----------
    full_entity_df : pd.DataFrame
        Output of reshape_for_animation(), containing entity event data.
    event_position_df : pd.DataFrame
        DataFrame with columns 'event', 'x', and 'y', specifying initial positions for each event type.
    wrap_queues_at : int, optional
        Number of entities in a queue before wrapping to a new row (default is 20).
    wrap_resources_at : int, optional
        Number of resources to show before wrapping to a new row (default is 20).
    step_snapshot_max : int, optional
        Maximum number of patients to show in each snapshot (default is 60). Acts as
        the fallback for any event not named in `step_snapshot_max_overrides`. Must
        match the value passed to `reshape_for_animations`.
    step_snapshot_max_overrides : dict, optional
        A mapping of event name to a per-event `step_snapshot_max`, used here to
        place the `+ n more` overflow label. Must match what was passed to
        `reshape_for_animations`, which is where the row-shedding actually happens.
        Default `None`.
    gap_between_entities : int, optional
        Horizontal spacing between entities in pixels (default is 10).
    gap_between_resources : int, optional
        Horizontal spacing between resources in pixels (default is 10).
    gap_between_queue_rows : int, optional
        Vertical spacing between rows in pixels (default is 30).
    gap_between_resource_rows : int, optional
        Vertical spacing between rows in pixels (default is 30).
    queue_direction : {"left", "right"}, default="left"
        Which way queues (and rows of resources) build out from their anchor.
        "left" (the default, and byte-identical to previous versions) stacks
        entities up to the left of the anchor `x`, so the anchor is the front
        of the queue / bottom-right corner. "right" mirrors this - the anchor
        becomes the bottom-left corner and the queue extends rightwards, which
        suits entity emojis that face right. Overridden per event by a
        `direction` column on `event_position_df` where one is present.
    time_col_name : str, default="time"
        Name of the column in `event_log` that contains the timestamp of each event.
        Timestamps should represent the number of time units since the simulation began.
    entity_col_name : str, default="entity_id"
        Name of the column in `event_log` that contains the unique identifier for each entity
        (e.g., "entity_id", "entity", "patient", "patient_id", "customer", "ID").
    event_type_col_name : str, default="event_type"
        Name of the column in `event_log` that specifies the category of the event.
        Supported event types include 'arrival_departure', 'resource_use',
        'resource_use_end', and 'queue'.
    resource_col_name : str, default="resource_id"
        Name of the column for the resource identifier. Used for 'resource_use' events.
    event_col_name : str, default="event"
        Name of the column in `event_log` that specifies the actual event that occurred.
    debug_mode : bool, optional
        If True, print debug information during processing (default is False).
    custom_entity_icon_list : list, optional
        If provided, will be used as the list for entity icons. Once the end of the list is reached,
        it will loop back around to the beginning (so e.g. if a list of 8 icons is provided, entities
        1 to 8 will use the provided emoji list, and then entity 9 will use the same icon as entity 1,
        and so on.)
    include_fun_emojis : bool, default=False
        If True, include the more 'fun' emojis, such as Santa Claus. Ignored if a custom entity icon list
        is passed.
    entity_icon_by : str, optional
        Name of a column on `full_entity_df` - typically one carried straight
        through from your event log, such as 'priority' or 'pathway' - whose value
        picks the entity's icon via `entity_icon_map`. Must be given together with
        `entity_icon_map`. Default `None`.

        Resolved per snapshot, like `entity_colour_by` on `generate_animation`: each
        row uses the value on the entity's latest event at that snapshot, so an
        entity whose value changes mid-journey changes icon at that point. This also
        means the column has to be logged on every event of the entity's journey, not
        only at arrival - on a row where it is missing (NaN) the entity shows its
        normal icon instead.
    entity_icon_map : dict, optional
        Maps values of `entity_icon_by` to the icon to show for them, e.g.
        ``{1: "!!", 2: "!"}``. A value that is missing or not in the map keeps the
        entity's normal icon (from `custom_entity_icon_list`, or the default list),
        so a partial map acts as an override for just the values you care about.
        Keys must equal the column's values: an integer key matches a float value
        (``1`` matches ``1.0``), but a string key ``"1"`` does not match either. A
        key that matches no value in the data raises a `UserWarning`. The values are
        whatever `entity_icon_font` expects - emoji by default, or codepoints /
        ligature names when an icon font is in use. The `+ n more` / gauge overflow
        label is never replaced.
    save_intermediate_outputs: bool or str, optional
        For debugging purposes.
        If True or a string, output a series of csvs with intermediate transformed dataframes.
        If a string is passed, this will be interpreted as the path to prefix the dataframes with.
        Default is False.
    minimize_output_df: bool, optional
        .. deprecated::
            This parameter has never had any effect and is ignored. All columns are
            retained regardless of the value passed. Passing it emits a
            DeprecationWarning. Column dropping is planned for vidigi 3.0.
    run_col_name : str or None, optional
        Name of the column identifying which simulation run (replication) each row
        belongs to, used to reject data containing more than one replication.
        Default is "auto", which looks for a column named (case-insensitively) one of
        'run', 'run_number', 'replication', 'rep' or 'run_id'. Pass an explicit column
        name to override the search, or `None` to disable the check.
    step_snapshot_limit_gauges: bool, optional
        If True, replaces the text '+ x more' with a gauge. The upper limit of the gauge is set
        by the maximum queue length observed across the simulation.
    step_snapshot_reveal_pop_in : bool, default=False
        If True, an entity that re-appears as an individually-drawn icon after being
        hidden by `step_snapshot_max` "pops in" at its queue position instead of
        visibly flying in from the top-left of the plot - the same top-left fly-in a
        brand new point always gets from Plotly when it first enters a frame's
        `text` trace. Works by inserting one invisible phantom row (a zero-width
        space) for that entity at the snapshot immediately before the reveal, so the
        point already exists - just invisibly - by the time the real icon appears; it
        then only needs a content swap, not a position transition, so there is
        nothing left for Plotly to animate as movement.

        A genuine new arrival is never affected - only entities that were already
        present but suppressed by the cap (see `hidden_run_before` on
        `reshape_for_animations`'s output) get a phantom, so arrivals still fly in,
        which is usually the clearer visual cue for "joining the system". The
        `+ N more` overflow row is also unaffected - it already has its own
        stable-identity fix for this same problem.

        Costs exactly one extra row per reveal (not per entity hidden, and not per
        snapshot an entity spends hidden). Requires `reshape_for_animations`'s
        `hidden_run_before` column; a `full_entity_df` built by hand without it
        makes this a silent no-op rather than an error, the same way a missing
        `opacity` column is handled elsewhere in the pipeline.

        Hover text is **not** blanked on phantom rows - since they are invisible and
        zero-width, hovering one precisely is unlikely, and doing so would only show
        accurate (if one-snapshot-early) data for the entity about to appear. An
        `entity_annotation_by` label, which unlike hover is always visibly rendered,
        *is* blanked on phantom rows by `generate_animation`.

        The default `False` is a verified no-op - output is byte-identical to
        omitting the argument. **This default is planned to change to `True` at the
        next major version (3.0)**, since "pop in" is closer to correct than
        "fly in" for a reveal; pass it explicitly either way to pin your animation's
        behaviour across that release.
    spawn_in_from_arrival : bool, default=True
        When True (the default), a genuinely new entity glides into the animation
        from the `event_position_df` anchor named `"arrival"` instead of flying in
        from the plot's top-left corner (the default Plotly behaviour for any point
        new to a frame's `text` trace - see `step_snapshot_reveal_pop_in`). This is
        the arrival-side mirror of how the synthetic `depart` step makes an exit
        land at a chosen anchor. Pass `False` to restore the pre-2.0.0 top-left
        fly-in.

        Works by inserting, for each such entity, a visible row at the arrival
        anchor one snapshot before its first real position (so Plotly animates it
        moving from there) plus one invisible phantom row (a zero-width space) the
        snapshot before that (so the spawn row itself has nothing to fly in from).
        The synthetic rows land on existing snapshot slots, so no new frames are
        created.

        Only entities that arrive at least two snapshots after the animation window
        opens are affected - an entity already present when the window opens has no
        earlier slot to spawn from and keeps the top-left fly-in. An entity that
        arrives straight into an over-cap queue (represented by the `+ N more`
        overflow row rather than drawn individually) is likewise unaffected until it
        emerges, at which point it is a reveal handled by
        `step_snapshot_reveal_pop_in`, not an arrival.

        Requires an `event_position_df` row with `event == "arrival"` and
        `reshape_for_animations`'s `hidden_run_before` column; without either this
        is a silent no-op, so a layout that never positioned `"arrival"` is
        unaffected. Independent of `step_snapshot_reveal_pop_in` - both may be set.
        Express backend only (the `go` backend always behaves as `False`).

    Returns
    -------
    pd.DataFrame
        A DataFrame with added columns for x and y positions, and icons for each entity.

    Notes
    -----
    - **This function positions a single replication only.** Data containing more than
      one run is rejected with a `ValueError`. The run column survives
      `reshape_for_animations`, so a multi-replication log is caught here as well as
      there.
    - The function handles both queuing and resource use events differently.
    - It assigns unique icons to entities for visualization. Pass `entity_icon_by` and
      `entity_icon_map` to override those icons for particular values of a column
      (e.g. a high-priority icon) without editing the output by hand.
    - Queues can be wrapped to multiple rows if they exceed a specified length.
    - The function adds a visual indicator for additional entities when exceeding the snapshot limit.
    - If an event is ever an entity's most-recently-logged step at a rendered snapshot
      but has no matching row in `event_position_df`, that entity is silently dropped
      from the frame instead of drawn (it reappears once a positioned event takes
      over). This function warns automatically when that happens - it only checks
      events actually selected for rendering, so an event that is always simultaneous
      with (and so superseded by) its successor, and therefore never rendered, does not
      trigger it.

    TODO
    ----
    - Write a test to ensure that no entity ID appears in multiple places at a single time unit.
    """

    # The run column survives reshape_for_animations, so a multi-replication log that
    # reached this far - for instance by calling the three pipeline steps by hand - is
    # still caught here rather than being positioned into a blended animation.
    _check_single_run(
        full_entity_df, run_col_name=run_col_name, frame_arg="full_entity_df"
    )

    if (entity_icon_by is None) != (entity_icon_map is None):
        raise ValueError(
            "`entity_icon_by` and `entity_icon_map` must be passed together: the "
            "first names the column to read, the second says which icon each of its "
            f"values gets. Got entity_icon_by={entity_icon_by!r}, "
            f"entity_icon_map={entity_icon_map!r}."
        )

    if entity_icon_by is not None and entity_icon_by not in full_entity_df.columns:
        raise ValueError(
            f"`entity_icon_by='{entity_icon_by}'` is not a column on `full_entity_df`. "
            f"Available columns: "
            f"{sorted(str(c) for c in full_entity_df.columns)}. "
            f"This is usually a column carried straight through from your event log "
            f"(e.g. 'priority', 'pathway'). If it is on your event log, it is only on "
            f"rows that are never drawn - typically arrival rows, which are never an "
            f"entity's latest event at a snapshot. Log it on every event, or use "
            f"`EventLogger(entity_attributes=['{entity_icon_by}'])` to carry it onto "
            f"later rows."
        )

    # A duplicated event in `event_position_df` fans every snapshot of that event
    # out to multiple positions on the merge below; identical coordinates for
    # different events collapse two steps onto one spot. Neither is ever intended,
    # so warn - handling a hand-built frame, a list of dicts or a dict of columns.
    _warn_on_duplicate_event_positions(
        event_position_df, event_col_name=event_col_name, stacklevel=3
    )

    # Per-event snapshot caps. The row-shedding already happened in
    # `reshape_for_animations`; here `caps` only feeds the `+ n more` label placement
    # below. No `valid_events` check - `reshape_for_animations` already warned about
    # unknown keys on the usual `animate_activity_log` path, and a duplicate warning
    # would be noise.
    caps = _resolve_step_snapshot_overrides(step_snapshot_max_overrides)

    if save_intermediate_outputs is not False:
        if isinstance(save_intermediate_outputs, str):
            extra_path = save_intermediate_outputs
        else:
            extra_path = ""

    # `wrap_queues_at=None` means "do not wrap", which is handled further down. Only
    # check the multiple when wrapping is actually in use - for the scalar cap and
    # each per-event override alike.
    if wrap_queues_at is not None:
        if step_snapshot_max % wrap_queues_at != 0:
            warnings.warn(
                "`step_snapshot_max` is not a multiple of `wrap_queues_at`."
                "The animation will display better if this is resolved.",
                UserWarning,
                stacklevel=3,
            )
        off_grid = sorted(
            event for event, cap in caps.items() if cap % wrap_queues_at != 0
        )
        if off_grid:
            listed = ", ".join(repr(event) for event in off_grid)
            warnings.warn(
                f"`step_snapshot_max_overrides` values for {listed} are not multiples "
                f"of `wrap_queues_at`. The animation will display better if this is "
                f"resolved.",
                UserWarning,
                stacklevel=3,
            )

    if debug_mode:
        print(
            f"Placement dataframe started construction at {time.strftime('%H:%M:%S', time.localtime())}"
        )

    # Note: this function does NOT filter to a single replication - it cannot, as the
    # snapshotting has already happened by this point. A multi-replication log is
    # rejected up front by the `_check_single_run` call above and in
    # `reshape_for_animations`.

    # 29/09/2025 - consider removing as this is already done in reshape_for_animation function
    # (though method is very slightly different, but should achieve the same output)
    # Order entities within event/time unit to determine their eventual position in the line
    full_entity_df["rank"] = full_entity_df.groupby([event_col_name, "snapshot_time"])[
        "snapshot_time"
    ].rank(method="first")

    full_entity_df_plus_pos = full_entity_df.merge(
        event_position_df, on=event_col_name, how="left"
    ).sort_values([event_col_name, "snapshot_time", time_col_name])

    _warn_on_unpositioned_rendered_events(
        full_entity_df_plus_pos,
        entity_col_name=entity_col_name,
        event_col_name=event_col_name,
    )

    # Separate the empty snapshots from the entity data
    # We can identify them as rows where the entity ID is null.
    empty_snapshots = full_entity_df_plus_pos[
        full_entity_df_plus_pos[entity_col_name].isnull()
    ].copy()

    # Then a non-null entity name will be a row where an entity is tracked
    entity_data = full_entity_df_plus_pos[
        full_entity_df_plus_pos[entity_col_name].notnull()
    ].copy()

    if save_intermediate_outputs is not False:
        empty_snapshots.to_csv(
            path_or_buf=f"{extra_path}_3_empty_snapshots.csv", index=True
        )
        entity_data.to_csv(path_or_buf=f"{extra_path}_4_entity_data.csv", index=True)

    # Determine the position for any resource use steps
    resource_use = entity_data[
        entity_data[event_type_col_name] == "resource_use"
    ].copy()
    # resource_use['y_final'] =  resource_use['y']

    if len(resource_use) > 0:
        resource_use = resource_use.rename(columns={"y": "y_final"})
        # -1 builds the row leftwards from the anchor (the historic behaviour),
        # +1 builds it rightwards. Resolved per row from a `direction` column
        # where present, otherwise from the animation-wide `queue_direction`.
        sign_r = _resolve_direction_sign(resource_use, queue_direction)
        resource_use["x_final"] = (
            resource_use["x"]
            + sign_r * resource_use[resource_col_name] * gap_between_resources
        )

        # If we want resources to wrap at a certain queue length, do this here
        # They'll wrap at the defined point and then the queue will start expanding upwards
        # from the starting row
        if wrap_resources_at is not None:
            resource_use["row"] = np.floor(
                (resource_use[resource_col_name] - 1) / (wrap_resources_at)
            )

            resource_use["x_final"] = (
                resource_use["x_final"]
                - sign_r
                * (wrap_resources_at * resource_use["row"] * gap_between_resources)
                - sign_r * gap_between_resources
            )

            resource_use["y_final"] = resource_use["y_final"] + (
                resource_use["row"] * gap_between_resource_rows
            )

    # Determine the position for any queuing steps
    queues = entity_data[entity_data[event_type_col_name] == "queue"].copy()

    # queues['y_final'] =  queues['y']
    queues = queues.rename(columns={"y": "y_final"})
    # -1 builds the queue leftwards from the anchor (the historic behaviour, where
    # the anchor is the front of the queue), +1 builds it rightwards (the anchor
    # becomes the bottom-left corner). Resolved per row from a `direction` column
    # where present, otherwise from the animation-wide `queue_direction`.
    sign = _resolve_direction_sign(queues, queue_direction)
    queues["x_final"] = queues["x"] + sign * queues["rank"] * gap_between_entities

    # If we want people to wrap at a certain queue length, do this here
    # They'll wrap at the defined point and then the queue will start expanding upwards
    # from the starting row
    if wrap_queues_at is not None:
        queues["row"] = np.floor((queues["rank"] - 1) / (wrap_queues_at))

        queues["x_final"] = (
            queues["x_final"]
            - sign * (wrap_queues_at * queues["row"] * gap_between_entities)
            - sign * gap_between_entities
        )

        queues["y_final"] = queues["y_final"] + (queues["row"] * gap_between_queue_rows)

    # Nudge the overflow row's "+ x more" label towards the middle of the queue row so it
    # does not sit flush against the front of the queue. With no wrapping there is no row
    # to centre it within, so it stays where its rank puts it.
    # np.where evaluates both branches, so the division must be guarded rather than
    # relying on the condition to short-circuit it.
    if wrap_queues_at is not None:
        # The overflow row sits at rank `cap + 1`, where `cap` is this event's
        # per-event override or the scalar `step_snapshot_max`.
        overflow_rank = queues[event_col_name].map(caps).fillna(step_snapshot_max) + 1
        queues["x_final"] = np.where(
            queues["rank"] != overflow_rank.to_numpy(),
            queues["x_final"],
            queues["x_final"]
            + sign.to_numpy() * (gap_between_entities * (wrap_queues_at / 2)),
        )

    # Deal with the exit steps
    exit_steps = entity_data[entity_data[event_type_col_name] == "exit"].copy()
    exit_steps["x_final"] = exit_steps["x"]
    exit_steps["y_final"] = exit_steps["y"]

    if save_intermediate_outputs is not False:
        resource_use.to_csv(
            path_or_buf=f"{extra_path}_5_resource_use_steps.csv", index=True
        )
        queues.to_csv(path_or_buf=f"{extra_path}_6_queues.csv", index=True)
        exit_steps.to_csv(path_or_buf=f"{extra_path}_7_exit_steps.csv", index=True)

    # Handle any additional steps
    other = entity_data[
        ~(entity_data[event_type_col_name].isin(["queue", "resource_use", "exit"]))
    ].copy()
    other["x_final"] = other["x"]
    other["y_final"] = other["y"]

    if len(resource_use) > 0:
        processed_entities_df = pd.concat(
            [queues, resource_use, exit_steps, other], ignore_index=True
        )
        del resource_use, queues, exit_steps
    else:
        processed_entities_df = pd.concat(
            [queues, exit_steps, other], ignore_index=True
        )
        del queues, exit_steps

    # Add the empty snapshots back into the main dataframe
    full_entity_df_plus_pos = pd.concat(
        [processed_entities_df, empty_snapshots], ignore_index=True
    )

    if debug_mode:
        print(
            f"Placement dataframe finished construction at {time.strftime('%H:%M:%S', time.localtime())}"
        )

    # full_patient_df_plus_pos['icon'] = '🙍'

    # TODO: Add warnings if duplicates are found (because in theory they shouldn't be)
    individual_entities = (
        full_entity_df[entity_col_name].drop_duplicates().sort_values()
    )

    # Recommend https://emojipedia.org/ for finding emojis to add to list
    # note that best compatibility across systems can be achieved by using
    # emojis from v12.0 and below - Windows 10 got no more updates after that point

    if custom_entity_icon_list is None:
        icon_list = [
            "🧔🏼",
            "👨🏿‍🦯",
            "👨🏻‍🦰",
            "🧑🏻",
            "👩🏿‍🦱",
            "🤰",
            "👳🏽",
            "👩🏼‍🦳",
            "👨🏿‍🦳",
            "👩🏼‍🦱",
            "🧍🏽‍♀️",
            "👨🏼‍🔬",
            "👩🏻‍🦰",
            "🧕🏿",
            "👨🏼‍🦽",
            "👴🏾",
            "👨🏼‍🦱",
            "👷🏾",
            "👧🏿",
            "🙎🏼‍♂️",
            "👩🏻‍🦲",
            "🧔🏾",
            "🧕🏻",
            "👨🏾‍🎓",
            "👨🏾‍🦲",
            "👨🏿‍🦰",
            "🙍🏼‍♂️",
            "🙋🏾‍♀️",
            "👩🏻‍🔧",
            "👨🏿‍🦽",
            "👩🏼‍🦳",
            "👩🏼‍🦼",
            "🙋🏽‍♂️",
            "👩🏿‍🎓",
            "👴🏻",
            "🤷🏻‍♀️",
            "👶🏾",
            "👨🏻‍✈️",
            "🙎🏿‍♀️",
            "👶🏻",
            "👴🏿",
            "👨🏻‍🦳",
            "👩🏽",
            "👩🏽‍🦳",
            "🧍🏼‍♂️",
            "👩🏽‍🎓",
            "👱🏻‍♀️",
            "👲🏼",
            "🧕🏾",
            "👨🏻‍🦯",
            "🧔🏿",
            "👳🏿",
            "🤦🏻‍♂️",
            "👩🏽‍🦰",
            "👨🏼‍✈️",
            "👨🏾‍🦲",
            "🧍🏾‍♂️",
            "👧🏼",
            "🤷🏿‍♂️",
            "👨🏿‍🔧",
            "👱🏾‍♂️",
            "👨🏼‍🎓",
            "👵🏼",
            "🤵🏿",
            "🤦🏾‍♀️",
            "👳🏻",
            "🙋🏼‍♂️",
            "👩🏻‍🎓",
            "👩🏼‍🌾",
            "👩🏾‍🔬",
            "👩🏿‍✈️",
            "👵🏿",
            "🤵🏻",
            "🤰",
        ]

        if include_fun_emojis:
            additional_fun_icon_list = [
                "🎅🏼",
                "👽",
                "🤸",
                "🧜",
                "🏇",
                "🧟",
                "🧞",
                "🧚",
                "🧙",
                "🦹",
                "🦸",
            ]

            icon_list.extend(additional_fun_icon_list)
    else:
        icon_list = custom_entity_icon_list.copy()

    full_icon_list = icon_list * int(np.ceil(len(individual_entities) / len(icon_list)))

    full_icon_list = full_icon_list[0 : len(individual_entities)]

    full_entity_df_plus_pos = full_entity_df_plus_pos.merge(
        pd.DataFrame(
            {
                entity_col_name: list(individual_entities),
                "icon": full_icon_list,
            }
        ),
        on=entity_col_name,
    )

    # `entity_icon_by` / `entity_icon_map`: override the base icon per row, by that
    # row's value in the named column. Done straight after the base icon is merged
    # on, and before the overflow / phantom / spawn blocks below, so each of those
    # sees the final icon: overflow rows are rewritten to `+ n more` / a gauge
    # afterwards (so the map can never replace them - which is why this must stay
    # ahead of that block), phantom rows are overwritten with `PHANTOM_ICON`, and a
    # spawn row copies its entity's first drawn row, so it arrives already wearing
    # the mapped icon. A missing or unmapped value maps to NaN and keeps the base
    # icon via `fillna`.
    if entity_icon_by is not None:
        _icon_by_values = full_entity_df_plus_pos[entity_icon_by]

        _unmatched_keys = [
            key for key in entity_icon_map if not (_icon_by_values == key).any()
        ]
        if _unmatched_keys:
            _present = list(_icon_by_values.dropna().unique())
            _shown = ", ".join(repr(v) for v in _present[:10])
            if len(_present) > 10:
                _shown += ", ..."
            warnings.warn(
                f"`entity_icon_map` keys {_unmatched_keys!r} match no value of "
                f"`entity_icon_by='{entity_icon_by}'` in the animated window, so "
                f"they have no effect. Values present: [{_shown}]. Keys must "
                f"equal the column's values - e.g. the string '1' does not match "
                f"the number 1.",
                UserWarning,
                stacklevel=3,
            )

        full_entity_df_plus_pos["icon"] = _icon_by_values.map(entity_icon_map).fillna(
            full_entity_df_plus_pos["icon"]
        )

    if "additional" in full_entity_df_plus_pos.columns:
        exceeded_snapshot_limit = full_entity_df_plus_pos[
            full_entity_df_plus_pos["additional"].notna()
        ].copy()

        if step_snapshot_limit_gauges:
            # Calculate the maximum queue length seen at any step across the whole animation
            # This will be used to calculate the upper limit of the gauges across all steps
            # so there is a consistent length that they can be used to compare across
            max_count = max(exceeded_snapshot_limit["additional"])

            # If this event's snapshot cap is very low, we don't want to display the
            # icon as '+ x more' - we simply want to display it as 'x'. Decided per
            # event from its override (or the scalar `step_snapshot_max`).
            def _display_fig_string(event):
                cap = caps.get(event, step_snapshot_max)
                return "raw" if cap <= 1 else "more"

            # Update the icon column conditionally
            exceeded_snapshot_limit["icon"] = exceeded_snapshot_limit.apply(
                lambda row: ascii_queue_icon(
                    icon=row["icon"],
                    count=row["additional"],
                    max_count=(
                        max_count if gauge_max_override is None else gauge_max_override
                    ),
                    bar_length=gauge_segments,
                    display_count_as_fig=True,
                    count_string_format=_display_fig_string(row[event_col_name]),
                ),
                axis=1,
            )

        else:
            exceeded_snapshot_limit["icon"] = exceeded_snapshot_limit[
                "additional"
            ].apply(lambda x: f"+ {int(x):5d} more")

        # 29/09/25 We will replace the entity_id of any instance where we have a bar or
        # text string indicating excess queues with a consistent ID for that particular event.
        # This prevents these icons from 'flying in' each time a new individual enters the
        # animation, making the animation more stable-looking and visually pleasing.
        exceeded_snapshot_limit[entity_col_name] = exceeded_snapshot_limit[
            event_col_name
        ].apply(_event_to_icon_id)

        full_entity_df_plus_pos = pd.concat(
            [
                full_entity_df_plus_pos[full_entity_df_plus_pos["additional"].isna()],
                exceeded_snapshot_limit,
            ],
            ignore_index=True,
        )

    # `step_snapshot_reveal_pop_in`: give a reveal (an entity that was hidden by
    # `step_snapshot_max` and has just re-emerged as an individually-drawn icon) a
    # phantom row one snapshot earlier, at the same position, carrying an invisible
    # `PHANTOM_ICON`. The point then already exists - just invisibly - when
    # the real icon appears, so Plotly only has a content swap to do, not a position
    # transition, and the entity pops in rather than flying in from the plot's
    # top-left the way any point new to a frame's `text` trace otherwise would (see
    # the `step_snapshot_reveal_pop_in` docstring for the full mechanism). Mirrors
    # the overflow-row handling just above, which solves the exact same problem for
    # the '+ N more' label via a different mechanism (a stable synthetic id, since
    # unlike a reveal that label exists in every frame, just under different names).
    if step_snapshot_reveal_pop_in:
        # Always added when the flag is on, whether or not any reveal actually
        # occurs in this particular animation, so downstream code can rely on the
        # column's presence rather than on there having been a reveal.
        full_entity_df_plus_pos["_phantom"] = False

        if "hidden_run_before" in full_entity_df_plus_pos.columns:
            if "additional" in full_entity_df_plus_pos.columns:
                # The overflow row already has its own stable-id fix for this same
                # problem (see above) - excluded here so it doesn't also get a
                # phantom, which would be redundant at best.
                _not_overflow = full_entity_df_plus_pos["additional"].isna()
            else:
                _not_overflow = pd.Series(True, index=full_entity_df_plus_pos.index)

            _reveal_mask = (
                (full_entity_df_plus_pos["hidden_run_before"] >= 1)
                & _not_overflow
                & full_entity_df_plus_pos[entity_col_name].notna()
            )

            if _reveal_mask.any():
                _grid = np.sort(
                    full_entity_df_plus_pos["snapshot_time"].dropna().unique()
                )
                _grid_pos = pd.Series(np.arange(len(_grid)), index=_grid)

                _reveal_rows = full_entity_df_plus_pos.loc[_reveal_mask].copy()
                _reveal_grid_idx = _reveal_rows["snapshot_time"].map(_grid_pos)

                # A reveal at the very first grid slot has no preceding slot to pop
                # in from - nothing to do for it. This can only happen for an
                # entity whose very first drawn row is already a "reveal", e.g. it
                # was already mid-queue, beyond the cap, right as the animation
                # window opens.
                _has_lead = (_reveal_grid_idx > 0).to_numpy()
                _reveal_rows = _reveal_rows[_has_lead]
                _reveal_grid_idx = _reveal_grid_idx[_has_lead]

                if len(_reveal_rows):
                    _phantom_rows = _reveal_rows.copy()
                    _phantom_rows["snapshot_time"] = _grid[
                        (_reveal_grid_idx - 1).to_numpy()
                    ]
                    _phantom_rows["icon"] = PHANTOM_ICON
                    _phantom_rows["_phantom"] = True

                    full_entity_df_plus_pos = pd.concat(
                        [full_entity_df_plus_pos, _phantom_rows], ignore_index=True
                    )

    # `spawn_in_from_arrival`: the arrival-side mirror of the synthetic `depart`
    # step. A genuinely new entity otherwise flies in from the plot's top-left the
    # first frame it is drawn (the same Plotly `text`-trace behaviour the reveal
    # phantom above fixes). When this is on and `event_position_df` names an
    # `"arrival"` anchor, give each new entity a visible row at that anchor one
    # snapshot before its first real position - so Plotly animates it moving from
    # there - plus an invisible `PHANTOM_ICON` phantom the snapshot before that, so
    # the spawn row itself has nothing to fly in from. Both land on existing
    # snapshot slots, so no frames are added.
    if spawn_in_from_arrival:
        if "_phantom" not in full_entity_df_plus_pos.columns:
            full_entity_df_plus_pos["_phantom"] = False

        _arrival_anchor = event_position_df[
            event_position_df[event_col_name] == "arrival"
        ]

        if (
            len(_arrival_anchor)
            and _arrival_anchor[["x", "y"]].notna().to_numpy().all()
            and "hidden_run_before" in full_entity_df_plus_pos.columns
        ):
            _x_arrival = _arrival_anchor["x"].iloc[0]
            _y_arrival = _arrival_anchor["y"].iloc[0]

            if "additional" in full_entity_df_plus_pos.columns:
                _not_overflow = full_entity_df_plus_pos["additional"].isna()
            else:
                _not_overflow = pd.Series(True, index=full_entity_df_plus_pos.index)

            # Individually-drawn rows under an entity's own id (the overflow /
            # boundary row carries a synthetic id and `additional`, and the
            # phantom rows just added above are excluded so they cannot be picked
            # as an entity's "first" row).
            _drawn_mask = (
                _not_overflow
                & full_entity_df_plus_pos[entity_col_name].notna()
                & (~full_entity_df_plus_pos["_phantom"].fillna(False))
            )

            if _drawn_mask.any():
                _grid = np.sort(
                    full_entity_df_plus_pos["snapshot_time"].dropna().unique()
                )
                _grid_pos = pd.Series(np.arange(len(_grid)), index=_grid)

                _candidates = full_entity_df_plus_pos.loc[_drawn_mask]
                _first_idx = _candidates.groupby(entity_col_name)[
                    "snapshot_time"
                ].idxmin()
                _first_rows = full_entity_df_plus_pos.loc[_first_idx].copy()

                # A genuine new arrival's first drawn row carries
                # `hidden_run_before == 0`; if it is `>= 1` the entity was already
                # present but capped out of view, so its first appearance is a
                # reveal (`step_snapshot_reveal_pop_in`'s job) rather than an
                # arrival, and it gets no spawn row.
                _first_rows = _first_rows[_first_rows["hidden_run_before"] == 0]
                _first_grid_idx = (
                    _first_rows["snapshot_time"].map(_grid_pos).astype(int)
                )

                # Need two free earlier slots: one for the visible spawn row, one
                # for its phantom. An entity already present when the window opens
                # (or one snapshot in) has nowhere to spawn from and keeps the
                # top-left fly-in.
                _has_lead = (_first_grid_idx >= 2).to_numpy()
                _first_rows = _first_rows[_has_lead]
                _first_grid_idx = _first_grid_idx[_has_lead]

                if len(_first_rows):
                    _spawn_rows = _first_rows.copy()
                    _spawn_rows["snapshot_time"] = _grid[
                        (_first_grid_idx - 1).to_numpy()
                    ]
                    _spawn_rows["x_final"] = _x_arrival
                    _spawn_rows["y_final"] = _y_arrival
                    _spawn_rows["_phantom"] = False
                    # Present the row as the arrival step it visually is: sitting
                    # at the arrival anchor, it should resolve its icon flip, hover
                    # text and stage from `"arrival"` - not from the first queue it
                    # was copied from (whose name, "Queue Position", and any
                    # per-event `flip_icons` would otherwise leak onto it).
                    _spawn_rows[event_col_name] = "arrival"
                    _spawn_rows[event_type_col_name] = "arrival_departure"
                    if "label" in _arrival_anchor.columns:
                        _spawn_rows["label"] = _arrival_anchor["label"].iloc[0]

                    # The phantom is the spawn row one snapshot earlier, invisible.
                    _spawn_phantoms = _spawn_rows.copy()
                    _spawn_phantoms["snapshot_time"] = _grid[
                        (_first_grid_idx - 2).to_numpy()
                    ]
                    _spawn_phantoms["icon"] = PHANTOM_ICON
                    _spawn_phantoms["_phantom"] = True

                    full_entity_df_plus_pos = pd.concat(
                        [full_entity_df_plus_pos, _spawn_rows, _spawn_phantoms],
                        ignore_index=True,
                    )

    full_entity_df_plus_pos["opacity"] = 1.0

    full_entity_df_plus_pos = full_entity_df_plus_pos.sort_values(
        [entity_col_name, "snapshot_time"]
    )

    if save_intermediate_outputs is not False:
        individual_entities.to_csv(
            path_or_buf=f"{extra_path}_8_individual_entities.csv", index=True
        )
        full_entity_df_plus_pos.to_csv(
            path_or_buf=f"{extra_path}_9_full_entity_df_plus_pos_all_cols.csv",
            index=True,
        )

    # `minimize_output_df` has never had any effect: the loop that was meant to implement
    # it called .drop() without assigning the result, so every column was retained
    # regardless. Rather than start dropping columns now - which would change the output
    # of every existing caller, including removing `run` - the parameter is deprecated and
    # left inert. Columns will be dropped in 3.0.
    if minimize_output_df is not _UNSET:
        warnings.warn(
            "`minimize_output_df` has never had any effect and is deprecated. It is "
            "currently ignored, and all columns are retained. Column dropping will be "
            "introduced in vidigi 3.0; pass no value to keep the current behaviour.",
            DeprecationWarning,
            stacklevel=3,
        )

    return full_entity_df_plus_pos.dropna(axis=1, how="all")


def ascii_queue_icon(
    icon,
    count,
    max_count,
    filled_char="█",
    empty_char="░",
    bar_length=10,
    count_only=False,
    display_count_as_fig=True,
    count_string_format="more",
):
    """
    Generate an ASCII progress bar string representing the queue length.

    This can optionally be called as part of the generate_animation_df function.

    Alternatively, use that function with step_snapshot_limit_gauges set to False, and then
    call this function on the output of generate_animation_df to allow for finer-grained control
    over the output.

    Parameters
    ----------
    icon: str
        The current icon
    count : int or str
        The current entity count. If `count_only=True` and `count` is a string,
        the string will be returned directly.
    max_count : int
        The maximum entity count in the data.
    bar_length : int, optional
        Total length of the bar in characters (default is 10).
    filled_char : str, optional
        Character used for filled segments.
    empty_char : str, optional
        Character used for empty segments.
    count_only : bool, optional
        If True, only return the total entities in the step rather than a bar
        gauge (default is False).
    display_count_as_fig: bool, optional
        If True, displays the step count as a number after the bar gauge
        Ignored if count_only = True
    count_string_format: str, optional
        If "more", displays the count string after the bar as "[bar] + x more"
        Otherwise, displays it as "[bar] x"


    Returns
    -------
    str
        ASCII progress bar string representing the current queue, or the
        count value if `count_only=True`.

    Notes
    -----
    - If `max_count` is zero, a bar of only `empty_char` is returned to avoid
      division by zero.
    - If `count` is NaN, no bar is drawn.
    - An example of applying this to the output of generate_animation_df to create bars only for
    some steps can be found in
    https://hsma-tools.github.io/vidigi/examples/example_17_resourceless_larger_queues/resourceless_longer_queues.html
    """
    if max_count == 0:
        return empty_char * bar_length  # avoid division by zero

    if not np.isnan(count):
        if count_only:
            return f"{count:.0f}"
        else:
            filled_len = int(round(bar_length * count / max_count))
            bar = filled_char * filled_len + empty_char * (bar_length - filled_len)
            if display_count_as_fig:
                if count_string_format == "more":
                    return f"[{bar}] + {count:.0f} more"
                else:
                    return f"[{bar}] {count:.0f}"
    else:
        return ""


def _event_to_icon_id(event_name):
    safe_name = str(event_name)
    # Hash event name, take first 6 digits, and offset to keep it large
    h = int(hashlib.md5(safe_name.encode()).hexdigest(), 16)
    return 9_000_000 + (h % 1_000_000)
