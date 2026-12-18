import json
import pickle
import warnings
from collections.abc import Sequence
from datetime import datetime
from io import TextIOBase
from pathlib import Path
from typing import Any, ClassVar, Literal, TypeAlias

import pandas as pd
import plotly.express as px
from pydantic import (
    BaseModel,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from vidigi.analysis import (
    DurationStat,
    MatchMode,
    ResourceUtilisationBy,
    UnclosedResourceUse,
    _summarise_durations,
    activity_occupancy_stats,
    compare_replication_values,
    entity_metric_by_arrival,
    event_durations,
    event_occurrence_rate,
    flag_outlier_runs,
    mean_confidence_interval,
    replication_means,
    replication_precision,
    resource_utilisation,
)
from vidigi.animation import (
    animate_activity_log as _animate_activity_log,
)
from vidigi.plots import (
    Across,
    DistributionKind,
    ErrorBars,
    PlotBackend,
    ResourceMetric,
    SplitBy,
    WarmUpMethod,
)
from vidigi.plots import (
    plot_duration_distribution as _plot_duration_distribution,
)
from vidigi.plots import (
    plot_metric as _plot_metric,
)
from vidigi.plots import (
    plot_metric_bar as _plot_metric_bar,
)
from vidigi.plots import (
    plot_metric_vs_arrival_time as _plot_metric_vs_arrival_time,
)
from vidigi.plots import (
    plot_outlier_runs as _plot_outlier_runs,
)
from vidigi.plots import (
    plot_queue_size as _plot_queue_size,
)
from vidigi.plots import (
    plot_replication_analysis as _plot_replication_analysis,
)
from vidigi.plots import (
    plot_resource_utilisation as _plot_resource_utilisation,
)
from vidigi.plots import (
    plot_resource_utilisation_comparison as _plot_resource_utilisation_comparison,
)
from vidigi.plots import (
    plot_resource_utilisation_over_time as _plot_resource_utilisation_over_time,
)
from vidigi.plots import (
    plot_scenario_comparison as _plot_scenario_comparison,
)
from vidigi.plots import (
    plot_warm_up_diagnostic as _plot_warm_up_diagnostic,
)
from vidigi.prep import (
    ReshapeEngine,
    _validate_reshape_engine,
)
from vidigi.prep import (
    reshape_for_animations as _reshape_for_animations,
)
from vidigi.process_mapping import (
    _transitions,
    add_sim_timestamp,
    dfg_to_cytoscape,
    dfg_to_cytoscape_streamlit,
    dfg_to_graphviz,
    discover_dfg,
)

RECOGNIZED_EVENT_TYPES = {
    "arrival_departure",
    "resource_use",
    "resource_use_end",
    "queue",
}


DFGType: TypeAlias = Literal[
    "graphviz-object", "graphviz-image", "cytoscape-jupyter", "cytoscape-streamlit"
]


def _scenarios_agree(a, b) -> bool:
    """Whether two attached `scenario` objects should be treated as the same one."""
    if a is b:
        return True
    try:
        return bool(a == b)
    except Exception:
        return False


def _pickle_to(obj, path_or_buffer) -> None:
    """Pickle `obj` to a path or writable binary buffer.

    A common failure is an attached `scenario` that is not picklable (it holds a
    live simpy Environment, a Store, or a lambda); re-raise those with a message
    that points at the likely cause rather than the raw pickle error.
    """
    try:
        if isinstance(path_or_buffer, (str, Path)):
            with open(path_or_buffer, "wb") as f:
                pickle.dump(obj, f)
        else:
            pickle.dump(obj, path_or_buffer)
    except (pickle.PicklingError, TypeError, AttributeError) as e:
        raise type(e)(
            f"Could not pickle this {type(obj).__name__}. If a `scenario` is "
            "attached, it may not itself be picklable - e.g. it holds a live "
            f"simpy Environment, a Store, or a lambda. Original error: {e}"
        ) from e


def _unpickle_from(path_or_buffer, expected_type):
    """Load a pickled object and check it is the expected logger class."""
    if isinstance(path_or_buffer, (str, Path)):
        with open(path_or_buffer, "rb") as f:
            obj = pickle.load(f)
    else:
        obj = pickle.load(path_or_buffer)
    if not isinstance(obj, expected_type):
        raise TypeError(
            f"Unpickled object is a {type(obj).__name__}, not a "
            f"{expected_type.__name__}."
        )
    return obj


def _render_dfg(nodes, edges, output_format, time_unit, **kwargs):
    """Dispatch a discovered DFG to the renderer named by `output_format`.

    Shared by `EventLogger.generate_dfg` and `TrialLogger.generate_dfg` so the
    two stay in step.
    """
    if output_format == "graphviz-object":
        return dfg_to_graphviz(nodes, edges, time_unit=time_unit, **kwargs)
    elif output_format == "graphviz-image":
        return dfg_to_graphviz(
            nodes, edges, return_image=True, time_unit=time_unit, **kwargs
        )
    elif output_format == "cytoscape-jupyter":
        return dfg_to_cytoscape(nodes, edges, time_unit=time_unit, **kwargs)
    elif output_format == "cytoscape-streamlit":
        return dfg_to_cytoscape_streamlit(nodes, edges, time_unit=time_unit, **kwargs)
    else:
        raise ValueError(f"Invalid output format passed. Valid formats are {DFGType}.")


def _representative_run(trial_df: pd.DataFrame):
    """The run id whose mean time-in-system is closest to the trial median.

    Time-in-system is approximated per entity as the span (`max - min`) of its
    event times; those are averaged within each run, and the run whose average
    is nearest the median of the per-run averages is returned. Ties resolve to
    the lowest run id. A single-run trial returns that run.
    """
    span = trial_df.groupby(["run_number", "entity_id"])["time"].agg(
        lambda s: s.max() - s.min()
    )
    per_run = span.groupby("run_number").mean().sort_index()
    if len(per_run) == 1:
        return per_run.index[0]
    return (per_run - per_run.median()).abs().idxmin()


def _dfg_across_runs(
    trial_df: pd.DataFrame,
    *,
    time_unit: str,
    warm_up: float | None,
    occupancy_metrics: bool,
    occupancy_snapshot_interval: float,
    reshape_engine: ReshapeEngine = "numpy",
):
    """Node/edge tables for one combined cross-run process map.

    Transitions are grouped per `(run, entity)` so no cross-run edge is
    fabricated. Node `count` and edge `frequency` are reported *per
    replication* (pooled total / number of runs) and carry the between-run
    min-max spread in `*_run_min` / `*_run_max` columns; a run in which a step
    or transition never occurs counts as zero for that spread. Transition
    times are pooled over every run's transitions, with `mean_time` also
    carrying the between-run spread of the per-run mean (over the runs in
    which the transition occurred). Occupancy, if requested, comes from
    `activity_occupancy_stats(..., across_runs="average")`.
    """
    all_runs = sorted(trial_df["run_number"].unique())
    n_runs = len(all_runs)

    stamped = add_sim_timestamp(trial_df, time_unit=time_unit, warm_up=warm_up)
    transitions = _transitions(stamped, time_unit=time_unit, run_col="run_number")

    # Pooled edge statistics over every run's transitions.
    edges = (
        transitions.groupby(["source", "target"])
        .agg(
            frequency=("delta_time", "count"),
            mean_time=("delta_time", "mean"),
            median_time=("delta_time", "median"),
            max_time=("delta_time", "max"),
            min_time=("delta_time", "min"),
            standard_deviation_time=("delta_time", "std"),
        )
        .reset_index()
    )
    edges["probability"] = edges["frequency"] / edges.groupby("source")[
        "frequency"
    ].transform("sum")

    # Between-run spread of the per-run frequency (zero-filled for runs the
    # transition never occurs in) and of the per-run mean time (only over runs
    # it does occur in - a transition that never happened has no mean).
    per_run_freq = (
        transitions.groupby(["source", "target", "run_number"])
        .size()
        .unstack("run_number")
        .reindex(columns=all_runs)
        .fillna(0)
        .astype(float)
    )
    per_run_mean = transitions.groupby(["source", "target", "run_number"])[
        "delta_time"
    ].mean()
    edge_spread = pd.DataFrame(
        {
            "frequency_run_min": per_run_freq.min(axis=1),
            "frequency_run_max": per_run_freq.max(axis=1),
            "mean_time_run_min": per_run_mean.groupby(["source", "target"]).min(),
            "mean_time_run_max": per_run_mean.groupby(["source", "target"]).max(),
        }
    ).reset_index()
    edges = edges.merge(edge_spread, on=["source", "target"], how="left")
    edges["frequency"] = (edges["frequency"] / n_runs).round(1)

    # Node counts, per replication, with the same between-run spread.
    per_run_node = (
        stamped.groupby(["event", "run_number"])["entity_id"]
        .count()
        .unstack("run_number")
        .reindex(columns=all_runs)
        .fillna(0)
        .astype(float)
    )
    nodes = (
        stamped.groupby("event")
        .agg(count=("entity_id", "count"))
        .reset_index()
        .rename(columns={"event": "activity"})
    )
    nodes["count"] = (nodes["count"] / n_runs).round(1)
    node_spread = (
        pd.DataFrame(
            {
                "count_run_min": per_run_node.min(axis=1),
                "count_run_max": per_run_node.max(axis=1),
            }
        )
        .reset_index()
        .rename(columns={"event": "activity"})
    )
    nodes = nodes.merge(node_spread, on="activity", how="left")

    if occupancy_metrics:
        occupancy_stats = activity_occupancy_stats(
            trial_df,
            every_x_time_units=occupancy_snapshot_interval,
            warm_up=warm_up or 0,
            across_runs="average",
            reshape_engine=reshape_engine,
        )
        if not occupancy_stats.empty:
            nodes = nodes.merge(
                occupancy_stats.rename(columns={"event": "activity"}),
                on="activity",
                how="left",
            )

    return nodes, edges


class BaseEvent(BaseModel):
    _warned_unrecognized_event_types: ClassVar[set[str]] = set()

    entity_id: Any = Field(
        ...,
        description="Identifier for the entity related to this event (e.g. patient ID, customer ID). Can be any type.",
    )

    event_type: str = Field(
        ...,
        description=f"Type of event. Recommended values: {', '.join(RECOGNIZED_EVENT_TYPES)}",
    )

    event: str = Field(..., description="Name of the specific event.")

    time: float = Field(..., description="Simulation time or timestamp of event.")

    # Optional commonly-used fields
    pathway: str | None = None

    run_number: int | None = Field(
        default=None,
        description="A numeric value identifying the simulation run this record is associated with.",
    )

    timestamp: datetime | None = Field(
        default=None,
        description="Real-world timestamp of the event, if available.",
    )

    resource_id: int | None = Field(
        None,
        description="ID of the resource involved (required for resource use events).",
        # Without this, pydantic skips the field's validators when the caller omits it,
        # so the "resource_id is recommended" check below could never fire in the one
        # case it exists to catch.
        validate_default=True,
    )

    # Allow arbitrary extra fields
    model_config = {"extra": "allow"}

    @field_validator("event_type", mode="before")
    @classmethod
    def warn_if_unrecognized_event_type(cls, v: str, info: ValidationInfo):
        """
        Warns if the event_type is not in the set of recognized types.

        A warning for each unrecognized type is issued only once.
        """
        # Skip check if context flag is set
        if info.context and info.context.get("skip_event_type_check"):
            return v

        if (
            v not in RECOGNIZED_EVENT_TYPES
            and v not in cls._warned_unrecognized_event_types
        ):
            warnings.warn(
                f"Unrecognized event_type '{v}'. Recommended values are: {', '.join(RECOGNIZED_EVENT_TYPES)}.",
                UserWarning,
                stacklevel=4,
            )
            cls._warned_unrecognized_event_types.add(v)
        return v

    @field_validator("resource_id", mode="before")
    @classmethod
    def warn_if_missing_resource_id(cls, v, info: ValidationInfo):
        etype = info.data.get("event_type")  # <-- access validated fields here
        if etype in ("resource_use", "resource_use_end"):
            if v is None:
                warnings.warn(
                    f"resource_id is recommended for event_type '{etype}', but was not provided.",
                    UserWarning,
                    stacklevel=3,
                )
            elif not isinstance(v, int):
                warnings.warn(
                    "resource_id should be an integer, but received type "
                    f"{type(v).__name__}.",
                    UserWarning,
                    stacklevel=3,
                )
        return v

    @field_validator("timestamp", mode="before")
    @classmethod
    def parse_timestamp(cls, value):
        if value is None or isinstance(value, datetime):
            return value
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
        # Try other common formats
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                return datetime.strptime(value, fmt)
            except ValueError:
                continue
        raise ValueError(
            f'Unrecognized or ambiguous datetime format for timestamp: {value}. Please use a year-first format such as "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", or "%Y-%m-%d".'
        )

    @model_validator(mode="after")
    def validate_event_logic(self) -> "BaseEvent":
        """
        Enforce constraints between event_type and event.
        """
        if self.event_type == "arrival_departure":
            if self.event not in ["arrival", "depart"]:
                raise ValueError(
                    f"When event_type is 'arrival_departure', event must be 'arrival' or 'depart'. Got '{self.event}'."
                )
        # Here we could add more logic if desired

        return self


class EventLogger:
    """
    Records simulation events for later reshaping into animations and statistics.

    Parameters
    ----------
    env : optional
        A simulation environment with a `.now` attribute or method (e.g. a
        simpy or salabim `Environment`). When given, every `log_*` call below
        may omit `time` - it is read from `env.now` at call time. Without an
        `env`, `time` becomes a required argument on every `log_*` call, and
        omitting it raises `ValueError`.
    run_number : int, optional
        Run/replication number to stamp on every event by default. When
        given, every `log_*` call below may omit `run_number` - it is filled
        in from this value. Without it, `run_number` is left off events
        unless supplied per-call.
    entity_attributes : iterable of str, optional
        Names of extra fields that describe the entity rather than a single
        event - e.g. ``["priority"]``. Log one as an ordinary extra field,
        typically on arrival (``log_arrival(entity_id=1, priority=2)``), and it
        is carried onto every row logged for that entity afterwards, including
        rows auto-logged by `VidigiStore` / `VidigiPriorityStore`. Logging a new
        value later (e.g. after re-triage) replaces it from that row on, and a
        value passed explicitly on a row always wins on that row.

        Carrying follows the order rows are logged in, which is time order in a
        discrete-event model. An entity is identified by its `entity_id` and
        `run_number` together. A value cannot be cleared by passing ``None``
        (the logging helpers drop ``None`` values). Rows loaded with `from_csv`
        are not touched. Core fields (``entity_id``, ``event_type``, ``event``,
        ``time``, ``run_number``, ``timestamp``, ``resource_id``) cannot be
        carried and raise `ValueError`; ``pathway`` can. Default ``None``
        carries nothing.
    backfill_entity_attributes : bool, default=False
        If True, the *first* value logged for an `entity_attributes` field is
        also written onto that entity's earlier rows, so a value only known
        part-way through (priority assigned at triage, say) is on every row.
        Later changes still only apply forwards. Earlier rows are changed in
        place, so a list already obtained from `get_log()` / `log` changes too;
        a `to_dataframe()` taken earlier does not. This shows a value before the
        model knew it: useful for analysis, but leave it off to animate the
        moment a value is assigned. Requires `entity_attributes`.
    """

    # Fields that identify or place a row - carrying them would be meaningless.
    _UNCARRIABLE_FIELDS = frozenset(
        {
            "entity_id",
            "event_type",
            "event",
            "time",
            "run_number",
            "timestamp",
            "resource_id",
        }
    )

    def __init__(
        self,
        event_model=BaseEvent,
        env: Any = None,
        run_number: int = None,
        *,
        scenario: Any = None,
        label: str | None = None,
        entity_attributes: Sequence[str] | None = None,
        backfill_entity_attributes: bool = False,
    ):
        self.event_model = event_model
        self.env = env  # Optional simulation env with .now
        self.run_number = run_number
        # Optional provenance: the parameters object (a class, an instance, or a
        # plain {name: count} dict) that produced this run, and a human-readable
        # name for it. `scenario` is the same shape accepted by the animation and
        # resource-utilisation helpers; neither is validated here.
        self.scenario = scenario
        self.label = label
        self._log: list[dict] = []

        self.entity_attributes = (
            tuple(entity_attributes) if entity_attributes is not None else ()
        )
        uncarriable = sorted(set(self.entity_attributes) & self._UNCARRIABLE_FIELDS)
        if uncarriable:
            raise ValueError(
                f"`entity_attributes` cannot include core event fields: {uncarriable}. "
                "These identify or place each row, so there is nothing to carry."
            )
        if backfill_entity_attributes and not self.entity_attributes:
            raise ValueError(
                "`backfill_entity_attributes=True` needs `entity_attributes` - name the "
                "fields to carry, e.g. entity_attributes=['priority']."
            )
        self.backfill_entity_attributes = backfill_entity_attributes
        # {(run_number, entity_id): {field: value}} - the value each entity carries.
        self._carried: dict = {}
        # {(run_number, entity_id): [positions in _log]} - only kept for backfill.
        self._entity_rows: dict = {}

    def __getstate__(self):
        # The simulation environment (a simpy/salabim `Environment`) holds live
        # generators and cannot be pickled. It is only read while logging, to
        # stamp `time` onto an event - a restored logger has a complete `_log`
        # and does not need it - so drop it rather than block `to_pickle`.
        state = self.__dict__.copy()
        state["env"] = None
        return state

    def log_event(self, context: dict | None = None, **event_data):
        if "time" not in event_data:
            if self.env is not None and hasattr(self.env, "now"):
                now_attr = self.env.now
                event_data["time"] = now_attr() if callable(now_attr) else now_attr
            else:
                raise ValueError(
                    "Missing 'time' and no simulation environment provided."
                )

        if "run_number" not in event_data:
            if self.run_number is not None:
                event_data["run_number"] = self.run_number

        # `getattr` defaults: a logger pickled before `entity_attributes` existed
        # has none of this state, and carries nothing.
        entity_attributes = getattr(self, "entity_attributes", ())
        if entity_attributes:
            key = (event_data.get("run_number"), event_data.get("entity_id"))
            carried = self._carried.get(key, {})
            # Fields this entity has never had a value for, logged on this row -
            # the only ones a backfill writes onto earlier rows.
            first_seen = {}
            for name in entity_attributes:
                if name in event_data:
                    if name not in carried:
                        first_seen[name] = event_data[name]
                elif name in carried:
                    event_data[name] = carried[name]

        try:
            event = self.event_model.model_validate(event_data, context=context or {})
        except Exception as e:
            raise ValueError(f"Invalid event data: {e}")

        self._log.append(event.model_dump())

        # Only once the row is in the log, so a rejected row changes nothing.
        if entity_attributes:
            carried = self._carried.setdefault(key, {})
            for name in entity_attributes:
                if name in event_data:
                    carried[name] = event_data[name]
            if self.backfill_entity_attributes:
                positions = self._entity_rows.setdefault(key, [])
                if first_seen:
                    for position in positions:
                        self._log[position].update(first_seen)
                positions.append(len(self._log) - 1)

    #################################################################
    # Logging Helper Functions                                      #
    #################################################################

    def log_arrival(
        self,
        *,
        entity_id: Any,
        time: float | None = None,
        pathway: str | None = None,
        run_number: int | None = None,
        **extra_fields,
    ):
        """
        Helper to log an arrival event with the correct event_type and event fields.

        `entity_id` must be unique per arrival/departure within a run - logging a second
        arrival under the same `entity_id` raises a `ValueError` when the log is reshaped
        for animation.

        Parameters
        ----------
        time : float, optional
            Simulation time of the event. Defaults to `env.now` if `env` was
            passed to `EventLogger(...)`; required otherwise.
        run_number : int, optional
            Run/replication number. Defaults to the `run_number` passed to
            `EventLogger(...)`, if any.
        """
        event_data = {
            "entity_id": entity_id,
            "event_type": "arrival_departure",
            "event": "arrival",
            "time": time,
            "pathway": pathway,
            "run_number": run_number,
        }
        event_data.update(extra_fields)
        self.log_event(**{k: v for k, v in event_data.items() if v is not None})

    def log_departure(
        self,
        *,
        entity_id: Any,
        time: float | None = None,
        pathway: str | None = None,
        run_number: int | None = None,
        **extra_fields,
    ):
        """
        Helper to log a departure event with the correct event_type and event fields.

        `entity_id` must be unique per arrival/departure within a run - logging a second
        departure under the same `entity_id` raises a `ValueError` when the log is reshaped
        for animation.

        Parameters
        ----------
        time : float, optional
            Simulation time of the event. Defaults to `env.now` if `env` was
            passed to `EventLogger(...)`; required otherwise.
        run_number : int, optional
            Run/replication number. Defaults to the `run_number` passed to
            `EventLogger(...)`, if any.
        """
        event_data = {
            "entity_id": entity_id,
            "event_type": "arrival_departure",
            "event": "depart",
            "time": time,
            "pathway": pathway,
            "run_number": run_number,
        }
        event_data.update(extra_fields)
        self.log_event(**{k: v for k, v in event_data.items() if v is not None})

    def log_queue(
        self,
        *,
        entity_id: Any,
        event: str,
        time: float | None = None,
        pathway: str | None = None,
        run_number: int | None = None,
        **extra_fields,
    ):
        """
        Log a queue event. The 'event' here can be any string describing the queue event.

        Parameters
        ----------
        time : float, optional
            Simulation time of the event. Defaults to `env.now` if `env` was
            passed to `EventLogger(...)`; required otherwise.
        run_number : int, optional
            Run/replication number. Defaults to the `run_number` passed to
            `EventLogger(...)`, if any.
        """
        event_data = {
            "entity_id": entity_id,
            "event_type": "queue",
            "event": event,
            "time": time,
            "pathway": pathway,
            "run_number": run_number,
        }
        event_data.update(extra_fields)
        self.log_event(**{k: v for k, v in event_data.items() if v is not None})

    def log_resource_use_start(
        self,
        *,
        entity_id: Any,
        resource_id: int,
        event: str = "start",
        time: float | None = None,
        pathway: str | None = None,
        run_number: int | None = None,
        **extra_fields,
    ):
        """
        Log the start of resource use. Requires resource_id.

        Parameters
        ----------
        event : str, default="start"
            Name of the specific step, e.g. `"treatment_begins"`. The default
            of `"start"` is fine for a model with only one resource-use step;
            with more than one, a distinct name per step is what lets
            `vidigi.analysis.resource_use_intervals`/`resource_utilisation`
            report them separately rather than pooling every resource
            together under one name.
        time : float, optional
            Simulation time of the event. Defaults to `env.now` if `env` was
            passed to `EventLogger(...)`; required otherwise.
        run_number : int, optional
            Run/replication number. Defaults to the `run_number` passed to
            `EventLogger(...)`, if any.
        **extra_fields
            Any further keyword arguments are recorded on the event as extra
            columns in the log, e.g. `acuity=3`, `arrival_mode="ambulance"`,
            `unique_resource_id=resource.unique_id`. Useful for
            attaching entity-level attributes for later analysis. When resource
            use is auto-logged via `VidigiStore(logger=...)`, the same passthrough
            is available on `VidigiStore.request()`/`get_direct()`.

        Notes
        -----
        This was already possible by passing `event=...` as an extra keyword
        argument - it silently overrode the literal `"start"` above, since
        `**extra_fields` is applied last. `event` is now an explicit,
        documented parameter instead; behaviour for existing callers is
        unchanged either way.
        """
        event_data = {
            "entity_id": entity_id,
            "event_type": "resource_use",
            "event": event,
            "time": time,
            "resource_id": resource_id,
            "pathway": pathway,
            "run_number": run_number,
        }
        event_data.update(extra_fields)
        self.log_event(**{k: v for k, v in event_data.items() if v is not None})

    def log_resource_use_end(
        self,
        *,
        entity_id: Any,
        resource_id: int,
        event: str = "end",
        time: float | None = None,
        pathway: str | None = None,
        run_number: int | None = None,
        **extra_fields,
    ):
        """
        Log the end of resource use. Requires resource_id.

        Parameters
        ----------
        event : str, default="end"
            Name of the specific step, e.g. `"treatment_ends"`. Only used as a
            label by `vidigi.analysis.resource_use_intervals` - grouping uses
            the matching `log_resource_use_start` call's `event` instead - but
            still worth naming distinctly for readability.
        time : float, optional
            Simulation time of the event. Defaults to `env.now` if `env` was
            passed to `EventLogger(...)`; required otherwise.
        run_number : int, optional
            Run/replication number. Defaults to the `run_number` passed to
            `EventLogger(...)`, if any.
        **extra_fields
            Any further keyword arguments are recorded on the event as extra
            columns in the log, e.g. an `outcome=...` known only once the
            resource is released, or `unique_resource_id=resource.unique_id`.
            When resource use is auto-logged via `VidigiStore(logger=...)`, the
            same passthrough is available on `VidigiStore.put()`/`return_item()`.

        Notes
        -----
        This was already possible by passing `event=...` as an extra keyword
        argument - it silently overrode the literal `"end"` above, since
        `**extra_fields` is applied last. `event` is now an explicit,
        documented parameter instead; behaviour for existing callers is
        unchanged either way.
        """
        event_data = {
            "entity_id": entity_id,
            "event_type": "resource_use_end",
            "event": event,
            "time": time,
            "resource_id": resource_id,
            "pathway": pathway,
            "run_number": run_number,
        }
        event_data.update(extra_fields)
        self.log_event(**{k: v for k, v in event_data.items() if v is not None})

    def log_custom_event(
        self,
        *,
        entity_id: Any,
        event_type: str,
        event: str,
        time: float | None = None,
        pathway: str | None = None,
        run_number: int | None = None,
        **extra_fields,
    ):
        """
        Log a custom event. The 'event' here can be any string describing the queue event.
        An 'event_type' must also be passed, but can be any string of the user's choosing.

        Parameters
        ----------
        time : float, optional
            Simulation time of the event. Defaults to `env.now` if `env` was
            passed to `EventLogger(...)`; required otherwise.
        run_number : int, optional
            Run/replication number. Defaults to the `run_number` passed to
            `EventLogger(...)`, if any.
        """
        event_data = {
            "entity_id": entity_id,
            "event_type": event_type,
            "event": event,
            "time": time,
            "pathway": pathway,
            "run_number": run_number,
        }
        event_data.update(extra_fields)
        self.log_event(
            **{k: v for k, v in event_data.items() if v is not None},
            context={"skip_event_type_check": True},
        )

    ####################################################
    # Accessing and exporting the resulting logs       #
    ####################################################

    @property
    def log(self):
        return self._log

    def get_log(self) -> list[dict]:
        return self._log

    def to_json_string(self, indent: int = 2) -> str:
        """Return the event log as a pretty JSON string."""
        return json.dumps(self._log, indent=indent)

    def to_json(self, path_or_buffer: str | Path | TextIOBase, indent: int = 2) -> None:
        """Write the event log to a JSON file or file-like buffer."""
        if not self._log:
            raise ValueError("Event log is empty.")
        json_str = self.to_json_string(indent=indent)

        if isinstance(path_or_buffer, (str, Path)):
            with open(path_or_buffer, "w", encoding="utf-8") as f:
                f.write(json_str)
        else:
            # Assume it's a writable file-like object
            path_or_buffer.write(json_str)

    def to_csv(self, path_or_buffer: str | Path | TextIOBase) -> None:
        """Write the log to a CSV file."""
        if not self._log:
            raise ValueError("Event log is empty.")

        df = self.to_dataframe().dropna(axis=1, how="all")
        df.to_csv(path_or_buffer, index=False)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert the event log to a pandas DataFrame."""
        return pd.DataFrame(self._log).dropna(axis=1, how="all")

    def to_pickle(self, path_or_buffer: str | Path | Any) -> None:
        """Pickle this `EventLogger` to a file path or writable binary buffer.

        The event log and any attached `scenario` / `label` are pickled; the
        simulation `env` is not (it holds live generators), so a restored logger
        has `env=None` and cannot log new events - it is a finished record. An
        attached `scenario` must itself be picklable.
        """
        _pickle_to(self, path_or_buffer)

    @classmethod
    def read_pickle(cls, path_or_buffer: str | Path | Any) -> "EventLogger":
        """Load an `EventLogger` previously written with `to_pickle`."""
        return _unpickle_from(path_or_buffer, cls)

    ####################################################
    # Creating a log from an existing dataframe        #
    ####################################################

    def from_csv(
        self,
        df: pd.DataFrame,
        entity_col_name: str = "entity_id",
        time_col_name: str = "time",
        event_col_name: str = "event",
        event_type_col_name: str = "event_type",
        run_col_name: str | None = None,
        pathway_col_name: str | None = None,
    ):
        df = df.rename(
            columns={
                entity_col_name: "entity_id",
                time_col_name: "time",
                event_col_name: "event",
                event_type_col_name: "event_type",
            }
        )

        if run_col_name is not None:
            df = df.rename(columns={run_col_name: "run_number"})

        if pathway_col_name is not None:
            df = df.rename(columns={pathway_col_name: "pathway"})

        # `_log` is a list of records everywhere else. Assigning the DataFrame itself
        # left the logger in a state where iteration walked column names, truthiness
        # checks raised, and JSON export failed.
        self._log = df.to_dict("records")
        # Carried values and row positions belonged to the log just replaced.
        self._carried = {}
        self._entity_rows = {}

    ####################################################
    # Summarising Logs                                 #
    ####################################################

    def summary(self) -> dict:
        if not self._log:
            return {"total_events": 0, "label": self.label}
        df = self.to_dataframe()
        return {
            "total_events": len(df),
            "event_types": df["event_type"].value_counts().to_dict(),
            "time_range": (df["time"].min(), df["time"].max()),
            "unique_entities": (
                df["entity_id"].nunique() if "entity_id" in df else None
            ),
            "label": self.label,
        }

    ####################################################
    # Accessing certain elements of logs               #
    ####################################################

    def get_events_by_run(self, run_number: Any, as_dataframe: bool = True):
        """Return all events associated with a specific entity_id."""
        filtered = [
            event for event in self._log if event.get("run_number") == run_number
        ]
        return pd.DataFrame(filtered) if as_dataframe else filtered

    def get_events_by_entity(self, entity_id: Any, as_dataframe: bool = True):
        """Return all events associated with a specific entity_id."""
        filtered = [event for event in self._log if event.get("entity_id") == entity_id]
        return pd.DataFrame(filtered) if as_dataframe else filtered

    def get_events_by_event_type(self, event_type: str, as_dataframe: bool = True):
        """Return all events of a specific event_type."""
        filtered = [
            event for event in self._log if event.get("event_type") == event_type
        ]
        return pd.DataFrame(filtered) if as_dataframe else filtered

    def get_events_by_event_name(self, event_name: str, as_dataframe: bool = True):
        """Return all events of a specific event_type."""
        filtered = [event for event in self._log if event.get("event") == event_name]
        return pd.DataFrame(filtered) if as_dataframe else filtered

    ####################################################
    # Plotting from logs                               #
    ####################################################

    def plot_entity_timeline(
        self,
        entity_id: any,
        split_by_entity_type: bool = False,
        show_labels: bool = False,
        return_fig: bool = False,
    ):
        """
        Plot a timeline of events for a given entity.

        This method visualizes the sequence of events for a specified entity
        from the event log as a scatter plot. The timeline is plotted using
        Plotly, with events displayed along the time axis. Events can be
        split vertically by their type or shown by event labels. Optionally,
        labels can be displayed directly on the plot.

        Parameters
        ----------
        entity_id : any
            Identifier of the entity whose events should be plotted.
        split_by_entity_type : bool, default=False
            If True, the y-axis shows event types to separate events vertically.
            If False, the y-axis shows the event labels.
        show_labels : bool, default=False
            If True, the event labels are displayed as text on the plot.
            If False, no labels are shown.
        return_fig : bool, default=False
            If True, return the Plotly figure instead of calling `fig.show()`.
            Use this to customise the figure further or export it (e.g.
            `fig.write_image(...)`). Defaults to False for backwards
            compatibility; this default will flip to True in vidigi 3.0, at
            which point the method will stop calling `fig.show()` itself.

        Returns
        -------
        plotly.graph_objects.Figure or None
            The figure if `return_fig=True`, otherwise None (the figure is
            displayed via `fig.show()` and not returned).

        Raises
        ------
        ValueError
            If the event log is empty.
        ValueError
            If no events are found for the given ``entity_id``.

        See Also
        --------
        to_dataframe : Convert the event log into a DataFrame for analysis.

        Notes
        -----
        - The plot is built using `plotly.express.scatter`.
        - The y-axis is treated as categorical to improve readability.
        - Marker styling includes a fixed size and outline color for clarity.
        """
        if not self._log:
            raise ValueError("Event log is empty.")

        df = self.to_dataframe()
        entity_events = df[df["entity_id"] == entity_id]

        if entity_events.empty:
            raise ValueError(f"No events found for entity_id = {entity_id}")

        # Sort by time for timeline plot
        entity_events = entity_events.sort_values("time")

        if not show_labels:
            text_label = None
        else:
            text_label = "event"

        if split_by_entity_type:
            fig = px.scatter(
                entity_events,
                x="time",
                y="event_type",  # y axis can show event_type to separate events vertically
                color="event_type",
                hover_data=["event", "run_number"],
                labels={"time": "Time", "event_type": "Event Type"},
                title=f"Timeline of Events for Entity {entity_id}",
                text=text_label,
            )
        else:
            fig = px.scatter(
                entity_events,
                x="time",
                y="event",  # y axis can show event_type to separate events vertically
                color="event_type",
                hover_data=["event", "run_number"],
                labels={"time": "Time", "event_type": "Event Type"},
                title=f"Timeline of Events for Entity {entity_id}",
                text=text_label,
            )

        # Optional: jitter y axis for better visualization if multiple events at same time
        fig.update_traces(
            marker=dict(size=10, line=dict(width=1, color="DarkSlateGrey"))
        )

        fig.update_yaxes(type="category")  # treat event_type as categorical on y-axis

        if return_fig:
            return fig

        fig.show()

    def generate_dfg(
        self,
        output_format: DFGType = "graphviz-object",
        input_time_format="minutes",
        warm_up: float | None = None,
        occupancy_metrics: bool = False,
        occupancy_snapshot_interval: float = 1,
        reshape_engine: ReshapeEngine = "numpy",
        **kwargs,
    ):
        """
        Generate a Directly-Follows Graph (DFG) from the simulation data.

        This method converts the object to a dataframe, appends simulation
        timestamps, discovers transitions between activities, and renders
        the result using the specified visualization backend.



        Parameters
        ----------
        output_format : DFGType, optional
            The format of the returned graph. Supported values are:
            - "graphviz-object": Returns a Graphviz object for rendering.
            - "graphviz-image": Returns a static image of the graph.
            - "cytoscape-jupyter": Returns an interactive Cytoscape widget
              for Jupyter notebooks.
            - "cytoscape-streamlit": Returns a Cytoscape component
              compatible with Streamlit.
            By default "graphviz-object".
        input_time_format : str, optional
            The time unit used to calculate durations and timestamps,
            by default "minutes".
        warm_up : float, optional
            Discard a warm-up period before the graph is built, by dropping
            events at or before this simulation time. Default is `None`,
            which keeps every event. See
            :func:`vidigi.process_mapping.add_sim_timestamp` for what this
            does and does not affect.
        occupancy_metrics : bool, default=False
            If True, annotate each queue and resource node with the mean,
            minimum and maximum number of entities present at that step, via
            :func:`vidigi.analysis.activity_occupancy_stats`. Off by default
            because the queue calculation runs `reshape_for_animations` once
            per run, which is slow on a long log. `warm_up` is applied to
            this the same way.
        occupancy_snapshot_interval : float, default=1
            Snapshot granularity for `occupancy_metrics`, in `input_time_format`
            units. A larger value is faster and coarser.
        reshape_engine : {"numpy", "pandas"}, default="numpy"
            Which `reshape_for_animations` engine `occupancy_metrics` uses for
            its queue figures. Both give identical output; "numpy" is much
            faster, and "pandas" is the original implementation. Checked even
            when `occupancy_metrics` is off, so a mistyped value always raises
            `ValueError`.
        **kwargs
            Arbitrary keyword arguments passed to the underlying rendering
            functions (`dfg_to_graphviz`, `dfg_to_cytoscape`, etc.).

        Returns
        -------
        graphviz.Source or ipycytoscape.CytoscapeWidget or bytes
            The rendered graph object in the format specified by `output_format`.

        Raises
        ------
        ValueError
            If the provided `output_format` is not a valid `DFGType`.

        Notes
        -----
        This function is a wrapper. For detailed information on how nodes and
        edges are calculated, or for specific rendering parameters available
        in ``**kwargs``, please refer to the documentation for:

        - :func:`discover_dfg`: For edge discovery logic.
        - :func:`dfg_to_graphviz`: For Graphviz-specific styling kwargs.
        - :func:`dfg_to_cytoscape`: For jupyter cytoscape styling kwargs.
        - :func:`dfg_to_cytoscape_streamlit`: For streamlit cytoscape styling kwargs.

        """
        _validate_reshape_engine(reshape_engine, "reshape_engine")
        raw_df = self.to_dataframe()
        df = add_sim_timestamp(raw_df, time_unit=input_time_format, warm_up=warm_up)

        occupancy_stats = None
        if occupancy_metrics:
            occupancy_stats = activity_occupancy_stats(
                raw_df,
                every_x_time_units=occupancy_snapshot_interval,
                warm_up=warm_up or 0,
                reshape_engine=reshape_engine,
            )

        nodes, edges = discover_dfg(
            df, time_unit=input_time_format, occupancy_stats=occupancy_stats
        )

        return _render_dfg(nodes, edges, output_format, input_time_format, **kwargs)

    def reshape_for_animations(self, **kwargs):
        """
        Reshape this event log into the per-snapshot frame the animation uses.

        Thin wrapper over `vidigi.prep.reshape_for_animations`, called on this
        logger directly (no `.to_dataframe()` step needed). See that function
        for the full parameter list.

        This is the first of the three steps `animate_activity_log` runs for
        you. Call it yourself only when you want to inspect or tweak the
        intermediate frame before continuing:

        ```python
        full_entity_df = logger.reshape_for_animations(every_x_time_units=5)
        full_entity_df_plus_pos = generate_animation_df(
            full_entity_df, event_position_df
        )
        fig = generate_animation(full_entity_df_plus_pos, event_position_df)
        ```

        `generate_animation_df` and `generate_animation` stay as functions in
        `vidigi.prep` / `vidigi.animation` - they act on the intermediate
        DataFrame, not on the logger.

        Parameters
        ----------
        **kwargs
            Keyword arguments forwarded to `vidigi.prep.reshape_for_animations`
            (e.g. `every_x_time_units`, `limit_duration`, `step_snapshot_max`).

        Returns
        -------
        pandas.DataFrame
            One row per (entity, snapshot time) - the input to
            `generate_animation_df`.

        See Also
        --------
        vidigi.prep.reshape_for_animations : The underlying implementation.
        animate_activity_log : Run all three steps in one call.
        """
        return _reshape_for_animations(self, **kwargs)

    def animate_activity_log(self, event_position_df, *, scenario=None, **kwargs):
        """
        Build an animated visualisation of the entities in this event log.

        Thin wrapper over `vidigi.animation.animate_activity_log`, called on
        this logger directly (no `.to_dataframe()` step needed). See that
        function for the full parameter list.

        Parameters
        ----------
        event_position_df : pandas.DataFrame
            The layout: an `x`/`y` position per event. Build it with
            `vidigi.utils.create_event_position_df` / `EventPosition`.
        scenario : object or dict, optional
            The parameters object (or `{name: count}` dict) that produced the
            run, used to draw one icon per available resource unit.
        **kwargs
            Additional keyword arguments forwarded to
            `vidigi.animation.animate_activity_log` (e.g. `every_x_time_units`,
            `limit_duration`, `plotly_height`, the appearance arguments).

        Returns
        -------
        plotly.graph_objects.Figure

        See Also
        --------
        vidigi.animation.animate_activity_log : The underlying implementation.
        reshape_for_animations : The first step, if you want to run the
            pipeline yourself.
        """
        return _animate_activity_log(
            self, event_position_df, scenario=scenario, **kwargs
        )


class TrialLogger:
    """
    A container and analysis utility for managing multiple event logs from repeated
    simulation runs or trials.

    The `TrialLogger` aggregates logs produced by `EventLogger` instances,
    indexes them by run ID, and provides utilities for retrieving logs,
    summarizing trial statistics, and computing event-to-event durations.

    Methods include
    add_log(event_log)
        Add a new `EventLogger` log to the trial collection.
    get_log_by_run(run, as_df=False)
        Retrieve the log for a specific run. Can return raw records or as a DataFrame.
    to_dataframe()
        Return the full trial data as a pandas DataFrame.
    summary()
        Return a simple summary of the number of runs in the trial.
    get_event_durations(first_event, second_event, match="first", **kwargs)
        Compute per-entity durations between two event types across every run.
    get_event_duration_stat(first_event, second_event, what="mean",
                            exclude_incomplete=True, dp=2, label=None, **kwargs)
        Compute statistics on durations between two event types across runs.
    plot_duration_distribution(first_event, second_event, kind="hist", **kwargs)
        Plot the distribution of durations between two events, across every run.
    generate_dfg(output_format="graphviz-object", run_number=None,
                 across_runs=False, **kwargs)
        Build a process map: the representative run, one chosen run, or one
        combined cross-run map.
    reshape_for_animations(run_number=None, **kwargs)
        Reshape one run into the per-snapshot frame the animation uses.
    animate_activity_log(event_position_df, scenario=None, run_number=None, **kwargs)
        Build an animated visualisation of one run in the trial.

    Parameters
    ----------
    event_logs : list[EventLogger], optional
        A list of vidigi `EventLogger` instances to initialize the trial log with.
    scenario : object or dict, optional
        The parameters object that produced these runs - a class, an instance, or
        a plain ``{name: count}`` dict. Same shape accepted by the animation and
        resource-utilisation helpers; when set, `get_resource_utilisation`,
        `plot_resource_utilisation` and `plot_resource_utilisation_over_time` use
        it automatically if no `scenario=` is passed to them. If omitted, it is
        inherited from the `EventLogger`s (a disagreement between runs warns).
    label : str, optional
        A human-readable name for this trial. Inherited from the `EventLogger`s if
        omitted. Surfaced in `summary()`.

    """

    def __init__(
        self,
        event_logs: list[EventLogger] | None = None,
        *,
        scenario: Any = None,
        label: str | None = None,
    ):
        self._event_logs = []

        if event_logs is not None:
            for log in event_logs:
                self._event_logs.append(
                    {"run_id": self._run_id_of(log), "run_data": log}
                )

        self._run_index = {r["run_id"]: r for r in self._event_logs}

        # Provenance. An explicit argument wins; otherwise inherit from the
        # constituent EventLoggers (warning if they disagree).
        self.scenario = (
            scenario if scenario is not None else self._inherited_attr("scenario")
        )
        self.label = label if label is not None else self._inherited_attr("label")

    def _inherited_attr(self, attr: str):
        """The value of `attr` carried by the constituent `EventLogger`s.

        Returns the first non-`None` value; warns if the logs carry more than one
        distinct non-`None` value.
        """
        present = [
            v
            for v in (getattr(rec["run_data"], attr, None) for rec in self._event_logs)
            if v is not None
        ]
        if not present:
            return None
        first = present[0]
        if attr == "scenario":
            disagree = any(not _scenarios_agree(first, v) for v in present[1:])
        else:
            disagree = any(v != first for v in present[1:])
        if disagree:
            warnings.warn(
                f"The EventLoggers passed to this TrialLogger carry more than one "
                f"distinct `{attr}`. Using the first; pass `{attr}=` explicitly to "
                "silence this.",
                UserWarning,
                stacklevel=3,
            )
        return first

    @staticmethod
    def _run_id_of(event_log: EventLogger):
        """Read the run number off a log, with a message that says what is wrong."""
        if not event_log._log:
            raise ValueError(
                "Cannot add an empty EventLogger to a TrialLogger - the run number is "
                "read from its first event."
            )
        run_number = event_log._log[0].get("run_number")
        if run_number is None:
            raise ValueError(
                "The EventLogger being added has no `run_number` on its first event. "
                "Construct it with EventLogger(run_number=...) so its events can be "
                "told apart from other runs in the trial."
            )
        return run_number

    @property
    def _trial_dataframe(self):
        """Every run's events in one frame, rebuilt from the current logs.

        This is derived rather than stored: it was previously built once in
        __init__, so any log added later was counted by `summary()` but absent
        from every statistic computed off this frame.
        """
        if not self._event_logs:
            return pd.DataFrame()

        return pd.concat(
            [log["run_data"].to_dataframe() for log in self._event_logs],
            ignore_index=True,
        )

    def add_log(self, event_log: EventLogger):
        """
        Add a new event log to the trial collection.

        Parameters
        ----------
        event_log : EventLogger
            An `EventLogger` instance containing a log of events for a single run.
        """
        self._event_logs.append(
            {"run_id": self._run_id_of(event_log), "run_data": event_log}
        )
        self._run_index = {r["run_id"]: r for r in self._event_logs}

        added_scenario = getattr(event_log, "scenario", None)
        if (
            added_scenario is not None
            and self.scenario is not None
            and not _scenarios_agree(self.scenario, added_scenario)
        ):
            warnings.warn(
                "The EventLogger added to this TrialLogger carries a different "
                "`scenario` from the one already attached; the trial's `scenario` "
                "is left unchanged.",
                UserWarning,
                stacklevel=2,
            )

    def get_log_by_run(self, run, as_df=False):
        """
        Retrieve the log for a specific run.

        Parameters
        ----------
        run : int or str
            The run identifier to fetch.
        as_df : bool, default=False
            If True, return the log as a pandas DataFrame.
            Otherwise, return the raw event records (list of dicts).

        Returns
        -------
        list of dict or pandas.DataFrame
            The requested run log, either as raw records or a DataFrame.
        """
        if not as_df:
            return self._run_index[run]["run_data"]
        else:
            return self._run_index[run]["run_data"].to_dataframe()

    def to_dataframe(self):
        """
        Return the full trial data as a single concatenated DataFrame.

        Returns
        -------
        pandas.DataFrame
            A dataframe containing all events from all runs.
        """
        return self._trial_dataframe

    def to_pickle(self, path_or_buffer: str | Path | Any) -> None:
        """Pickle this `TrialLogger` to a file path or writable binary buffer.

        Every constituent `EventLogger` and any attached `scenario` / `label`
        are pickled; each logger's simulation `env` is not (see
        `EventLogger.to_pickle`). An attached `scenario` must itself be
        picklable.
        """
        _pickle_to(self, path_or_buffer)

    @classmethod
    def read_pickle(cls, path_or_buffer: str | Path | Any) -> "TrialLogger":
        """Load a `TrialLogger` previously written with `to_pickle`."""
        return _unpickle_from(path_or_buffer, cls)

    def summary(self):
        """
        Summarize the trial logs.

        Returns
        -------
        dict
            Dictionary with summary information:
            - ``"number_of_runs"`` : int
              The number of runs currently stored.
            - ``"label"`` : str or None
              The trial's human-readable name.
            - ``"scenario_attached"`` : bool
              Whether a `scenario` / parameters object is attached.
        """
        return {
            "number_of_runs": len(self._event_logs),
            "label": self.label,
            "scenario_attached": self.scenario is not None,
        }

    def get_event_durations(
        self,
        first_event,
        second_event,
        *,
        match: MatchMode = "first",
        warm_up: float = 0,
        **kwargs,
    ):
        """
        Compute per-entity durations between two event types across every run.

        Thin wrapper over `vidigi.analysis.event_durations`, called on the trial's
        combined dataframe. See that function for the full parameter list, the
        meaning of `match`, and how incomplete pairs are handled.

        Parameters
        ----------
        first_event : str
            Name of the first event.
        second_event : str
            Name of the second event.
        match : {"first", "last", "occurrence"}, default="first"
            How repeated occurrences of the two events for the same entity are
            paired. See `vidigi.analysis.event_durations`.
        warm_up : float, default=0
            Pairings whose `first_time` is before `warm_up` are excluded. See
            `vidigi.analysis.event_durations`'s same parameter.
        **kwargs : dict
            Additional keyword arguments forwarded to
            `vidigi.analysis.event_durations` (e.g. `entity_col_name`,
            `keep_incomplete`).

        Returns
        -------
        pandas.DataFrame
            One row per matched pair, with columns ``entity_id``, ``run_number``,
            ``pathway``, ``occurrence``, ``first_time``, ``second_time``,
            ``duration``.

        See Also
        --------
        vidigi.analysis.event_durations : Full parameter list and pairing semantics.
        """
        return event_durations(
            self._trial_dataframe,
            first_event,
            second_event,
            match=match,
            warm_up=warm_up,
            **kwargs,
        )

    def get_event_duration_stat(
        self,
        first_event,
        second_event,
        what: DurationStat = "mean",
        exclude_incomplete=True,
        dp=2,
        label=None,
        match: MatchMode = "first",
        warm_up: float = 0,
        across: Across = "entities",
        **kwargs,
    ):
        """
        Compute statistics on durations between two event types across runs.

        Parameters
        ----------
        first_event : str
            Name of the first event (start).
        second_event : str
            Name of the second event (end).
        what : str, default="mean"
            Statistic to compute. Options include:
            - Standard aggregations: {"mean", "median", "max", "min",
              "quantile", "std", "var", "sum"}
            - Special aggregations: {"count", "unserved_count", "served_count",
              "unserved_rate", "served_rate", "summary"}
        exclude_incomplete : bool, default=True
            If True, ignore cases where the second event is missing (NaN).
        dp : int, default=2
            Number of decimal places to round numeric results to.
        label : str, optional
            If provided, return the result as a dictionary with keys
            {"stat": label, "value": result}.
        match : {"first", "last", "occurrence"}, default="first"
            How repeated occurrences of the two events for the same entity are
            paired, for entities that revisit a step. See
            `vidigi.analysis.event_durations` for the full explanation. The
            default matches the behaviour of every prior release, where an
            entity visiting either event more than once was unsupported.
        warm_up : float, default=0
            Pairings whose `first_time` is before `warm_up` are excluded
            before the statistic is computed. See
            `vidigi.analysis.event_durations`'s same parameter. `n_runs`
            (used by `"unserved_rate"`/`"served_rate"`/`"summary"`) is
            unaffected - it always counts every run in the trial.
        across : {"entities", "runs"}, default="entities"
            Whether the statistic is pooled over every entity's duration with
            run boundaries ignored (the default, matching every prior release),
            or computed separately within each run and then averaged across
            runs - the mean of `vidigi.analysis.replication_means`'s per-run
            values. `across="runs"` weights every replication equally rather
            than by its entity count, and is the figure a confidence interval
            (`get_event_duration_ci`) is about; it accepts only a genuine
            per-replication `what` (`"mean"`, `"median"`, `"max"`, `"min"`,
            `"quantile"`, `"std"`, `"var"`, `"sum"`), and requires
            `exclude_incomplete=True`.
        **kwargs : dict
            Additional arguments passed to the pandas Series method
            corresponding to `what` (e.g., `quantile(q=0.9)`).

        Returns
        -------
        float or dict
            The computed statistic, rounded to ``dp`` if numeric.
            If ``what="summary"``, returns a dictionary with multiple statistics.
            If ``label`` is provided, wraps the result in a dict with the label.

        Raises
        ------
        ValueError
            If `what` is not a supported aggregation function; if `across` is
            not `"entities"` or `"runs"`; if `across="runs"` is combined with
            `exclude_incomplete=False`, an entity-counting `what`, or a trial
            with no complete pairs in any run.

        See Also
        --------
        get_event_durations : The per-entity durations this method summarises.
        get_event_duration_ci : A confidence interval around the `across="runs"` mean.
        get_replication_precision : How that interval tightens as replications accumulate.
        """
        if across not in ("entities", "runs"):
            raise ValueError(f"`across` must be 'entities' or 'runs'; got {across!r}.")
        if across == "runs" and not exclude_incomplete:
            raise ValueError(
                '`exclude_incomplete=False` is not supported with `across="runs"`: '
                "a per-replication statistic cannot include an incomplete (NaN) "
                'duration. Use `across="entities"` for `exclude_incomplete=False` '
                "semantics."
            )

        # Every run in the trial, not just those where one of the two events
        # occurred - otherwise a run with neither event is silently uncounted,
        # inflating served/unserved rates that are meant to be per-run averages.
        n_runs = len(self._event_logs)

        durations = self.get_event_durations(
            first_event, second_event, match=match, warm_up=warm_up
        )

        if across == "runs":
            run_values = replication_means(durations, what=what, **kwargs)["value"]
            if run_values.empty:
                raise ValueError(
                    f"No complete '{first_event}' -> '{second_event}' pairs were "
                    f"found in any run to compute a per-replication statistic from."
                )
            result = run_values.mean()
            result = result if dp is None else round(result, dp)
        else:
            result = _summarise_durations(
                durations["duration"], what, exclude_incomplete, n_runs, dp=dp, **kwargs
            )

        if label:
            return {"stat": label, "value": result}
        else:
            return result

    def get_event_duration_ci(
        self,
        first_event,
        second_event,
        *,
        what: DurationStat = "mean",
        ci_level: float = 0.95,
        match: MatchMode = "first",
        warm_up: float = 0,
        **kwargs,
    ):
        """
        Confidence interval for a duration statistic, computed across replications.

        The headline "what is this number, and how sure are we" summary for a
        trial: the chosen statistic is computed separately within each run
        (`vidigi.analysis.replication_means`), then a Student's t confidence
        interval is taken over those per-replication values
        (`vidigi.analysis.mean_confidence_interval`). Replications are the
        independent unit - see that function's *Notes* for why an interval must
        never be computed over pooled per-entity durations.

        Unlike `get_replication_precision`, which reports how the interval
        tightens as replications accumulate, this returns the single interval
        from every replication in the trial.

        Parameters
        ----------
        first_event, second_event : str
            The two events to pair. See `vidigi.analysis.event_durations`.
        what : str, default="mean"
            The per-replication statistic the interval is about: one of
            `"mean"`, `"median"`, `"max"`, `"min"`, `"quantile"`, `"std"`,
            `"var"`, `"sum"`. Entity-counting aggregations (`"count"`,
            `"summary"`, ...) are rejected - see
            `vidigi.analysis.replication_means`.
        ci_level : float, default=0.95
            Confidence level, e.g. `0.95` for a 95% interval.
        match : {"first", "last", "occurrence"}, default="first"
            How repeated occurrences of the two events are paired.
        warm_up : float, default=0
            Pairings whose `first_time` is before `warm_up` are excluded before
            the per-replication statistic is computed. See
            `vidigi.analysis.event_durations`'s same parameter.
        **kwargs : dict
            Additional keyword arguments passed to the chosen statistic, e.g.
            `q=0.9` for `what="quantile"`.

        Returns
        -------
        vidigi.analysis.ConfidenceInterval
            Named tuple `(mean, half_width, lower, upper, n, method)`. With
            fewer than two replications that have a complete pairing,
            `half_width`/`lower`/`upper` are `NaN` and a warning is raised.

        Raises
        ------
        ValueError
            If no complete pairs are found in any run, or `what` is not a
            per-replication statistic.
        ImportError
            If `scipy` is not installed - see
            `vidigi.analysis.mean_confidence_interval`.

        See Also
        --------
        get_event_duration_stat : The point estimate, with `across="runs"` for the same per-replication mean.
        get_replication_precision : How this interval tightens as replications accumulate.
        vidigi.analysis.mean_confidence_interval : The underlying implementation.
        """
        durations = self.get_event_durations(
            first_event, second_event, match=match, warm_up=warm_up
        )
        run_values = replication_means(durations, what=what, **kwargs)["value"]
        if run_values.empty:
            raise ValueError(
                f"No complete '{first_event}' -> '{second_event}' pairs were "
                f"found in any run to compute a per-replication statistic from."
            )
        return mean_confidence_interval(run_values, ci_level=ci_level)

    def get_event_occurrence_rate(
        self,
        event_name,
        *,
        ci_level: float = 0.95,
        event_col_name: str = "event",
    ):
        """
        Proportion of runs in which an event occurs at least once.

        Thin wrapper over `vidigi.analysis.event_occurrence_rate`, called on
        this trial's combined dataframe, with `n_runs` always set to the
        true number of runs in the trial (`len(self._event_logs)`) - not
        inferred from which runs happened to log the event, so a run where
        the event never occurred is still correctly counted in the
        denominator.

        Parameters
        ----------
        event_name : str
            The event to check for. Occurring for any entity, one or more
            times, counts a run as an occurrence.
        ci_level : float, default=0.95
            Confidence level for the interval.
        event_col_name : str, default="event"
            Column holding the event name.

        Returns
        -------
        vidigi.analysis.ProportionEstimate
            Named tuple `(proportion, lower, upper, n_runs, n_occurred,
            ci_level, method)` - see `vidigi.analysis.event_occurrence_rate`.

        Raises
        ------
        ValueError
            If `event_name` is not present in the trial's log.
        ImportError
            If `scipy` is not installed - see
            `vidigi.analysis.mean_confidence_interval`.

        See Also
        --------
        vidigi.analysis.event_occurrence_rate : The underlying implementation.
        get_event_duration_stat : Entity-level `"unserved_rate"`/`"served_rate"` within one event pair.
        """
        return event_occurrence_rate(
            self._trial_dataframe,
            event_name,
            event_col_name=event_col_name,
            n_runs=len(self._event_logs),
            ci_level=ci_level,
        )

    def _resolve_resource_col_name(
        self, resource_col_name: str | None, trial_dataframe: pd.DataFrame
    ) -> str:
        """Resolve `resource_col_name=None` (the default) to `"unique_resource_id"`
        when that column is present on `trial_dataframe`, else the canonical
        `"resource_id"`.

        This is what lets a model built the recommended way - `VidigiStore(...,
        label=...)`, logging `unique_resource_id=resource.unique_id`
        alongside `resource_id` - get a collision-proof `by="resource"`
        breakdown from `TrialLogger` with no extra argument, while a model with
        no `unique_resource_id` column behaves exactly as before. Any explicit
        value other than `None` is returned unchanged.

        Takes `trial_dataframe` as an argument rather than re-reading
        `self._trial_dataframe` (a property rebuilt via `pd.concat` on every
        access) so each caller only pays for that rebuild once, reusing the
        same frame for both the column check and the actual call.
        """
        if resource_col_name is not None:
            return resource_col_name
        if "unique_resource_id" in trial_dataframe.columns:
            return "unique_resource_id"
        return "resource_id"

    def get_resource_utilisation(
        self,
        *,
        by: ResourceUtilisationBy = "step",
        scenario=None,
        resource_map: dict | None = None,
        event_position_df: pd.DataFrame | None = None,
        resource_capacities: dict | None = None,
        capacity: Literal["infer"] | None = None,
        warm_up: float = 0,
        limit_duration: float | None = None,
        unclosed: UnclosedResourceUse = "censor",
        resource_col_name: str | None = None,
        **kwargs,
    ):
        """
        Summarise resource use into busy time, mean-in-use and utilisation, per run.

        Thin wrapper over `vidigi.analysis.resource_utilisation`, called on the
        trial's combined dataframe. See that function for the full parameter
        list, the four capacity-resolution routes, and how an unclosed resource
        use is handled.

        Parameters
        ----------
        by : {"step", "resource", "run"}, default="step"
            What each row summarises. See `vidigi.analysis.resource_utilisation`.
        scenario, resource_map, event_position_df, resource_capacities, capacity :
            Capacity resolution - see `vidigi.analysis._resolve_resource_capacities`
            for the four routes. All optional; with none given, `utilisation`
            is `NaN` throughout and only `busy_time`/`mean_in_use` are
            meaningful. `scenario` defaults to the one attached to this
            `TrialLogger` (if any) when not passed here.
        warm_up : float, default=0
            Start of the analysis window.
        limit_duration : float, optional
            End of the analysis window. `None` (default) uses the latest time
            seen anywhere in the trial.
        unclosed : {"censor", "drop"}, default="censor"
            How an entity still holding a resource at the end of the window is
            handled. See `vidigi.analysis.resource_use_intervals`.
        resource_col_name : str, optional
            Which column identifies the physical resource for `by="resource"`.
            `None` (the default) uses `"unique_resource_id"` if that column is
            present on this trial's log, else `"resource_id"` - so a model
            built with `VidigiStore(..., label=...)` and logging
            `unique_resource_id` alongside `resource_id` (see
            `vidigi.resources.VidigiStore`) gets a collision-proof breakdown
            with no extra argument here. Pass an explicit column name to
            override.
        **kwargs : dict
            Additional keyword arguments forwarded to
            `vidigi.analysis.resource_utilisation` (e.g. `entity_col_name`,
            `time_col_name`, `run_col_name`).

        Returns
        -------
        pandas.DataFrame
            One row per run per group - see `vidigi.analysis.resource_utilisation`.

        See Also
        --------
        vidigi.analysis.resource_utilisation : The underlying implementation.
        vidigi.analysis.resource_use_intervals : The underlying per-bout intervals.
        """
        if scenario is None:
            scenario = self.scenario
        trial_dataframe = self._trial_dataframe
        return resource_utilisation(
            trial_dataframe,
            by=by,
            scenario=scenario,
            resource_map=resource_map,
            event_position_df=event_position_df,
            resource_capacities=resource_capacities,
            capacity=capacity,
            warm_up=warm_up,
            limit_duration=limit_duration,
            unclosed=unclosed,
            resource_col_name=self._resolve_resource_col_name(
                resource_col_name, trial_dataframe
            ),
            **kwargs,
        )

    def generate_dfg(
        self,
        output_format: DFGType = "graphviz-object",
        *,
        run_number=None,
        across_runs: bool = False,
        input_time_format: str = "minutes",
        warm_up: float | None = None,
        occupancy_metrics: bool = False,
        occupancy_snapshot_interval: float = 1,
        reshape_engine: ReshapeEngine = "numpy",
        **kwargs,
    ):
        """
        Generate a Directly-Follows Graph (process map) from the trial.

        Wraps :func:`vidigi.process_mapping.discover_dfg` and the DFG
        renderers, the same way :meth:`EventLogger.generate_dfg` does, with
        three ways to handle the several replications a trial holds:

        =====================  =================================================
        Call                   What you get
        =====================  =================================================
        (default)              The **representative run** - the replication
                               whose mean time in system is closest to the
                               trial median. Real integer counts.
        ``run_number=N``       That one replication.
        ``across_runs=True``   **One** combined cross-run map: transitions
                               grouped per ``(run, entity)`` so no cross-run
                               edge is fabricated, node/edge counts shown as
                               per-run means with the between-run range,
                               transition times pooled over every run.
        =====================  =================================================

        Parameters
        ----------
        output_format : DFGType, default="graphviz-object"
            As :meth:`EventLogger.generate_dfg`.
        run_number : int or str, optional
            Render this one replication. Mutually exclusive with
            ``across_runs=True``.
        across_runs : bool, default=False
            Render one combined map across every replication (see above).
        input_time_format : str, default="minutes"
            Time unit for durations and timestamps.
        warm_up : float, optional
            Discard events at or before this simulation time. With
            ``across_runs=True`` a missing ``warm_up`` warns, because start-up
            transient then feeds a stakeholder-facing aggregate.
        occupancy_metrics : bool, default=False
            Annotate queue/resource nodes with occupancy, via
            :func:`vidigi.analysis.activity_occupancy_stats`. With
            ``across_runs=True`` the figures are averaged over runs
            (``across_runs="average"``) - note this averages over the runs in
            which a step occurred, whereas the node counts zero-fill, so the
            two conventions differ for a step absent from some runs.
        occupancy_snapshot_interval : float, default=1
            Snapshot granularity for ``occupancy_metrics``.
        reshape_engine : {"numpy", "pandas"}, default="numpy"
            Which ``reshape_for_animations`` engine ``occupancy_metrics`` uses
            for its queue figures. Both give identical output; ``"numpy"`` is
            much faster, and ``"pandas"`` is the original implementation.
            Checked even when ``occupancy_metrics`` is off.
        **kwargs
            Forwarded to the renderer. An auto ``title`` (graphviz) or
            ``caption`` (cytoscape) is set unless you pass your own.

        Returns
        -------
        graphviz.Source or ipycytoscape widget or bytes

        Raises
        ------
        ValueError
            If both ``run_number`` and ``across_runs=True`` are given, or
            ``run_number`` is not a run in this trial.

        Notes
        -----
        For ``across_runs=True``:

        - Counts are **per replication** (pooled total / number of runs);
          the ``n=3.5 (1-7)`` annotation gives the between-run range. An edge
          seen fewer than ``min_frequency`` times per run on average is hidden
          by the cytoscape renderers' ``min_frequency=1`` default.
        - Transition ``probability`` is pooled (frequency-weighted across
          runs); with near-exchangeable replications the Simpson's-paradox
          risk of pooling is negligible.
        - Entities still in the system at a run's end have **truncated
          paths**, which under-weights long-pathway transitions and biases
          transition times downwards - the opposite of what a bottleneck
          analysis wants. Set ``warm_up`` and be wary of a heavily censored
          run.

        See Also
        --------
        EventLogger.generate_dfg : The single-run version.
        vidigi.process_mapping.discover_dfg : Edge discovery logic.
        get_event_duration_ci : A formal confidence interval on a transition
            time, rather than the between-run range shown here.
        """
        if run_number is not None and across_runs:
            raise ValueError(
                "Pass either `run_number=` (one replication) or "
                "`across_runs=True` (one combined cross-run graph), not both."
            )
        _validate_reshape_engine(reshape_engine, "reshape_engine")

        trial_df = self._trial_dataframe
        runs = sorted(trial_df["run_number"].unique().tolist())
        n_runs = len(runs)

        if not across_runs:
            if run_number is None:
                run_number = _representative_run(trial_df)
                note = " (representative — closest to median time in system)"
            else:
                if run_number not in self._run_index:
                    raise ValueError(
                        f"run_number={run_number!r} is not in this trial. "
                        f"Available runs: {runs}."
                    )
                note = ""
            label = f"Run {run_number} of {n_runs}{note}"
            if output_format in ("graphviz-object", "graphviz-image"):
                kwargs.setdefault("title", label)
            else:
                kwargs.setdefault("caption", label)
            return self.get_log_by_run(run_number).generate_dfg(
                output_format,
                input_time_format=input_time_format,
                warm_up=warm_up,
                occupancy_metrics=occupancy_metrics,
                occupancy_snapshot_interval=occupancy_snapshot_interval,
                reshape_engine=reshape_engine,
                **kwargs,
            )

        if warm_up is None:
            warnings.warn(
                "TrialLogger.generate_dfg(across_runs=True) is combining every "
                "replication with no warm-up period, so start-up transient is "
                "baked into the aggregate map. Pass `warm_up=` (the value you "
                "use elsewhere) unless the log is already trimmed.",
                UserWarning,
                stacklevel=2,
            )

        nodes, edges = _dfg_across_runs(
            trial_df,
            time_unit=input_time_format,
            warm_up=warm_up,
            occupancy_metrics=occupancy_metrics,
            occupancy_snapshot_interval=occupancy_snapshot_interval,
            reshape_engine=reshape_engine,
        )

        caveat = (
            f"{n_runs} replications combined — simulation output, not observed "
            "data. Counts are per-run means."
        )
        if output_format in ("graphviz-object", "graphviz-image"):
            kwargs.setdefault("title", caveat)
        else:
            kwargs.setdefault("caption", caveat)

        return _render_dfg(nodes, edges, output_format, input_time_format, **kwargs)

    def reshape_for_animations(self, *, run_number=None, **kwargs):
        """
        Reshape one run's event log into the per-snapshot frame the animation uses.

        Thin wrapper over `vidigi.prep.reshape_for_animations`, called on this
        trial directly. See that function for the full parameter list.

        Parameters
        ----------
        run_number : int or str, optional
            Which replication to reshape. Required if the trial holds more than
            one run - passing a multi-run trial without it raises `ValueError`.
        **kwargs
            Keyword arguments forwarded to `vidigi.prep.reshape_for_animations`
            (e.g. `every_x_time_units`, `limit_duration`, `step_snapshot_max`).

        Returns
        -------
        pandas.DataFrame
            One row per (entity, snapshot time) - the input to
            `generate_animation_df`.

        See Also
        --------
        vidigi.prep.reshape_for_animations : The underlying implementation.
        animate_activity_log : Run all three animation steps in one call.
        """
        return _reshape_for_animations(self, run_number=run_number, **kwargs)

    def animate_activity_log(
        self, event_position_df, *, scenario=None, run_number=None, **kwargs
    ):
        """
        Build an animated visualisation of one run in this trial.

        Thin wrapper over `vidigi.animation.animate_activity_log`, called on
        this trial directly. See that function for the full parameter list.

        Parameters
        ----------
        event_position_df : pandas.DataFrame
            The layout: an `x`/`y` position per event. Build it with
            `vidigi.utils.create_event_position_df` / `EventPosition`.
        scenario : object or dict, optional
            The parameters object (or `{name: count}` dict) that produced the
            run, used to draw one icon per available resource unit. Falls back
            to the trial's own `scenario` if not given.
        run_number : int or str, optional
            Which replication to animate. Required if the trial holds more than
            one run - passing a multi-run trial without it raises `ValueError`.
        **kwargs
            Additional keyword arguments forwarded to
            `vidigi.animation.animate_activity_log` (e.g. `every_x_time_units`,
            `limit_duration`, `plotly_height`, the appearance arguments).

        Returns
        -------
        plotly.graph_objects.Figure

        See Also
        --------
        vidigi.animation.animate_activity_log : The underlying implementation.
        reshape_for_animations : The first step, if you want to run the
            pipeline yourself.
        """
        if scenario is None:
            scenario = self.scenario
        return _animate_activity_log(
            self, event_position_df, scenario=scenario, run_number=run_number, **kwargs
        )

    def plot_duration_distribution(
        self,
        first_event,
        second_event,
        *,
        kind: DistributionKind = "hist",
        split_by: SplitBy | None = None,
        bins=None,
        match: MatchMode = "first",
        normalise: bool = False,
        highlight_bands: list[dict] | None = None,
        title: str | None = None,
        **kwargs,
    ):
        """
        Plot the distribution of durations between two events, across every run.

        Thin wrapper over `vidigi.plots.plot_duration_distribution`, called on
        this trial's combined dataframe. See that function for the full
        parameter list.

        Parameters
        ----------
        first_event, second_event : str
            The two events to measure the duration between.
        kind : {"hist", "box", "violin", "ecdf", "ridgeline", "heatmap"}, default="hist"
            Chart type. `"ridgeline"` and `"heatmap"` require `split_by` to be
            set - see `vidigi.plots.plot_duration_distribution` for the full
            explanation of each.
        split_by : {"run", "pathway"} or None, default=None
            If given, one trace (or, for `"heatmap"`, one row) per distinct
            value of that column.
        bins : int, sequence, or None, default=None
            Passed to `numpy.histogram` when `kind` is `"hist"`, `"ridgeline"`
            or `"heatmap"`.
        match : {"first", "last", "occurrence"}, default="first"
            How repeated occurrences of the two events are paired.
        normalise : bool, default=False
            For `kind="hist"` or `kind="heatmap"`: heights/cells as a
            probability density rather than raw counts. `"ridgeline"` always
            uses density, regardless of this argument.
        highlight_bands : list of dict, optional
            Shaded threshold zones drawn behind the chart, valid only for
            `kind="box"` or `kind="violin"` - see
            `vidigi.plots.plot_duration_distribution` for the dict shape.
        title : str, optional
            Figure title.
        **kwargs : dict
            Additional keyword arguments forwarded to
            `vidigi.analysis.event_durations` (e.g. `warm_up`, `entity_col_name`).

        Returns
        -------
        plotly.graph_objects.Figure

        See Also
        --------
        vidigi.plots.plot_duration_distribution : The underlying implementation.
        vidigi.analysis.event_durations : The underlying per-entity durations.
        """
        return _plot_duration_distribution(
            self._trial_dataframe,
            first_event,
            second_event,
            kind=kind,
            split_by=split_by,
            bins=bins,
            match=match,
            normalise=normalise,
            highlight_bands=highlight_bands,
            title=title,
            **kwargs,
        )

    def plot_metric_bar(
        self,
        event_pair_list: list[dict],
        what: DurationStat = "mean",
        exclude_incomplete: bool = True,
        across: Across = "entities",
        error_bars: ErrorBars | None = None,
        ci_level: float = 0.95,
        show_runs: bool = False,
        match: MatchMode = "first",
        warm_up: float = 0,
        interactive=True,
        **kwargs,
    ):
        """
        Plot a bar chart of event duration statistics for a list of event pairs.

        .. deprecated:: 2.0.0
            ``plot_metric_bar()`` will be removed in vidigi 3.0. Use
            ``plot_metric(event_pair_list, kind="bar", ...)`` instead - see
            `vidigi.plots.plot_metric` for why.

        Thin wrapper over `vidigi.plots.plot_metric_bar`, called on this trial's
        combined dataframe. See that function for the full parameter list.

        Parameters
        ----------
        event_pair_list : list of dict
            A list of dictionaries, each containing:

            - ``"label"`` (str): A label for the event pair.
            - ``"first_event"`` (str): The name of the first event.
            - ``"second_event"`` (str): The name of the second event.
        what : str, default="mean"
            The statistic to compute on event durations. See
            `vidigi.analysis.event_durations`'s module for the full set. When
            `across="runs"`, only a genuine per-replication statistic is
            accepted - see `vidigi.analysis.replication_means`.
        exclude_incomplete : bool, default=True
            If True, incomplete event durations (where the second event is missing)
            are excluded from the calculation. Must be True when `across="runs"`.
        across : {"entities", "runs"}, default="entities"
            Whether each bar is a statistic pooled over every entity (matching
            every prior release), or the mean of a per-replication statistic
            computed separately for each run. `error_bars` and `show_runs`
            both require `across="runs"`.
        error_bars : {"ci", "sd", "se", "range", "iqr"} or None, default=None
            The spread drawn as an error bar around each bar. `"ci"` requires
            the optional `scipy` dependency (`pip install vidigi[stats]`). See
            `vidigi.plots.plot_metric_bar` for the full explanation of each.
        ci_level : float, default=0.95
            Confidence level used when `error_bars="ci"`.
        show_runs : bool, default=False
            If True, overlays each replication's individual value as a
            semi-transparent point on top of its bar.
        match : {"first", "last", "occurrence"}, default="first"
            How repeated occurrences of the two events are paired. See
            `vidigi.analysis.event_durations`.
        warm_up : float, default=0
            Pairings whose `first_time` is before `warm_up` are excluded from
            every bar. See `vidigi.analysis.event_durations`'s same parameter.
        interactive : bool, default=True
            If True, returns an interactive Plotly bar chart. If False, static
            plotting is not currently supported (a message will be printed).
        **kwargs : dict
            Additional keyword arguments passed to ``plotly.express.bar`` (e.g.
            `title=`, `width=`).

        Returns
        -------
        plotly.graph_objs._figure.Figure or None
            An interactive Plotly bar chart if ``interactive=True``.
            Otherwise, prints a message and returns None.

        See Also
        --------
        plot_duration_distribution : The full distribution behind one of these bars.
        vidigi.plots.plot_metric_bar : The underlying implementation.

        Examples
        --------
        >>> event_pairs = [
        ...     {"label": "Start to End", "first_event": "start", "second_event": "end"},
        ...     {"label": "Check to Approve", "first_event": "check", "second_event": "approve"},
        ... ]
        >>> fig = obj.plot_metric_bar(event_pairs, what="mean")
        >>> fig.show()
        """
        if not interactive:
            print("Static plotting not currently supported - please use 'interactive'")
            return None

        return _plot_metric_bar(
            self._trial_dataframe,
            event_pair_list,
            what=what,
            exclude_incomplete=exclude_incomplete,
            across=across,
            error_bars=error_bars,
            ci_level=ci_level,
            show_runs=show_runs,
            match=match,
            warm_up=warm_up,
            **kwargs,
        )

    def plot_metric(
        self,
        event_pair_list: list[dict],
        *,
        kind: Literal["bar", "box", "violin"] = "bar",
        what: DurationStat = "mean",
        exclude_incomplete: bool = True,
        across: Across = "entities",
        error_bars: ErrorBars | None = None,
        ci_level: float = 0.95,
        show_runs: bool = False,
        highlight_bands: list[dict] | None = None,
        match: MatchMode = "first",
        warm_up: float = 0,
        **kwargs,
    ):
        """
        Plot event duration statistics for a list of event pairs, as a bar, box or violin.

        Thin wrapper over `vidigi.plots.plot_metric`, called on this trial's
        combined dataframe. See that function for the full parameter list.
        The `kind="bar"` replacement for the deprecated `plot_metric_bar`.

        Parameters
        ----------
        event_pair_list : list of dict
            A list of dictionaries, each containing:

            - ``"label"`` (str): A label for the event pair.
            - ``"first_event"`` (str): The name of the first event.
            - ``"second_event"`` (str): The name of the second event.
        kind : {"bar", "box", "violin"}, default="bar"
            Chart type. `"box"`/`"violin"` draw the full per-replication
            distribution for each pair instead of a bar, and require
            `across="runs"`.
        what : str, default="mean"
            The statistic to compute on event durations. See
            `vidigi.analysis.event_durations`'s module for the full set. When
            `across="runs"`, only a genuine per-replication statistic is
            accepted - see `vidigi.analysis.replication_means`.
        exclude_incomplete : bool, default=True
            If True, incomplete event durations (where the second event is missing)
            are excluded from the calculation. Must be True when `across="runs"`.
        across : {"entities", "runs"}, default="entities"
            Whether each bar/box/violin is a statistic pooled over every
            entity, or built from a per-replication statistic computed
            separately for each run. `error_bars`, `show_runs` and
            `kind="box"`/`"violin"` all require `across="runs"`.
        error_bars : {"ci", "sd", "se", "range", "iqr"} or None, default=None
            The spread drawn as an error bar around each bar. Only valid with
            `kind="bar"`. `"ci"` requires the optional `scipy` dependency
            (`pip install vidigi[stats]`). See `vidigi.plots.plot_metric_bar`
            for the full explanation of each.
        ci_level : float, default=0.95
            Confidence level used when `error_bars="ci"`.
        show_runs : bool, default=False
            If True, overlays each replication's individual value - a
            semi-transparent point for `kind="bar"`, the trace's own points
            (`boxpoints="all"`/`points="all"`) for `kind="box"`/`"violin"`.
        highlight_bands : list of dict, optional
            Shaded threshold zones drawn behind the chart - see
            `vidigi.plots.plot_duration_distribution` for the dict shape.
        match : {"first", "last", "occurrence"}, default="first"
            How repeated occurrences of the two events are paired. See
            `vidigi.analysis.event_durations`.
        warm_up : float, default=0
            Pairings whose `first_time` is before `warm_up` are excluded from
            every bar/box/violin. See `vidigi.analysis.event_durations`'s
            same parameter.
        **kwargs : dict
            Additional keyword arguments forwarded to
            `vidigi.analysis.event_durations` (e.g. `entity_col_name`,
            `run_col_name`).

        Returns
        -------
        plotly.graph_objects.Figure

        See Also
        --------
        plot_metric_bar : Deprecated - the `kind="bar"`-only predecessor to this method.
        plot_duration_distribution : A box/violin of raw per-entity durations for a single pair.
        vidigi.plots.plot_metric : The underlying implementation.

        Examples
        --------
        >>> event_pairs = [
        ...     {"label": "Start to End", "first_event": "start", "second_event": "end"},
        ... ]
        >>> fig = obj.plot_metric(event_pairs, kind="box", across="runs")
        >>> fig.show()
        """
        return _plot_metric(
            self._trial_dataframe,
            event_pair_list,
            kind=kind,
            what=what,
            exclude_incomplete=exclude_incomplete,
            across=across,
            error_bars=error_bars,
            ci_level=ci_level,
            show_runs=show_runs,
            highlight_bands=highlight_bands,
            match=match,
            warm_up=warm_up,
            **kwargs,
        )

    def plot_queue_size(
        self,
        event_list: list[str],
        limit_duration,
        every_x_time_units=1,
        interactive=True,
        show_all_runs=True,
        shared_y_axis=True,
        highlight_bands: list[dict] | None = None,
        warm_up: int = 0,
        backend: PlotBackend = "express",
        reshape_engine: ReshapeEngine = "numpy",
        **kwargs,
    ):
        """
        Plot the size of one or more queues over time across simulation runs.

        Thin wrapper over `vidigi.plots.plot_queue_size`, called on this trial's
        combined dataframe.

        Parameters
        ----------
        event_list : list of str
            List of event types (e.g., `"queue_enter"`, `"queue_exit"`)
            to include in the plot.
        limit_duration : int or float
            Maximum simulation duration (time units) to include in the plot.
        every_x_time_units : int, default=1
            Time granularity for snapshots. Larger values aggregate queue size
            over coarser time intervals.
        interactive : bool, default=True
            If True, generates an interactive Plotly figure. Static plotting is
            not currently implemented.
        show_all_runs : bool, default=True
            If True, plots all runs with semi-transparent lines and overlays
            the mean trajectory. If False, only the mean trajectory is plotted.
        highlight_bands : list of dict, optional
            Shaded threshold zones drawn behind the chart - see
            `vidigi.plots.plot_duration_distribution` for the dict shape.
        warm_up : int, default=0
            Time at which the plotted window begins. Snapshots run from `warm_up`
            to `limit_duration`. See `vidigi.prep.reshape_for_animations` for why
            this - and not filtering the log by time - is the correct way to
            discard a warm-up period. The default of `0` is a no-op.
        backend : {"express", "go"}, default="express"
            Which plotly API builds the figure. See `vidigi.plots.plot_queue_size`
            for the full explanation - in short, `"go"` gives every trace a
            deterministic name and order instead of `px`'s automatic grouping,
            which some callers find easier to target when restyling the figure
            afterwards. `**kwargs` is ignored when `backend="go"`.
        reshape_engine : {"numpy", "pandas"}, default="numpy"
            Which `reshape_for_animations` engine counts the queues. Both give
            identical output; "numpy" is much faster, and "pandas" is the
            original implementation. See `vidigi.plots.plot_queue_size`.
        **kwargs
            Additional keyword arguments passed to `plotly.express.line`. Ignored
            (with a warning) when `backend="go"`.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            Interactive Plotly figure containing the queue size plot.

        Notes
        -----
        - When multiple event types are specified, they are faceted in separate
        panels if `show_all_runs=False`.
        - Queue lengths are **not** capped at `step_snapshot_max`, unlike the
        animation functions, so long queues are plotted at their full length
        rather than flattening off. Reshaping without that cap uses more memory
        than an equivalent animation would.
        - Snapshots at which an event has nobody queuing are plotted as zero
        rather than omitted, so a queue that empties is drawn dropping to the
        axis and the mean is taken across every run. An event in `event_list`
        that occurs in no run is plotted as zero throughout, with a warning.
        - If `interactive=False`, no plot is returned and a message is printed
        instead.

        See Also
        --------
        vidigi.plots.plot_queue_size : The underlying implementation.
        vidigi.analysis.queue_size_over_time : The underlying per-run, per-snapshot counts.

        Examples
        --------
        >>> sim.plot_queue_size(
        ...     event_list=["queue_enter", "queue_exit"],
        ...     limit_duration=500,
        ...     every_x_time_units=5,
        ...     show_all_runs=True
        ... )
        <plotly.graph_objs._figure.Figure>
        """
        if not interactive:
            print("Static plotting not currently supported - please use 'interactive'")
            return None

        return _plot_queue_size(
            self._trial_dataframe,
            event_list,
            limit_duration,
            every_x_time_units=every_x_time_units,
            warm_up=warm_up,
            show_all_runs=show_all_runs,
            shared_y_axis=shared_y_axis,
            highlight_bands=highlight_bands,
            backend=backend,
            reshape_engine=reshape_engine,
            **kwargs,
        )

    def plot_resource_utilisation(
        self,
        *,
        by: ResourceUtilisationBy = "step",
        metric: ResourceMetric = "utilisation",
        kind: Literal["bar", "box", "violin"] = "bar",
        error_bars: ErrorBars | None = "ci",
        ci_level: float = 0.95,
        show_runs: bool = True,
        highlight_bands: list[dict] | None = None,
        sort_by: Literal["value"] | None = None,
        scenario=None,
        resource_map: dict | None = None,
        event_position_df: pd.DataFrame | None = None,
        resource_capacities: dict | None = None,
        capacity: Literal["infer"] | None = None,
        warm_up: float = 0,
        limit_duration: float | None = None,
        unclosed: UnclosedResourceUse = "censor",
        resource_col_name: str | None = None,
        **kwargs,
    ):
        """
        Plot a bar chart of resource utilisation, one bar per group, across runs.

        Thin wrapper over `vidigi.plots.plot_resource_utilisation`, called on
        this trial's combined dataframe. See that function for the full
        parameter list.

        Parameters
        ----------
        by : {"step", "resource", "run"}, default="step"
            What each bar summarises. See `vidigi.analysis.resource_utilisation`.
        metric : {"busy_time", "mean_in_use", "utilisation"}, default="utilisation"
            Which quantity is the bar height. Falls back to `"mean_in_use"`,
            with a warning, if no capacity was resolved for any group.
        kind : {"bar", "box", "violin"}, default="bar"
            Chart type. `"box"`/`"violin"` draw the full per-run distribution
            for each group instead of a bar - `error_bars` is not valid with
            either.
        error_bars : {"ci", "sd", "se", "range", "iqr"} or None, default="ci"
            The spread drawn as an error bar around each bar, computed over
            the per-run values. Only valid with `kind="bar"`. `"ci"` requires
            the optional `scipy` dependency (`pip install vidigi[stats]`).
        ci_level : float, default=0.95
            Confidence level used when `error_bars="ci"`.
        show_runs : bool, default=True
            If True, overlays each run's individual value - a
            semi-transparent point for `kind="bar"`, the trace's own points
            (`boxpoints="all"`/`points="all"`) for `kind="box"`/`"violin"`.
        highlight_bands : list of dict, optional
            Shaded threshold zones drawn behind the chart - see
            `vidigi.plots.plot_duration_distribution` for the dict shape.
        sort_by : {"value"} or None, default=None
            If `"value"`, bars are ordered by descending metric value.
        scenario, resource_map, event_position_df, resource_capacities, capacity :
            Capacity resolution - see
            `vidigi.analysis._resolve_resource_capacities` for the four
            routes. Unused when `by="resource"`. `scenario` defaults to the one
            attached to this `TrialLogger` (if any) when not passed here.
        warm_up : float, default=0
            Start of the analysis window.
        limit_duration : float, optional
            End of the analysis window. `None` (default) uses the latest time
            seen anywhere in the trial.
        unclosed : {"censor", "drop"}, default="censor"
            How an entity still holding a resource at the end of the window is
            handled. See `vidigi.analysis.resource_use_intervals`.
        resource_col_name : str, optional
            Which column identifies the physical resource for `by="resource"`.
            `None` (the default) uses `"unique_resource_id"` if that column is
            present on this trial's log, else `"resource_id"` - so a model
            built with `VidigiStore(..., label=...)` and logging
            `unique_resource_id` alongside `resource_id` (see
            `vidigi.resources.VidigiStore`) gets a collision-proof breakdown
            with no extra argument here. Pass an explicit column name to
            override.
        **kwargs : dict
            Additional keyword arguments forwarded to
            `vidigi.plots.plot_resource_utilisation` (e.g. `entity_col_name`,
            `time_col_name`, `run_col_name`).

        Returns
        -------
        plotly.graph_objects.Figure

        See Also
        --------
        vidigi.plots.plot_resource_utilisation : The underlying implementation.
        get_resource_utilisation : The underlying per-run, per-group summary.
        """
        if scenario is None:
            scenario = self.scenario
        trial_dataframe = self._trial_dataframe
        return _plot_resource_utilisation(
            trial_dataframe,
            by=by,
            metric=metric,
            kind=kind,
            error_bars=error_bars,
            ci_level=ci_level,
            show_runs=show_runs,
            highlight_bands=highlight_bands,
            sort_by=sort_by,
            scenario=scenario,
            resource_map=resource_map,
            event_position_df=event_position_df,
            resource_capacities=resource_capacities,
            capacity=capacity,
            warm_up=warm_up,
            limit_duration=limit_duration,
            unclosed=unclosed,
            resource_col_name=self._resolve_resource_col_name(
                resource_col_name, trial_dataframe
            ),
            **kwargs,
        )

    def plot_resource_utilisation_over_time(
        self,
        *,
        every_x_time_units: float = 1,
        warm_up: float = 0,
        limit_duration: float | None = None,
        as_proportion: bool = False,
        show_all_runs: bool = True,
        shared_y_axis: bool = True,
        highlight_bands: list[dict] | None = None,
        scenario=None,
        resource_map: dict | None = None,
        event_position_df: pd.DataFrame | None = None,
        resource_capacities: dict | None = None,
        capacity: Literal["infer"] | None = None,
        resource_col_name: str | None = None,
        **kwargs,
    ):
        """
        Plot how many units of each resource step were in use over time, across runs.

        Thin wrapper over `vidigi.plots.plot_resource_utilisation_over_time`,
        called on this trial's combined dataframe. See that function for the
        full parameter list.

        Parameters
        ----------
        every_x_time_units : float, default=1
            Time granularity for snapshots.
        warm_up : float, default=0
            Time at which the plotted window begins.
        limit_duration : float, optional
            End of the plotted window. `None` (default) uses the latest time
            seen anywhere in the trial.
        as_proportion : bool, default=False
            If True, each step's count is divided by its resolved capacity, so
            the y-axis is a proportion in use rather than a raw count. Requires
            a capacity to be resolvable for every step plotted.
        show_all_runs : bool, default=True
            If True, plots every run with semi-transparent lines and overlays
            the mean trajectory.
        shared_y_axis : bool, default=True
            If True (and more than one step is plotted), every facet shares a
            y-axis range.
        highlight_bands : list of dict, optional
            Shaded threshold zones drawn behind the chart - see
            `vidigi.plots.plot_duration_distribution` for the dict shape.
            Spans every facet when more than one step is plotted.
        scenario, resource_map, event_position_df, resource_capacities, capacity :
            Capacity resolution, used only when `as_proportion=True`. `scenario`
            defaults to the one attached to this `TrialLogger` (if any) when not
            passed here.
        resource_col_name : str, optional
            Which column identifies the physical resource, used to pair
            `resource_use`/`resource_use_end` bouts. `None` (the default)
            uses `"unique_resource_id"` if that column is present on this
            trial's log, else `"resource_id"` - see `get_resource_utilisation`'s
            same parameter for why. Pass an explicit column name to override.
        **kwargs : dict
            Additional keyword arguments forwarded to
            `vidigi.plots.plot_resource_utilisation_over_time` (e.g.
            `entity_col_name`, `time_col_name`, `run_col_name`).

        Returns
        -------
        plotly.graph_objects.Figure

        Notes
        -----
        Traces use `line_shape="hv"` - occupancy is a step function, and linear
        interpolation between snapshots would draw fractional resource counts
        that never existed.

        See Also
        --------
        vidigi.plots.plot_resource_utilisation_over_time : The underlying implementation.
        vidigi.analysis.resource_occupancy_over_time : The underlying per-run, per-snapshot counts.
        """
        if scenario is None:
            scenario = self.scenario
        trial_dataframe = self._trial_dataframe
        return _plot_resource_utilisation_over_time(
            trial_dataframe,
            every_x_time_units=every_x_time_units,
            warm_up=warm_up,
            limit_duration=limit_duration,
            as_proportion=as_proportion,
            show_all_runs=show_all_runs,
            shared_y_axis=shared_y_axis,
            highlight_bands=highlight_bands,
            scenario=scenario,
            resource_map=resource_map,
            event_position_df=event_position_df,
            resource_capacities=resource_capacities,
            capacity=capacity,
            resource_col_name=self._resolve_resource_col_name(
                resource_col_name, trial_dataframe
            ),
            **kwargs,
        )

    def plot_warm_up_diagnostic(
        self,
        *,
        series: Literal["queue", "occupancy", "duration"] = "queue",
        event: str | None = None,
        first_event: str | None = None,
        second_event: str | None = None,
        method: WarmUpMethod = "welch",
        windows: Sequence[int] = (5, 10, 20),
        every_x_time_units: float = 1,
        limit_duration: float | None = None,
        show_ensemble: bool = True,
        show_runs: bool = False,
        reshape_engine: ReshapeEngine = "numpy",
        **kwargs,
    ):
        """
        Plot a Welch (or cumulative-mean) diagnostic for choosing `warm_up=`.

        Thin wrapper over `vidigi.plots.plot_warm_up_diagnostic`, called on
        this trial's combined dataframe. See that function for the full
        parameter list.

        Parameters
        ----------
        series : {"queue", "occupancy", "duration"}, default="queue"
            What per-run series to diagnose. See
            `vidigi.plots.plot_warm_up_diagnostic`.
        event : str, optional
            The queue's or resource step's event name. Required, and only
            used, for `series="queue"`/`"occupancy"`.
        first_event, second_event : str, optional
            The two events to pair. Required, and only used, for
            `series="duration"`.
        method : {"welch", "cumulative", "none"}, default="welch"
            Smoothing procedure - see `vidigi.analysis.welch_moving_average`.
        windows : sequence of int, default=(5, 10, 20)
            Window half-widths to overlay when `method="welch"`.
        every_x_time_units : float, default=1
            Snapshot granularity. Only used for `series="queue"`/`"occupancy"`.
        limit_duration : float, optional
            End of the window snapshots are taken over. `None` (default)
            uses the latest time seen anywhere in the trial.
        show_ensemble : bool, default=True
            If True, also draws the raw (unsmoothed) ensemble-average series.
        show_runs : bool, default=False
            If True, also draws every individual replication's own raw
            series, at `opacity=0.2` under one shared legend entry. See
            `vidigi.plots.plot_warm_up_diagnostic`.
        reshape_engine : {"numpy", "pandas"}, default="numpy"
            Which `reshape_for_animations` engine counts the queue for
            `series="queue"`. Both give identical output; "numpy" is much
            faster, and "pandas" is the original implementation. See
            `vidigi.plots.plot_warm_up_diagnostic`.
        **kwargs : dict
            Additional keyword arguments forwarded to
            `vidigi.plots.plot_warm_up_diagnostic` (e.g. `entity_col_name`,
            `time_col_name`, `run_col_name`, `match=` for `series="duration"`).

        Returns
        -------
        plotly.graph_objects.Figure

        See Also
        --------
        vidigi.plots.plot_warm_up_diagnostic : The underlying implementation.
        vidigi.analysis.welch_moving_average : The underlying smoothing procedure.
        """
        return _plot_warm_up_diagnostic(
            self._trial_dataframe,
            series=series,
            event=event,
            first_event=first_event,
            second_event=second_event,
            method=method,
            windows=windows,
            every_x_time_units=every_x_time_units,
            limit_duration=limit_duration,
            show_ensemble=show_ensemble,
            show_runs=show_runs,
            reshape_engine=reshape_engine,
            **kwargs,
        )

    def get_outlier_runs(
        self,
        first_event,
        second_event,
        *,
        what: DurationStat = "mean",
        match: MatchMode = "first",
        warm_up: float = 0,
        iqr_multiplier: float = 1.5,
        **kwargs,
    ):
        """
        Flag replications whose duration statistic is a statistical outlier.

        Thin wrapper over `vidigi.analysis.event_durations`,
        `replication_means` and `vidigi.analysis.flag_outlier_runs`, called
        on this trial's combined dataframe.

        Parameters
        ----------
        first_event, second_event : str
            The two events to pair. See `vidigi.analysis.event_durations`.
        what : str, default="mean"
            The per-replication statistic to compute. See
            `vidigi.analysis.replication_means`.
        match : {"first", "last", "occurrence"}, default="first"
            How repeated occurrences of the two events are paired.
        warm_up : float, default=0
            Pairings whose `first_time` is before `warm_up` are excluded.
            See `vidigi.analysis.event_durations`'s same parameter.
        iqr_multiplier : float, default=1.5
            Fence width in IQRs. See `vidigi.analysis.flag_outlier_runs`.
        **kwargs : dict
            Additional keyword arguments passed to the chosen statistic,
            e.g. `q=0.9` for `what="quantile"`.

        Returns
        -------
        pandas.DataFrame
            One row per run, with `value`, `lower_fence`, `upper_fence` and
            `is_outlier` columns - see `vidigi.analysis.flag_outlier_runs`.

        Raises
        ------
        ValueError
            If no complete pairs are found in any run, or `iqr_multiplier`
            is negative.

        See Also
        --------
        vidigi.analysis.flag_outlier_runs : The underlying implementation.
        get_replication_precision : A different per-replication diagnostic (precision, not outliers).
        """
        durations = self.get_event_durations(
            first_event, second_event, match=match, warm_up=warm_up
        )
        run_values = replication_means(durations, what=what, **kwargs)
        if run_values.empty:
            raise ValueError(
                f"No complete '{first_event}' -> '{second_event}' pairs were "
                f"found in any run to compute a per-replication statistic from."
            )
        return flag_outlier_runs(run_values, iqr_multiplier=iqr_multiplier)

    def plot_outlier_runs(
        self,
        first_event,
        second_event,
        **kwargs,
    ):
        """
        Plot a horizontal beeswarm of per-replication values, flagging outliers.

        Thin wrapper over `vidigi.plots.plot_outlier_runs`, called on this
        trial's combined dataframe. See that function for the full
        parameter list.

        Parameters
        ----------
        first_event, second_event : str
            The two events to pair. See `vidigi.analysis.event_durations`.
        **kwargs : dict
            Additional keyword arguments forwarded to
            `vidigi.plots.plot_outlier_runs` (e.g. `what=`, `iqr_multiplier=`,
            `marker_size=`, `spacing=`).

        Returns
        -------
        plotly.graph_objects.Figure

        Raises
        ------
        ValueError
            If no complete pairs are found in any run, or `iqr_multiplier`
            is negative.

        See Also
        --------
        vidigi.plots.plot_outlier_runs : The underlying implementation.
        get_outlier_runs : The underlying per-run table.
        """
        return _plot_outlier_runs(
            self._trial_dataframe,
            first_event,
            second_event,
            **kwargs,
        )

    def get_replication_precision(
        self,
        first_event,
        second_event,
        *,
        what: DurationStat = "mean",
        ci_level: float = 0.95,
        deviation_threshold: float = 0.05,
        match: MatchMode = "first",
        **kwargs,
    ):
        """
        Running confidence-interval precision as replications accumulate.

        Thin wrapper over `vidigi.analysis.event_durations`,
        `replication_means` and `vidigi.analysis.replication_precision`,
        called on this trial's combined dataframe.

        Parameters
        ----------
        first_event, second_event : str
            The two events to pair. See `vidigi.analysis.event_durations`.
        what : str, default="mean"
            The per-replication statistic to compute. See
            `vidigi.analysis.replication_means`.
        ci_level : float, default=0.95
            Confidence level for each cumulative interval.
        deviation_threshold : float, default=0.05
            Relative half-width threshold used for `stays_below_threshold` -
            see `vidigi.analysis.replication_precision`.
        match : {"first", "last", "occurrence"}, default="first"
            How repeated occurrences of the two events are paired.
        **kwargs : dict
            Additional keyword arguments forwarded to
            `vidigi.analysis.event_durations` (e.g. `run_col_name`).

        Returns
        -------
        pandas.DataFrame
            One row per replication count k - see
            `vidigi.analysis.replication_precision`.

        Raises
        ------
        ValueError
            If no complete pairs are found in any run.
        ImportError
            If `scipy` is not installed - see
            `vidigi.analysis.mean_confidence_interval`.

        See Also
        --------
        vidigi.analysis.replication_precision : The underlying implementation.
        plot_replication_analysis : Plots this table.
        """
        durations = event_durations(
            self._trial_dataframe,
            first_event,
            second_event,
            match=match,
            keep_incomplete=False,
            **kwargs,
        )
        run_values = replication_means(durations, what=what)["value"]
        if run_values.empty:
            raise ValueError(
                f"No complete '{first_event}' -> '{second_event}' pairs were "
                f"found in any run to compute a per-replication statistic from."
            )
        return replication_precision(
            run_values, ci_level=ci_level, deviation_threshold=deviation_threshold
        )

    def plot_replication_analysis(
        self,
        first_event,
        second_event,
        *,
        what: DurationStat = "mean",
        ci_level: float = 0.95,
        deviation_threshold: float = 0.05,
        show_deviation: bool = True,
        match: MatchMode = "first",
        **kwargs,
    ):
        """
        Plot cumulative-mean precision against replication count.

        Thin wrapper over `vidigi.plots.plot_replication_analysis`, called on
        this trial's combined dataframe. See that function for the full
        parameter list.

        Parameters
        ----------
        first_event, second_event : str
            The two events to pair. See `vidigi.analysis.event_durations`.
        what : str, default="mean"
            The per-replication statistic to compute.
        ci_level : float, default=0.95
            Confidence level for each cumulative interval.
        deviation_threshold : float, default=0.05
            Relative half-width threshold - drawn as a reference line and
            used for the recommended-replication-count annotation.
        show_deviation : bool, default=True
            If True, draws the relative half-width in a second panel below
            the mean+CI panel.
        match : {"first", "last", "occurrence"}, default="first"
            How repeated occurrences of the two events are paired.
        **kwargs : dict
            Additional keyword arguments forwarded to
            `vidigi.plots.plot_replication_analysis` (e.g. `run_col_name`).

        Returns
        -------
        plotly.graph_objects.Figure

        See Also
        --------
        vidigi.plots.plot_replication_analysis : The underlying implementation.
        get_replication_precision : The underlying per-k table.
        """
        return _plot_replication_analysis(
            self._trial_dataframe,
            first_event,
            second_event,
            what=what,
            ci_level=ci_level,
            deviation_threshold=deviation_threshold,
            show_deviation=show_deviation,
            match=match,
            **kwargs,
        )

    def _check_other_is_trial_logger(self, other) -> None:
        if not isinstance(other, TrialLogger):
            raise TypeError(
                f"`other` must be a TrialLogger; got {type(other).__name__}."
            )

    def compare_event_duration_stat(
        self,
        other: "TrialLogger",
        first_event,
        second_event,
        *,
        what: DurationStat = "mean",
        ci_level: float = 0.95,
        match: MatchMode = "first",
        warm_up: float = 0,
        label_a: str | None = None,
        label_b: str | None = None,
        **kwargs,
    ):
        """
        Compare a duration statistic between this trial and another scenario.

        Thin wrapper over `vidigi.analysis.compare_replication_values`,
        computing each trial's per-replication values via
        `get_event_durations` + `replication_means`, then comparing them - a
        two-independent-sample confidence-interval-overlap check plus a
        Welch's t-test, the "scenario comparison highlighter" for
        event-duration metrics.

        Parameters
        ----------
        other : TrialLogger
            The trial to compare against.
        first_event, second_event : str
            The two events to pair. See `vidigi.analysis.event_durations`.
        what : str, default="mean"
            The per-replication statistic to compute. See
            `vidigi.analysis.replication_means`.
        ci_level : float, default=0.95
            Confidence level for each side's interval and the significance
            test.
        match : {"first", "last", "occurrence"}, default="first"
            How repeated occurrences of the two events are paired.
        warm_up : float, default=0
            Pairings whose `first_time` is before `warm_up` are excluded.
        label_a, label_b : str, optional
            Names for each scenario. Default to this trial's and `other`'s
            `.label`, falling back to `"A"`/`"B"` if neither has one.
        **kwargs : dict
            Additional keyword arguments passed to the chosen statistic,
            e.g. `q=0.9` for `what="quantile"`.

        Returns
        -------
        vidigi.analysis.ScenarioComparison

        Raises
        ------
        TypeError
            If `other` is not a `TrialLogger`.
        ValueError
            If no complete pairs are found in any run of either trial.
        ImportError
            If `scipy` is not installed.

        See Also
        --------
        vidigi.analysis.compare_replication_values : The underlying implementation.
        plot_event_duration_comparison : Plots this comparison.
        compare_resource_utilisation : The resource-utilisation analogue.
        """
        self._check_other_is_trial_logger(other)
        label_a = label_a or self.label or "A"
        label_b = label_b or other.label or "B"

        durations_a = self.get_event_durations(
            first_event, second_event, match=match, warm_up=warm_up
        )
        durations_b = other.get_event_durations(
            first_event, second_event, match=match, warm_up=warm_up
        )
        values_a = replication_means(durations_a, what=what, **kwargs)["value"]
        values_b = replication_means(durations_b, what=what, **kwargs)["value"]
        if values_a.empty or values_b.empty:
            raise ValueError(
                f"No complete '{first_event}' -> '{second_event}' pairs were "
                f"found in any run of one or both trials."
            )
        return compare_replication_values(
            values_a, values_b, label_a=label_a, label_b=label_b, ci_level=ci_level
        )

    def plot_event_duration_comparison(
        self, other: "TrialLogger", first_event, second_event, **kwargs
    ):
        """
        Plot a bar chart comparing a duration statistic between this trial and another.

        Thin wrapper over `vidigi.plots.plot_scenario_comparison`, called on
        this trial's and `other`'s combined dataframes. See that function
        for the full parameter list.

        Parameters
        ----------
        other : TrialLogger
            The trial to compare against.
        first_event, second_event : str
            The two events to pair. See `vidigi.analysis.event_durations`.
        **kwargs : dict
            Additional keyword arguments forwarded to
            `vidigi.plots.plot_scenario_comparison` (e.g. `what=`,
            `ci_level=`, `label_a=`, `label_b=`, `highlight_bands=`).

        Returns
        -------
        plotly.graph_objects.Figure

        Raises
        ------
        TypeError
            If `other` is not a `TrialLogger`.

        See Also
        --------
        vidigi.plots.plot_scenario_comparison : The underlying implementation.
        compare_event_duration_stat : The underlying numbers.
        """
        self._check_other_is_trial_logger(other)
        kwargs.setdefault("label_a", self.label or "A")
        kwargs.setdefault("label_b", other.label or "B")
        return _plot_scenario_comparison(
            self._trial_dataframe,
            other._trial_dataframe,
            first_event,
            second_event,
            **kwargs,
        )

    def compare_resource_utilisation(
        self,
        other: "TrialLogger",
        *,
        metric: ResourceMetric = "utilisation",
        ci_level: float = 0.95,
        label_a: str | None = None,
        label_b: str | None = None,
        **kwargs,
    ):
        """
        Compare a resource utilisation metric between this trial and another scenario.

        Thin wrapper over `vidigi.analysis.compare_replication_values`,
        computing each trial's per-run `metric` via
        `get_resource_utilisation(by="run")`, then comparing them - the
        resource-utilisation analogue of `compare_event_duration_stat`.
        Always pools every step/resource together into one blended per-run
        figure (`by="run"`, see `vidigi.analysis.resource_utilisation`); to
        compare one specific step or resource instead, call
        `get_resource_utilisation(by=...)` on each trial and pass the
        `metric` column straight into
        `vidigi.analysis.compare_replication_values`.

        Parameters
        ----------
        other : TrialLogger
            The trial to compare against.
        metric : {"utilisation", "busy_time", "mean_in_use"}, default="utilisation"
            Which `vidigi.analysis.resource_utilisation` column to compare.
        ci_level : float, default=0.95
            Confidence level for each side's interval and the significance
            test.
        label_a, label_b : str, optional
            Names for each scenario. Default to this trial's and `other`'s
            `.label`, falling back to `"A"`/`"B"` if neither has one.
        **kwargs : dict
            Additional keyword arguments forwarded to
            `get_resource_utilisation` on both trials (e.g. `scenario=`,
            `warm_up=`).

        Returns
        -------
        vidigi.analysis.ScenarioComparison

        Raises
        ------
        TypeError
            If `other` is not a `TrialLogger`.
        ValueError
            If `metric` is not a resource-utilisation column.
        ImportError
            If `scipy` is not installed.

        See Also
        --------
        vidigi.analysis.compare_replication_values : The underlying implementation.
        compare_event_duration_stat : The event-duration analogue.
        """
        self._check_other_is_trial_logger(other)
        if metric not in ("utilisation", "busy_time", "mean_in_use"):
            raise ValueError(
                f"`metric` must be one of 'utilisation', 'busy_time', "
                f"'mean_in_use'; got {metric!r}."
            )
        label_a = label_a or self.label or "A"
        label_b = label_b or other.label or "B"

        values_a = self.get_resource_utilisation(by="run", **kwargs)[metric]
        values_b = other.get_resource_utilisation(by="run", **kwargs)[metric]
        return compare_replication_values(
            values_a, values_b, label_a=label_a, label_b=label_b, ci_level=ci_level
        )

    def plot_resource_utilisation_comparison(
        self,
        other: "TrialLogger",
        *,
        metric: ResourceMetric = "utilisation",
        ci_level: float = 0.95,
        label_a: str | None = None,
        label_b: str | None = None,
        scenario_a=None,
        scenario_b=None,
        highlight_bands: list[dict] | None = None,
        **kwargs,
    ):
        """
        Plot a bar chart comparing a resource utilisation metric between two trials.

        Thin wrapper over `vidigi.plots.plot_resource_utilisation_comparison`,
        called on this trial's and `other`'s combined dataframes - the plot
        counterpart to `compare_resource_utilisation`, as
        `plot_event_duration_comparison` is to `compare_event_duration_stat`.

        Parameters
        ----------
        other : TrialLogger
            The trial to compare against.
        metric : {"utilisation", "busy_time", "mean_in_use"}, default="utilisation"
            Which `vidigi.analysis.resource_utilisation` column to compare.
        ci_level : float, default=0.95
            Confidence level for each side's interval and the significance
            test.
        label_a, label_b : str, optional
            Names for each scenario. Default to this trial's and `other`'s
            `.label`, falling back to `"A"`/`"B"` if neither has one.
        scenario_a, scenario_b : object or dict, optional
            Capacity-resolution `scenario` for each trial - see
            `vidigi.analysis._resolve_resource_capacities`. Default to this
            trial's and `other`'s own attached `.scenario`, exactly as
            `get_resource_utilisation` defaults `scenario=self.scenario`.
        highlight_bands : list of dict, optional
            Shaded threshold zones drawn behind the chart - see
            `vidigi.plots.plot_duration_distribution` for the dict shape.
        **kwargs : dict
            Additional keyword arguments forwarded to
            `vidigi.plots.plot_resource_utilisation_comparison` for both
            trials (e.g. `resource_map=`, `warm_up=`).

        Returns
        -------
        plotly.graph_objects.Figure

        Raises
        ------
        TypeError
            If `other` is not a `TrialLogger`.
        ValueError
            If `metric` is not a resource-utilisation column, or either
            trial has no runs to compare.
        ImportError
            If `scipy` is not installed.

        See Also
        --------
        vidigi.plots.plot_resource_utilisation_comparison : The underlying implementation.
        compare_resource_utilisation : The underlying numbers.
        """
        self._check_other_is_trial_logger(other)
        label_a = label_a or self.label or "A"
        label_b = label_b or other.label or "B"
        if scenario_a is None:
            scenario_a = self.scenario
        if scenario_b is None:
            scenario_b = other.scenario
        return _plot_resource_utilisation_comparison(
            self._trial_dataframe,
            other._trial_dataframe,
            metric=metric,
            ci_level=ci_level,
            label_a=label_a,
            label_b=label_b,
            scenario_a=scenario_a,
            scenario_b=scenario_b,
            highlight_bands=highlight_bands,
            **kwargs,
        )

    def get_entity_metric_by_arrival(
        self,
        first_event,
        second_event,
        *,
        arrival_event: str = "arrival",
        match: MatchMode = "first",
        **kwargs,
    ):
        """
        Per-entity duration joined with each entity's arrival time.

        Thin wrapper over `vidigi.analysis.entity_metric_by_arrival`, called on
        this trial's combined dataframe.

        Parameters
        ----------
        first_event, second_event : str
            The two events to pair. See `vidigi.analysis.event_durations`.
        arrival_event : str, default="arrival"
            The event marking an entity's arrival.
        match : {"first", "last", "occurrence"}, default="first"
            How repeated occurrences of the two events are paired. Does not
            affect the arrival-time lookup.
        **kwargs : dict
            Additional keyword arguments forwarded to
            `vidigi.analysis.entity_metric_by_arrival` (e.g. `run_col_name`).

        Returns
        -------
        pandas.DataFrame

        See Also
        --------
        vidigi.analysis.entity_metric_by_arrival : The underlying implementation.
        plot_metric_vs_arrival_time : The matching chart.
        """
        return entity_metric_by_arrival(
            self._trial_dataframe,
            first_event,
            second_event,
            arrival_event=arrival_event,
            match=match,
            **kwargs,
        )

    def plot_metric_vs_arrival_time(
        self,
        first_event,
        second_event,
        *,
        arrival_event: str = "arrival",
        colour_by: SplitBy | None = None,
        rolling_window: int | None = None,
        rolling_time: float | None = None,
        warm_up: float = 0,
        match: MatchMode = "first",
        marker_size: float = 6,
        line_width: float = 3,
        highlight_bands: list[dict] | None = None,
        title: str | None = None,
        **kwargs,
    ):
        """
        Plot a duration/metric against the arrival time of the entity it belongs to.

        Thin wrapper over `vidigi.plots.plot_metric_vs_arrival_time`, called on
        this trial's combined dataframe. See that function for the full
        parameter list.

        Parameters
        ----------
        first_event, second_event : str
            The two events to measure the duration between.
        arrival_event : str, default="arrival"
            The event marking an entity's arrival - drawn on the x-axis.
        colour_by : {"run", "pathway"} or None, default=None
            If given, draws one trace per distinct value of the corresponding
            column instead of a single pooled trace.
        rolling_window : int, optional
            Half-width, in points, of a count-based moving average. Mutually
            exclusive with `rolling_time`.
        rolling_time : float, optional
            Half-width, in time units, of a time-window moving average.
            Mutually exclusive with `rolling_window`.
        warm_up : float, default=0
            Points whose `arrival_time` is before `warm_up` are excluded.
        match : {"first", "last", "occurrence"}, default="first"
            How repeated occurrences of the two events are paired.
        marker_size : float, default=6
            Marker size for the scatter points.
        line_width : float, default=3
            Line width for the rolling-mean trend line, when drawn.
        highlight_bands : list of dict, optional
            Shaded threshold zones drawn behind the chart - see
            `vidigi.plots.plot_duration_distribution` for the dict shape.
        title : str, optional
            Figure title.
        **kwargs : dict
            Additional keyword arguments forwarded to
            `vidigi.plots.plot_metric_vs_arrival_time` (e.g. `run_col_name`).

        Returns
        -------
        plotly.graph_objects.Figure

        See Also
        --------
        vidigi.plots.plot_metric_vs_arrival_time : The underlying implementation.
        get_entity_metric_by_arrival : The underlying per-entity table.
        """
        return _plot_metric_vs_arrival_time(
            self._trial_dataframe,
            first_event,
            second_event,
            arrival_event=arrival_event,
            colour_by=colour_by,
            rolling_window=rolling_window,
            rolling_time=rolling_time,
            warm_up=warm_up,
            match=match,
            marker_size=marker_size,
            line_width=line_width,
            highlight_bands=highlight_bands,
            title=title,
            **kwargs,
        )
