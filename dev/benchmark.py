"""Time the stages of the animation pipeline on larger-than-test logs.

    VIRTUAL_ENV= uv run python dev/benchmark.py [reshape|rows|figure]

Reuses the SimPy clinic from the engine corpus. Numbers go in PR descriptions; this
is not part of the test suite, and timings depend on the machine.
"""

from __future__ import annotations

import argparse
import sys
import time
import tracemalloc
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tests import engine_corpus as corpus
from vidigi.animation import generate_animation
from vidigi.prep import generate_animation_df, reshape_for_animations

# (name, clinic arguments, reshape arguments)
MODELS = [
    (
        "stable, 7 days (every 10 min)",
        dict(seed=1, capacity=3, mean_iat=5.0, mean_service=12.0, until=7 * 24 * 60),
        dict(every_x_time_units=10, limit_duration=7 * 24 * 60, step_snapshot_max=60),
    ),
    (
        "overloaded, 5 days (every 10 min)",
        dict(seed=2, capacity=2, mean_iat=3.0, mean_service=15.0, until=5 * 24 * 60),
        dict(every_x_time_units=10, limit_duration=5 * 24 * 60, step_snapshot_max=20),
    ),
    (
        "stable, 1 day (every minute)",
        dict(seed=3, capacity=3, mean_iat=5.0, mean_service=12.0, until=24 * 60),
        dict(every_x_time_units=1, limit_duration=24 * 60, step_snapshot_max=60),
    ),
]


def best_of(fn, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return min(times), result


def peak_mb(fn):
    tracemalloc.start()
    fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 1e6


def bench_one(name, clinic, kwargs, repeats):
    log = corpus.clinic_log(**clinic)

    def run(engine):
        return reshape_for_animations(log, **kwargs, engine=engine)

    pandas_s, _ = best_of(lambda: run("pandas"), 1)
    numpy_s, _ = best_of(lambda: run("numpy"), repeats)
    print(
        f"{name:<36}{pandas_s:>9.2f}s{numpy_s:>9.2f}s{pandas_s / numpy_s:>9.0f}x"
        f"   ({len(log)} events, peak "
        f"{peak_mb(lambda: run('pandas')):.0f} -> {peak_mb(lambda: run('numpy')):.0f} MB)"
    )


def bench_reshape(repeats):
    print(f"{'reshape_for_animations':<36}{'pandas':>10}{'numpy':>10}{'speed-up':>10}")
    for name, clinic, kwargs in MODELS:
        bench_one(name, clinic, kwargs, repeats)


def time_engines(
    positioned,
    positions,
    extra,
    repeats,
    switch="row_engine",
    engines=("legacy", "vectorised"),
):
    """Best time of `generate_animation` under each engine of one switch, alternating
    them so that drift on the machine (this takes seconds, and Plotly Express
    dominates it) hits both equally."""
    timings = {engine: [] for engine in engines}
    for _ in range(repeats):
        for engine, seconds in timings.items():
            started = time.perf_counter()
            generate_animation(
                positioned.copy(),
                positions,
                scenario=corpus.SCENARIO,
                **{switch: engine},
                **extra,
            )
            seconds.append(time.perf_counter() - started)
    return tuple(min(timings[engine]) for engine in engines)


def bench_rows(repeats):
    """`generate_animation` under each row engine, by how times are displayed.

    Most of its time is Plotly Express, which the row engine doesn't touch, so a
    saving of a second or two is easily lost in run-to-run noise: use more
    ``--repeats`` than the default for a trustworthy figure.
    """
    print(f"{'generate_animation':<36}{'legacy':>10}{'vectorised':>12}{'saved':>9}")
    positions = corpus.positions("clinic")
    for name, clinic, kwargs in MODELS:
        log = corpus.clinic_log(**clinic)
        positioned = generate_animation_df(
            reshape_for_animations(log, **kwargs), positions
        )
        for display in (None, "dhm", "day_clock"):
            extra = (
                {}
                if display is None
                else {"time_display_units": display, "start_date": "2025-01-01"}
            )
            legacy_s, vectorised_s = time_engines(positioned, positions, extra, repeats)
            print(
                f"{name + ' / ' + str(display):<36}{legacy_s:>9.2f}s"
                f"{vectorised_s:>11.2f}s{legacy_s - vectorised_s:>8.2f}s"
                f"   ({len(positioned)} rows)"
            )


def bench_figure(repeats):
    """`generate_animation` under each figure engine, by which optional traces it
    draws. Colour groups and annotations multiply the traces, which is where
    Plotly Express is slowest."""
    print(
        f"{'generate_animation':<48}{'px_scatter':>12}{'go_figure':>11}{'speed-up':>10}"
    )
    positions = corpus.positions("clinic")
    settings = (
        ("defaults", {}),
        ("hover off", {"hover_text_entity": None}),
        ("colour by priority", {"entity_colour_by": "priority"}),
        (
            "colour + annotation",
            {"entity_colour_by": "priority", "entity_annotation_by": "age"},
        ),
    )
    for name, clinic, kwargs in MODELS:
        log = corpus.clinic_log(**clinic)
        positioned = generate_animation_df(
            reshape_for_animations(log, **kwargs), positions
        )
        for label, extra in settings:
            px_s, go_s = time_engines(
                positioned,
                positions,
                extra,
                repeats,
                switch="figure_engine",
                engines=("px_scatter", "go_figure"),
            )
            print(
                f"{name + ' / ' + label:<48}{px_s:>11.2f}s{go_s:>10.2f}s"
                f"{px_s / go_s:>9.1f}x   ({len(positioned)} rows)"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "stage", nargs="?", default="reshape", choices=("reshape", "rows", "figure")
    )
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    {"reshape": bench_reshape, "rows": bench_rows, "figure": bench_figure}[args.stage](
        args.repeats
    )
