"""Time the stages of the animation pipeline on larger-than-test logs.

    VIRTUAL_ENV= uv run python dev/benchmark.py [reshape]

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
from vidigi.prep import reshape_for_animations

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", nargs="?", default="reshape", choices=("reshape",))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    bench_reshape(args.repeats)
