"""Capture vidigi's outputs for the engine corpus, or compare against a capture.

The point is to prove that the faster implementations change nothing. The parity
tests compare each new engine with the old one it replaces, but a slip that
changed *both* the same way would pass them. This compares against the released
vidigi 2.0.0 instead, whose code the new engines and their "legacy" twins must
both reproduce exactly.

Capture once, from the released package in an isolated environment (so it cannot
pick up ``src/``). Pin the dependencies to the versions you will compare under:

    uv run --isolated --no-project --python 3.13 \\
        --with vidigi==2.0.0 --with pandas==2.3.3 --with numpy==2.4.4 \\
        --with plotly==6.7.0 --with simpy==4.1.1 --with pydantic==2.13.3 \\
        --with streamlit==1.57.0 python dev/engine_baseline.py capture <DIR>

(streamlit is included because vidigi behaves differently when it is importable,
and the working-tree environment has it: see ``plotly_template`` in the corpus.)

The capture prints which vidigi it imported; check it says 2.0.0 and a
site-packages path, not ``src``. Then, from the working tree, after each change:

    VIRTUAL_ENV= uv run python dev/engine_baseline.py compare <DIR> --engines default
    VIRTUAL_ENV= uv run python dev/engine_baseline.py compare <DIR> --engines legacy
    VIRTUAL_ENV= uv run python dev/engine_baseline.py compare <DIR> --engines new

``default`` passes no engine arguments, so it runs whatever the defaults are at
that point; ``legacy`` and ``new`` pass the engine arguments explicitly (they
only exist once the engine PRs have landed). Every one must report no
differences. The exit status is 1 if any case differs, or if a case does not
end the way its name says it should (``err...`` cases raise, the rest do not).

``compare`` refuses to run if the environment is not the one the capture was
taken in (Python, pandas, numpy and its SIMD level, plotly, simpy, pydantic,
streamlit), because the baseline contains an ordering that depends on numpy's
unstable quicksort: ``generate_animation`` orders points with
``sort_values("snapshot_time_base")``, and the order of points that tie on it is
whatever numpy's sort returns - which can depend on the numpy build and the CPU
(``np.__config__`` records the SIMD extensions in use). Pass
``--allow-env-mismatch`` to run anyway; a figure that then differs is also
compared with its points in ``ids`` order, and reported as "only the order of
points differs" when that is all it is.

Each stage is fed from the *captured* output of the stage before it, so a
difference always points at the one function that produced it.

This is a release gate, not part of the test suite: a committed golden file
would not survive the pandas/plotly version matrix the suite runs across.
"""

from __future__ import annotations

import argparse
import json
import pickle
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tests import engine_corpus as corpus
from tests.engine_compare import diff_outcomes

# The engine arguments each preset passes. Edit here if the final names differ.
ENGINES = {
    "default": {"reshape": {}, "figure": {}, "end_to_end": {}},
    "legacy": {
        "reshape": {"engine": "pandas"},
        "figure": {"figure_engine": "px_scatter", "row_engine": "legacy"},
        "end_to_end": {
            "reshape_engine": "pandas",
            "figure_engine": "px_scatter",
            "row_engine": "legacy",
        },
    },
    # Only the reshape switch, for the PR that adds it before the others exist.
    "reshape_pandas": {
        "reshape": {"engine": "pandas"},
        "figure": {},
        "end_to_end": {"reshape_engine": "pandas"},
    },
    "reshape_numpy": {
        "reshape": {"engine": "numpy"},
        "figure": {},
        "end_to_end": {"reshape_engine": "numpy"},
    },
    # Only the row switch (hover text and time labels).
    "rows_legacy": {
        "reshape": {},
        "figure": {"row_engine": "legacy"},
        "end_to_end": {"row_engine": "legacy"},
    },
    "rows_vectorised": {
        "reshape": {},
        "figure": {"row_engine": "vectorised"},
        "end_to_end": {"row_engine": "vectorised"},
    },
    # Only the figure switch (how the animated figure is assembled).
    "figure_px_scatter": {
        "reshape": {},
        "figure": {"figure_engine": "px_scatter"},
        "end_to_end": {"figure_engine": "px_scatter"},
    },
    "figure_go_figure": {
        "reshape": {},
        "figure": {"figure_engine": "go_figure"},
        "end_to_end": {"figure_engine": "go_figure"},
    },
    "new": {
        "reshape": {"engine": "numpy"},
        "figure": {"figure_engine": "go_figure", "row_engine": "vectorised"},
        "end_to_end": {
            "reshape_engine": "numpy",
            "figure_engine": "go_figure",
            "row_engine": "vectorised",
        },
    },
}

STAGES = ("reshape", "positioned", "figures", "end_to_end", "analysis")
SKIPPED = {"kind": "skipped", "warnings": []}


# --------------------------------------------------------------------------- #
# Running a stage
# --------------------------------------------------------------------------- #


def _selected(names, pattern):
    return [name for name in names if pattern is None or pattern in name]


def run_stages(inputs, stage_outputs, engine, pattern, log):
    """Run every stage and return ``{stage: {case_name: outcome}}``.

    ``stage_outputs`` supplies the earlier stages' results to feed forward - the
    capture's own when comparing, or this run's own when capturing.
    """
    results: dict[str, dict] = {stage: {} for stage in STAGES}

    def feed(stage):
        return stage_outputs[stage] if stage_outputs is not None else results[stage]

    started = time.perf_counter()
    for case in corpus.RESHAPE_CASES:
        if pattern is not None and pattern not in case.name:
            continue
        results["reshape"][case.name] = corpus.run_reshape(
            inputs[case.log], case.kwargs, engine["reshape"]
        )
    log(f"  reshape      {len(results['reshape']):3d} cases  {_lap(started)}")

    started = time.perf_counter()
    for case in corpus.POSITIONED_CASES:
        if pattern is not None and pattern not in case.name:
            continue
        source = feed("reshape").get(case.reshape)
        if source is None or source["kind"] != "ok":
            results["positioned"][case.name] = SKIPPED
            continue
        results["positioned"][case.name] = corpus.run_positioned(source["value"], case)
    log(f"  positioned   {len(results['positioned']):3d} cases  {_lap(started)}")

    started = time.perf_counter()
    for case in corpus.FIGURE_CASES:
        if pattern is not None and pattern not in case.name:
            continue
        positioned_case = corpus.POSITIONED_BY_NAME[case.frame]
        source = feed("positioned").get(case.frame)
        if source is None or source["kind"] != "ok" or not corpus.case_available(case):
            results["figures"][case.name] = SKIPPED
            continue
        results["figures"][case.name] = corpus.run_figure(
            source["value"], case, positioned_case, engine["figure"]
        )
    log(f"  figures      {len(results['figures']):3d} cases  {_lap(started)}")

    started = time.perf_counter()
    for case in corpus.END_TO_END_CASES:
        if pattern is not None and pattern not in case.name:
            continue
        results["end_to_end"][case.name] = corpus.run_end_to_end(
            inputs[case.log], case, engine["end_to_end"]
        )
    log(f"  end_to_end   {len(results['end_to_end']):3d} cases  {_lap(started)}")

    started = time.perf_counter()
    for case in corpus.ANALYSIS_CASES:
        if pattern is not None and pattern not in case.name:
            continue
        results["analysis"][case.name] = corpus.run_analysis(inputs[case.log], case)
    log(f"  analysis     {len(results['analysis']):3d} cases  {_lap(started)}")
    return results


def _lap(started):
    return f"({time.perf_counter() - started:.1f}s)"


def needed_logs():
    names = {case.log for case in corpus.RESHAPE_CASES}
    names |= {case.log for case in corpus.END_TO_END_CASES}
    names |= {case.log for case in corpus.ANALYSIS_CASES}
    return sorted(names)


# --------------------------------------------------------------------------- #
# capture / compare
# --------------------------------------------------------------------------- #


def _numpy_simd():
    """The SIMD extensions numpy was built for and found on this CPU: they decide
    which sort implementation numpy dispatches to, and so the order of ties."""
    try:
        import numpy as np

        simd = np.__config__.CONFIG["SIMD Extensions"]
        return {
            key: sorted(value) if isinstance(value, list) else value
            for key, value in simd.items()
        }
    except Exception:
        return None


def versions():
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for package in (
        "vidigi",
        "pandas",
        "numpy",
        "plotly",
        "simpy",
        "pydantic",
        "streamlit",
    ):
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            out[package] = None
    out["numpy_simd"] = _numpy_simd()
    import vidigi

    out["vidigi_file"] = str(Path(vidigi.__file__).resolve())
    return out


def capture(directory: Path, pattern):
    info = versions()
    print(f"vidigi {info['vidigi']} imported from {info['vidigi_file']}")
    print(
        f"pandas {info['pandas']}, numpy {info['numpy']}, plotly {info['plotly']}, "
        f"python {info['python']}"
    )
    directory.mkdir(parents=True, exist_ok=True)

    print("building logs ...")
    inputs = {name: corpus.get_log(name) for name in needed_logs()}
    print("capturing ...")
    results = run_stages(inputs, None, ENGINES["default"], pattern, print)

    with open(directory / "inputs.pkl", "wb") as handle:
        pickle.dump(inputs, handle)
    for stage in STAGES:
        with open(directory / f"{stage}.pkl", "wb") as handle:
            pickle.dump(results[stage], handle)
    manifest = {
        "versions": info,
        "pattern": pattern,
        "cases": {stage: len(results[stage]) for stage in STAGES},
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print("\nOutcome of every captured case (errors are expected only where the")
    print("case name starts with 'err' or is a deliberately malformed input):")
    for stage in STAGES:
        outcomes = results[stage]
        errors = {k: v for k, v in outcomes.items() if v["kind"] == "error"}
        skipped = [k for k, v in outcomes.items() if v["kind"] == "skipped"]
        ok = len(outcomes) - len(errors) - len(skipped)
        print(f"  {stage:<11} ok={ok} error={len(errors)} skipped={len(skipped)}")
        for name, outcome in errors.items():
            print(f"      error  {name}: {outcome['type']}: {outcome['message'][:90]}")
        for name in skipped:
            print(f"      skipped {name}")
    noisy = {
        (stage, name): outcome["warnings"]
        for stage in STAGES
        for name, outcome in results[stage].items()
        if outcome["warnings"]
    }
    problems = [
        (stage, name, note)
        for stage in STAGES
        for name, outcome in results[stage].items()
        for note in expectation_problems(stage, name, outcome)
    ]
    for stage, name, note in problems:
        print(f"  UNEXPECTED  {stage}/{name}: {note}")
    print(f"\n{len(noisy)} case(s) emitted warnings (recorded and compared).")
    print(f"Saved to {directory}")
    return 1 if problems else 0


ENVIRONMENT = (
    "python",
    "pandas",
    "numpy",
    "numpy_simd",
    "plotly",
    "simpy",
    "pydantic",
    "streamlit",
)


def environment_mismatches(captured: dict, now: dict) -> list[str]:
    return [
        f"{key}: captured with {captured.get(key)}, running with {now.get(key)}"
        for key in ENVIRONMENT
        if captured.get(key) != now.get(key)
    ]


def compare(directory: Path, engine_name: str, pattern, allow_env_mismatch=False):
    manifest = json.loads((directory / "manifest.json").read_text())
    now = versions()
    mismatches = environment_mismatches(manifest["versions"], now)
    if mismatches:
        print("The environment is not the one the capture was taken in:")
        for line in mismatches:
            print(f"  {line}")
        if not allow_env_mismatch:
            print(
                "Differences could come from the environment rather than vidigi "
                "(notably the order numpy's quicksort leaves tied points in). "
                "Re-capture here, or pass --allow-env-mismatch."
            )
            return 2
        print("Continuing because of --allow-env-mismatch.\n")
    print(
        f"captured from vidigi {manifest['versions']['vidigi']} "
        f"({manifest['versions']['vidigi_file']})"
    )
    print(f"comparing vidigi {now['vidigi']} from {now['vidigi_file']}")
    print(f"engines: {engine_name} -> {ENGINES[engine_name]}")

    def load(name):
        with open(directory / f"{name}.pkl", "rb") as handle:
            return pickle.load(handle)

    inputs = load("inputs")
    expected = {stage: load(stage) for stage in STAGES}

    results = run_stages(inputs, expected, ENGINES[engine_name], pattern, print)

    failures = 0
    compared = 0
    for stage in STAGES:
        for name, actual in results[stage].items():
            want = expected[stage].get(name)
            if want is None:
                print(f"  NOT CAPTURED  {stage}/{name}")
                failures += 1
                continue
            if actual["kind"] == "skipped" and want["kind"] == "skipped":
                continue
            compared += 1
            diffs = (
                [f"expected {want['kind']} but got {actual['kind']}"]
                if actual["kind"] == "skipped" or want["kind"] == "skipped"
                else diff_outcomes(want, actual)
            )
            if diffs and want["kind"] == actual["kind"] == "ok":
                if not diff_outcomes(want, actual, ignore_point_order=True):
                    diffs = ["only the order of points within traces differs"]
            for note in expectation_problems(stage, name, want, actual):
                diffs.append(note)
            if diffs:
                failures += 1
                print(f"  DIFFERENT  {stage}/{name}")
                for diff in diffs[:6]:
                    print(f"      {diff}")
    print(f"\n{compared} cases compared, {failures} differ.")
    return 1 if failures else 0


CASES = {
    "reshape": corpus.RESHAPE_CASES,
    "positioned": corpus.POSITIONED_CASES,
    "figures": corpus.FIGURE_CASES,
    "end_to_end": corpus.END_TO_END_CASES,
    "analysis": corpus.ANALYSIS_CASES,
}
EXPECT = {
    stage: {case.name: case.expect for case in cases} for stage, cases in CASES.items()
}


def expectation_problems(stage, name, *outcomes):
    """Notes for any outcome that is not what the case is meant to produce.

    Agreeing with the capture is not enough: if a case failed in the capture and
    fails the same way now, it is passing vacuously. ``err...`` cases must raise
    and every other case must not.
    """
    expected = EXPECT[stage].get(name)
    return [
        f"case is expected to end '{expected}' but one outcome is '{outcome['kind']}'"
        for outcome in outcomes
        if expected is not None and outcome["kind"] not in (expected, "skipped")
    ][:1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=("capture", "compare"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--engines", choices=tuple(ENGINES), default="default")
    parser.add_argument(
        "--filter", default=None, help="only cases whose name contains this"
    )
    parser.add_argument(
        "--allow-env-mismatch",
        action="store_true",
        help="compare even if Python, a library or numpy's SIMD level differs",
    )
    args = parser.parse_args()

    if args.mode == "capture":
        return capture(args.directory, args.filter)
    return compare(args.directory, args.engines, args.filter, args.allow_env_mismatch)


if __name__ == "__main__":
    sys.exit(main())
