"""Reproduce the six-AP matched-airtime comparison for RC-ISAC."""

import csv
import ctypes
from dataclasses import dataclass, replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
SEEDS = range(1000, 1024)
REPLAYS = 24
BUDGETS = (72, 144, 288, 576)
BEAM_BUDGET = 288
DATA_TICKS = 100
DEFAULT_ACK = 10
STEPS = 400


@dataclass(frozen=True)
class Method:
    name: str
    mode: int = 1
    cap: int = 1
    ack: int = DEFAULT_ACK
    decay: float = 1.0
    force_after: int = 0


RS = Method("Running sum", mode=0, ack=0)
CORE = (
    RS,
    Method("ARQ-RC r1"),
    Method("HARQ-RC r1", decay=0.1),
    Method("ARQ-RC r5", cap=5),
    Method("HARQ-RC r5", cap=5, decay=0.1),
)
BOUNDED = tuple(replace(m, name=f"{m.name} bounded", force_after=5) for m in CORE)
BEAM_METHODS = (*CORE, *BOUNDED, Method("Exact aggregate", mode=2))
SENSITIVITY = CORE + tuple(
    Method(f"{mode} r1 ACK{ack}", ack=ack, decay=decay)
    for ack in (0, 25)
    for mode, decay in (("ARQ-RC", 1.0), ("HARQ-RC", 0.1))
) + (Method("HARQ-RC r1 lambda0.5", decay=0.5),) + BOUNDED


def load_reference():
    """Common beam model for all four studies."""
    sys.path.insert(0, str(HERE.parents[1]))
    import simulator
    return vars(simulator)


def build_transport(destination):
    binary = destination / "transport.so"
    platform_flags = []
    if sys.platform == "darwin":
        sdk = Path(subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip())
        platform_flags.extend(["-isysroot", str(sdk)])
        sdk_cpp = sdk / "usr/include/c++/v1"
        if sdk_cpp.is_dir():
            platform_flags.extend(["-isystem", str(sdk_cpp)])
    subprocess.run(
        ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O3",
         *platform_flags, "-shared", "-fPIC", str(HERE / "transport.cpp"), "-o", str(binary)],
        check=True,
    )
    library = ctypes.CDLL(str(binary))
    runner = library.simulate
    runner.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),
    ]
    runner.restype = ctypes.c_int
    return runner


def transport(runner, method, budget, trace, loss_scale=1.0):
    mixing = np.empty((6, 6), dtype=np.float64)
    counts = np.empty(6, dtype=np.int32)
    error = runner(method.mode, method.cap, method.ack, method.decay,
                   loss_scale, method.force_after, budget * DATA_TICKS, trace, mixing, counts)
    if error:
        raise RuntimeError(f"Transport invariant failed with code {error}")
    elapsed, fresh, retries, fallback, acks, _ = counts
    assert elapsed == DATA_TICKS * (fresh + retries) + method.ack * acks
    assert elapsed <= budget * DATA_TICKS
    assert fallback <= fresh + retries
    assert acks == (0 if method.mode == 0 else fresh + retries)
    np.testing.assert_allclose(mixing.sum(axis=1), 6.0, atol=1e-12)
    return mixing, counts


def validate(runner, ref):
    h, w0 = ref["channel_model"](1000)
    phi = ref["features"](w0, h)
    for trace in range(10):
        rs, _ = transport(runner, RS, 288, trace, loss_scale=0.0)
        ark, counts = transport(runner, Method("ARQ free feedback", ack=0),
                                288, trace, loss_scale=0.0)
        np.testing.assert_array_equal(rs, ark)
        assert tuple(counts) == (28800, 288, 0, 0, 288, 32)
        a, counts_a = transport(runner, CORE[1], 288, trace)
        hq, counts_h = transport(runner, Method("HARQ lambda 1"), 288, trace)
        np.testing.assert_array_equal(a, hq)
        np.testing.assert_array_equal(counts_a, counts_h)
    settled, _ = transport(runner, RS, 1152, 0, loss_scale=0.0)
    np.testing.assert_allclose(settled @ phi, np.broadcast_to(phi.sum(axis=0), phi.shape),
                               rtol=2e-11, atol=2e-11)


def error_ratio(estimates, total):
    return float(np.max(np.linalg.norm(estimates - total, axis=-1)) / np.linalg.norm(total))


def frozen_experiment(runner, ref):
    features = ref["features"]
    rows = []
    for seed in SEEDS:
        channel, init = ref["channel_model"](seed)
        phi = features(init, channel)
        total = phi.sum(axis=0)
        for replay in range(REPLAYS):
            trace = 30_000_000 + 1000 * seed + replay
            for method in SENSITIVITY:
                for budget in BUDGETS:
                    mixing, counts = transport(runner, method, budget, trace)
                    error = error_ratio(mixing @ phi, total)
                    elapsed, fresh, retries, fallback, acks, rounds = counts.tolist()
                    rows.append({
                        "seed": seed, "replay": replay, "method": method.name, "budget": budget,
                        "error": error, "within_1pct": int(error <= 0.01),
                        "airtime": elapsed / DATA_TICKS, "fresh_frames": fresh,
                        "retry_frames": retries, "fallback_frames": fallback, "feedback_frames": acks,
                        "feedback_airtime": acks * method.ack / DATA_TICKS, "rounds": rounds,
                    })
    return rows


def beam_experiment(runner, ref):
    rows = []
    for seed in SEEDS:
        channel, init = ref["channel_model"](seed)
        for method in BEAM_METHODS:
            w = init.copy()
            errors = []
            for t in range(STEPS):
                phi = ref["features"](w, channel)
                total = phi.sum(axis=0)
                if method.mode == 2:
                    estimate = np.broadcast_to(total, phi.shape)
                else:
                    trace = 80_000_000 + 1000 * seed + t
                    mixing, _ = transport(runner, method, BEAM_BUDGET, trace)
                    estimate = mixing @ phi
                if t >= STEPS - 40:
                    errors.append(error_ratio(estimate, total))
                gradient = ref["grad"](w, channel, ref["utility"](estimate)[1])
                w = ref["proj"](w - ref["STEP"] * gradient)
                assert np.max(np.linalg.norm(w, axis=(1, 2))) < 1 + 1e-14
            f, residual, sumrate, minrate, sensing = ref["record"](w, channel)
            rows.append({
                "seed": seed, "method": method.name, "objective": f, "residual": residual,
                "sumrate": sumrate, "minrate": minrate, "sensing_dB": sensing,
                "target_hit": int(minrate >= 1.8), "last_40_median_error": np.median(errors),
            })
    return rows


def write_csv(name, rows):
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(frozen, beams):
    aggregate = []
    for method in SENSITIVITY:
        for budget in BUDGETS:
            group = [r for r in frozen if r["method"] == method.name and r["budget"] == budget]
            medians = {
                f"median_{col}": float(np.median([r[col] for r in group]))
                for col in ("error", "airtime", "fresh_frames", "retry_frames",
                            "fallback_frames", "feedback_frames", "feedback_airtime", "rounds")
            }
            aggregate.append({
                "method": method.name, "budget": budget, **medians,
                "p90_error": float(np.quantile([r["error"] for r in group], .9)),
                "fraction_within_1pct": float(np.mean([r["within_1pct"] for r in group])),
            })

    beam = []
    for method in [m.name for m in BEAM_METHODS]:
        group = [r for r in beams if r["method"] == method]
        beam.append({
            "method": method,
            **{f"median_{col}": float(np.median([r[col] for r in group]))
               for col in ("objective", "residual", "sumrate", "minrate",
                           "sensing_dB", "last_40_median_error")},
            "target_hits": sum(r["target_hit"] for r in group),
        })

    # Resample whole channel draws to preserve pairing and replay clustering.
    rng = np.random.default_rng(20261205)
    draws = rng.integers(len(SEEDS), size=(5000, len(SEEDS)))
    comparisons = []
    for method in CORE[1:]:
        def errors(name):
            return np.array([r["error"] for r in frozen if r["method"] == name
                             and r["budget"] == BEAM_BUDGET]).reshape(len(SEEDS), REPLAYS)
        delta = (errors(method.name) - errors(RS.name))*100
        bootstrap = np.median(delta[draws], axis=(1, 2))
        comparisons.append({
            "method": method.name, "paired_median_error_difference_pp": float(np.median(delta)),
            "bootstrap_95_low_pp": float(np.quantile(bootstrap, .025)),
            "bootstrap_95_high_pp": float(np.quantile(bootstrap, .975)),
        })
    return aggregate, beam, comparisons


def main():
    ref = load_reference()
    with tempfile.TemporaryDirectory(prefix="isac-harq-") as directory:
        runner = build_transport(Path(directory))
        validate(runner, ref)
        print("Validated mass conservation, airtime accounting, and loss-free equivalence.", flush=True)
        frozen = frozen_experiment(runner, ref)
        print(f"Finished {len(frozen)} frozen-statistic evaluations.", flush=True)
        beams = beam_experiment(runner, ref)
    aggregate, beam, comparisons = summarize(frozen, beams)
    write_csv("aggregate-summary.csv", aggregate)
    write_csv("beamforming-summary.csv", beam)
    write_csv("paired-error.csv", comparisons)
    write_csv("aggregate-runs.csv", frozen)
    write_csv("beamforming-runs.csv", beams)
    print(json.dumps({"aggregate_288": [r for r in aggregate if r["budget"] == 288],
                      "beamforming": beam, "paired": comparisons}, indent=2))


if __name__ == "__main__":
    main()
