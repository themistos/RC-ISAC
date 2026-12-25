"""Reproduce the numerical results, or check and export the archived observations."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
TASKS = ("simulator.py", "analysis/revision-study/run.py", "analysis/revision-study/trees.py",
         "analysis/burst-comparison/run.py", "analysis/harq-comparison/run.py")


def run(script):
    print(f"Running {script}", flush=True)
    subprocess.run([sys.executable, "-B", str(ROOT / script)], cwd=ROOT, check=True)


def check():
    def rows(name):
        with (ROOT / "results" / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    for number, expected in enumerate((5, 12, 6, 9, 16, 8, 5), start=1):
        values = rows(f"table-{number}.csv")
        assert len(values) == expected, f"Unexpected row count in table {number}"
    table = rows("table-5.csv")
    raw = np.genfromtxt(ROOT / "analysis/burst-comparison/runs.csv", delimiter=",",
                        names=True, dtype=None, encoding="utf-8")
    for record in table:
        matched = raw[(raw["case"] == int(record["case"])) & (raw["method"] == record["method"])]
        assert len(matched) == 24
        for key in ["F", "min_rate", "Pd"]:
            np.testing.assert_allclose(np.median(matched[key]), float(record[key]), atol=1e-10)
    np.testing.assert_allclose([float(r["residual"]) for r in rows("table-4.csv")],
                               [.1531, .1425, .1532, .2880, .1582, .1531, .1531,
                                .1447, .1528], rtol=0, atol=.000051)
    np.testing.assert_allclose([float(r["error_pct"]) for r in rows("table-7.csv")],
                               [.29, 3.83, 1.15, 5.79, 1.13], rtol=0, atol=.0051)
    curves = rows("figure-3.csv")
    assert len(curves) == 86
    assert {int(r["attempts"]) for r in curves if int(r["epoch"]) == 160} == {
        11520, 46080, 26802, 8270}
    assert len(json.loads((ROOT / "analysis/revision-study/summary.json").read_text())["cases"]) == 13
    print("Validated the numerical exports and matched burst-study medians.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Reuse the bundled simulation outputs.")
    args = parser.parse_args()
    if not args.check:
        for path in TASKS:
            run(path)
    run("report.py")
    check()
