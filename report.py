"""Export one CSV per numerical table and the curves of Figure 3."""
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "analysis" / "revision-study"
BURST = ROOT / "analysis" / "burst-comparison"
HARQ = ROOT / "analysis" / "harq-comparison"
OUT = ROOT / "results"
MAIN = "6-chords-severe-bounded"


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def reference():
    data = json.loads((ROOT / "baseline.json").read_text())
    rows = []
    for method, result in data.items():
        f, residual, total, minimum, scnr = result["median_final"]
        rows.append(dict(method=method, F=f, residual=residual, sum_rate=total,
                         min_rate=minimum, scnr_db=scnr, hits=result["counts"],
                         error_pct=100*result["error_last40_median"]))
    write("table-1.csv", rows)
    assert data["oracle"]["counts"] == data["rs32"]["counts"] == 15
    assert data["raw32"]["counts"] == 20


def topology(cases):
    network = []
    for name, case in cases.items():
        if not name.endswith("bounded"):
            continue
        models = case["methods"]
        row = dict(case=name, loss_pct=100*case["realized_loss"])
        for method in ("rs32", "raw32", "tree"):
            row[method + "_error_pct"] = 100*models[method]["median_err"]
            row[method + "_residual"] = models[method]["residual"]["median"]
        network.append(row)
    write("table-2.csv", network)
    models = cases[MAIN]["methods"]
    rows = []
    for method in ("oracle", "tree", "rs8", "rs32", "rs-grow", "raw32"):
        result = models[method]
        f = result["objective"]
        low, high = f["ci95"]
        rows.append(dict(method=method, F=f["median"], q25=f["q25"], q75=f["q75"],
                         paired_gap_x1000=1000*f["paired_median"],
                         low_x1000=1000*low, high_x1000=1000*high,
                         residual=result["residual"]["median"], Pd=result["pd"]["median"]))
    write("table-3.csv", rows)


def trees(cases):
    history = read_csv(STUDY / "trees.csv")
    rows = []
    for loss in ("bounded", "iid"):
        for repeats in ([5] if loss == "bounded" else [5, 10, 20, 28]):
            epochs = [r for r in history if r["loss"] == loss and int(r["repeats"]) == repeats]
            assert len(epochs) == 161
            final = epochs[-1]
            rows.append(dict(loss=loss, method=f"tree-{repeats}", attempts=final["attempts"],
                             seconds=final["seconds"], availability_pct=100*np.mean(
                                 [float(r["availability"]) for r in epochs[1:]]),
                             residual=final["residual"], Pd=final["pd"]))
        models = cases["6-chords-severe-" + loss]["methods"]
        for method in ("rs-grow", "rs32"):
            values = models[method]
            attempts = values["attempts"]
            rows.append(dict(loss=loss, method=method, attempts=attempts,
                             seconds=attempts*104*8/1e7, availability_pct=100,
                             residual=values["residual"]["median"], Pd=values["pd"]["median"]))
    write("table-4.csv", rows)
    assert int(history[-1]["setup_successes"]) == 99939


def burst():
    data = json.loads((BURST / "summary.json").read_text())
    performance = []
    control = []
    comparisons = []
    for condition in data:
        case = condition["case"]
        medians = condition["medians"]
        for method in ("growing", "32", "tuned-static", "tuned-rerouting"):
            m = medians[method]
            performance.append(dict(case=case, method=method, F=m["F"], residual=m["R"],
                                    min_rate=m["min_rate"], Pd=m["Pd"]))
            if method.startswith("tuned-"):
                control.append(dict(case=case, method=method, setup_ms=m["control_initial_ms"],
                                    later_ms=m["control_reconvergence_ms"],
                                    changes=m["reroute_events"], joint_updates=m["all_AP_updates"]))
        # Reproduce the matched comparison used in the text from held-out runs.
        runs = [r for r in read_csv(BURST / "runs.csv") if int(r["case"]) == case]
        def paired_values(method):
            return {(r["seed"], r["start"]): np.array([float(r["F"]), float(r["R"])])
                    for r in runs if r["method"] == method}
        rc = paired_values("32")
        tree = paired_values("tuned-static")
        assert rc.keys() == tree.keys() and len(rc) == 24
        diff = np.array([rc[k] - tree[k] for k in sorted(rc)]).reshape(12, 2, 2)
        draws = np.random.default_rng(998+case).integers(12, size=(4000, 12))
        boot = np.median(diff[draws], axis=(1, 2))
        for index, metric in enumerate(("F", "residual")):
            low, high = np.quantile(boot[:, index], [.025, .975])
            comparisons.append(dict(case=case, metric=metric, delta=np.median(diff[..., index]),
                                    low=low, high=high))
    write("table-5.csv", performance)
    write("table-6.csv", control)
    write("paired-32-minus-fixed.csv", comparisons)


def feedback():
    frozen = read_csv(HARQ / "aggregate-summary.csv")
    beams = read_csv(HARQ / "beamforming-summary.csv")
    residual = {r["method"]: r["median_residual"] for r in beams}
    rows = []
    for r in frozen:
        if r["budget"] == "288" and r["method"].endswith(" bounded"):
            rows.append(dict(method=r["method"], rounds=r["median_rounds"],
                             retries=r["median_retry_frames"], feedback=r["median_feedback_airtime"],
                             error_pct=100*float(r["median_error"]), residual=residual[r["method"]]))
    assert len(rows) == 5
    write("table-7.csv", rows)


def figure(models):
    rows = []
    for method in ("rs8", "rs32", "rs-grow", "raw32", "tree"):
        if method == "tree":
            rows.append(dict(method=method, epoch=0, attempts=0,
                             residual=models[method]["curve_median"][0][1]))
        setup = 270 if method == "tree" else 0
        for index, (cost, metrics) in enumerate(zip(models[method]["curve_attempts"],
                                                   models[method]["curve_median"], strict=True)):
            rows.append(dict(method=method, epoch=10*index, attempts=cost+setup, residual=metrics[1]))
    write("figure-3.csv", rows)
    # A standalone vector plot using the same paired medians as the article.
    import math
    elements = ['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="420" viewBox="0 0 920 420">',
                '<rect width="100%" height="100%" fill="white"/>',
                '<g font-family="sans-serif" font-size="14" fill="#192c40">']
    def xy(x, y):
        return 84+float(x)*808/51300, 360-330*math.log(y/.105)/math.log(5.1/.105)
    for value in (.2, .5, 1, 2, 4):
        _, y = xy(0, value)
        elements.append(f'<path d="M84 {y}H892" stroke="#d4dce4"/><text x="74" y="{y+5}" text-anchor="end">{value}</text>')
    for x in range(0, 50000, 10000):
        dx, _ = xy(x, 1)
        elements.append(f'<text x="{dx}" y="381" text-anchor="middle">{x}</text>')
    elements.extend(['<path d="M84 30V360H892" fill="none" stroke="#192c40"/>',
                     '<text x="488" y="410" text-anchor="middle">Cumulative attempted edge transmissions</text>',
                     '<text transform="translate(24 196) rotate(-90)" text-anchor="middle">Median projected-gradient residual</text>'])
    styles = [("rs8", "RC-ISAC (8)", "#3153bb", "7 4"), ("rs32", "RC-ISAC (32)", "#254698", "none"),
              ("rs-grow", "RC-ISAC (growing)", "#067a77", "8 3 2 3"),
              ("raw32", "Raw shares (32)", "#b54136", "2 4"), ("tree", "Directed tree (5)", "#172125", "none")]
    for index, (method, title, color, dash) in enumerate(styles):
        series = [r for r in rows if r["method"] == method]
        points = " ".join("%.2f,%.2f" % xy(r["attempts"], r["residual"]) for r in series)
        x, y = xy(series[-1]["attempts"], series[-1]["residual"])
        top = 40 + index * 21
        elements.append(f'<g fill="none" stroke="{color}" stroke-width="2.4" stroke-dasharray="{dash}">'
                        f'<polyline points="{points}"/><path d="M655 {top}h40"/></g>'
                        f'<text x="704" y="{top+5}">{title}</text>'
                        f'<text x="{x+5}" y="{y+4}" fill="{color}">{series[-1]["residual"]:.3f}</text>')
    (OUT / "figure-3.svg").write_text("\n".join(elements + ["</g></svg>"]))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    reference()
    studies = json.loads((STUDY / "summary.json").read_text())["cases"]
    topology(studies)
    trees(studies)
    burst()
    feedback()
    figure(studies[MAIN]["methods"])
    print("Wrote Tables 1–7, paired differences and Figure 3 to results/.")
