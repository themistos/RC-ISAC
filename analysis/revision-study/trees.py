"""Topology discovery trials and repeat-count sweep for the six-AP tree."""
import csv
from pathlib import Path

import numpy as np
import run as study

HERE = Path(__file__).resolve().parent
EDGES = study.graph(6, "chords")


def discovery(seed, bounded, count):
    # A bit represents an observed edge. Receipt proves the incoming edge
    # exists, even if the sender has not yet learned that edge.
    rng = np.random.default_rng(seed)
    maps = np.zeros((count, 6), dtype=np.uint16)
    streak = np.zeros((count, len(EDGES)), dtype=np.int8)
    for _ in range(30 if bounded else 32):
        ok = rng.random(streak.shape) >= study.PROBABILITIES
        if bounded:
            ok |= streak == 4
            streak = np.where(ok, 0, streak + 1)
        old = maps.copy()
        for edge, (sender, receiver) in enumerate(EDGES):
            maps[:, receiver] |= np.where(ok[:, edge], old[:, sender] | (1 << edge), 0)
    return int(np.all(maps == (1 << len(EDGES)) - 1, axis=1).sum())


def sweep():
    h, start = study.channels(6)
    orders = study.rooted_orders(6, EDGES)
    for bounded in (True, False):
        name = "bounded" if bounded else "iid"
        complete = sum(discovery(seed + 88021, bounded, 1) for seed in study.SEEDS)
        assert complete == len(study.SEEDS)
        trials = discovery(2026120619 if bounded else 2026120618, bounded, 100000)
        print(name, "complete setups out of 100000", trials, flush=True)
        masks, q, _ = study.loss_masks(EDGES, 1., bounded)
        for repeats in ([5] if bounded else [5, 10, 20, 28]):
            delivery = masks
            if 2 * repeats > 32:
                extra = []
                for seed in study.SEEDS:
                    draws = np.random.default_rng(seed + 90000).random(
                        (study.UPDATES, 2 * repeats - 32, len(EDGES)))
                    extra.extend([draws >= q] * study.N_INIT)
                delivery = np.concatenate((masks, np.stack(extra)), axis=2)
            history, costs, _, available = study.solve(
                h, start, delivery, EDGES, orders, "tree", repeats)
            setup = (30 if bounded else 32) * len(EDGES)
            elapsed = (setup * 23 + costs * 96) * 8 / 1e7
            for epoch, seconds in enumerate(elapsed):
                yield dict(loss=name, repeats=repeats, setup_successes=trials,
                           epoch=epoch, attempts=setup + costs[epoch], seconds=seconds,
                           availability=available[epoch - 1].mean() if epoch else "",
                           residual=np.median(history[epoch, :, 1]),
                           pd=np.median(history[epoch, :, 5]))


if __name__ == "__main__":
    rows = list(sweep())
    with (HERE / "trees.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
