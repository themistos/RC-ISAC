# RC-ISAC

Simulation code and synthetic observations for **RC-ISAC: Noncoherent Cell-Free Beamforming over Directed and Lossy Backhaul**, by Themistoklis Charalambous, Evagoras Makridis, Apostolos I. Rikos, and Gabriele Oliva. Version 1.0.0.

RC-ISAC exchanges cumulative power counters over a directed graph. A receiver subtracts the last counter it saw, so a later successful packet also delivers the shares missed during an outage. Each access point estimates ten aggregate powers for three users and two sensing cells and takes a projected beamforming step.

## Run the experiments

Use Python 3.12 and NumPy 2.3.5. The feedback experiment also calls a C++17 compiler named `c++` on macOS or Linux. On macOS, install the Command Line Tools for Xcode. The other studies and the quick check use Python and NumPy alone.

From the repository root, create a virtual environment and regenerate the published summaries from the bundled data.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --check
```

To simulate every study from its original random draws and replace the bundled results, run

```sh
python reproduce.py
```

The runner stops at the first failed study. It builds the feedback transport in a temporary directory. Repeated runs reuse the same seeds. For a single study, run its entry point below and then run `python reproduce.py --check` to refresh the numerical exports.

| Paper | Entry point | Primary output |
| --- | --- | --- |
| Table 1 | [simulator.py](simulator.py) | [Reference results](baseline.json) and [per-seed observations](baseline-runs.csv) |
| Tables 2–3, Figure 3 and precision | [Topology study](analysis/revision-study/run.py) | [Per-run results](analysis/revision-study/runs.csv) and [bootstrap summaries](analysis/revision-study/summary.json) |
| Table 4 | [Tree sweep](analysis/revision-study/trees.py) and topology study | [Discovery and epoch results](analysis/revision-study/trees.csv) |
| Tables 5–6 | [Burst comparison](analysis/burst-comparison/run.py) | [Matched runs](analysis/burst-comparison/runs.csv) and [tuning and control results](analysis/burst-comparison/summary.json) |
| Table 7 | [Feedback comparison](analysis/harq-comparison/run.py) | [Frozen-input medians](analysis/harq-comparison/aggregate-summary.csv) and [optimization medians](analysis/harq-comparison/beamforming-summary.csv) |

The [reproduction guide](docs/reproduction.md) contains the protocols formerly in Appendices B and C, including the burst comparison in C.1. The [reporting script](report.py) exports [Tables 1–7](results/), [matched differences](results/paired-32-minus-fixed.csv) and [Figure 3](results/figure-3.svg). The network drawing and share-recovery illustration are explanatory figures in the article. The code runs independently of the manuscript.

## Reading the results

The CSV files retain more digits than the printed tables. Table 1 pools relative errors across the last 40 updates. Table 2 first computes a last-20-update median for each run. Table 7 measures error on frozen inputs and reports the final residual from a separate beamforming experiment. Compare like quantities across methods within each study.

![Residual versus attempted transmissions](results/figure-3.svg)

The stationarity proof assumes exact arithmetic, bounded outages and a suitable step. The finite-deadline, unrestricted-loss and low-precision experiments measure empirical performance. [CITATION.cff](CITATION.cff) records the software authors and version.
