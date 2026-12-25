# RC-ISAC reproduction protocol

This guide preserves the simulation instructions from former Appendix B and the expanded experiments from former Appendix C, including C.1. The mathematical derivations and proofs remain in Appendix A of the article. Run commands from the repository root. Each simulation writes beside its own source. The export step reads those files and writes the numerical tables and residual curves under `results/`.

## Common beamforming model

The reference environment uses Python 3.12 and NumPy 2.3.5. All Python streams use `numpy.random.default_rng` (PCG64). Generate a standard complex array by drawing all real standard normals, then all imaginary standard normals, and dividing their complex combination by √2. Arrays use C order. Each vector is multiplied by the square root of 10 raised to an independent uniform exponent.

| Quantity | Complex array shape | Exponent shape | Uniform range |
| --- | --- | --- | --- |
| User channels | (n, 3, 4) | (n, 3, 1) | [−1, 0] |
| Target responses | (n, 2, 4) | (n, 2, 1) | [−0.6, 0.2] |
| Clutter responses | (n, 2, 4) | (n, 2, 1) | [−1.3, −0.4] |
| Initial beam matrix | (n, 4, 4) | — | Project each AP to the unit Frobenius ball and scale by 0.7 |

For each seed draw the four rows in order. Each exponent array immediately follows its complex array. The implementation stores the three user columns before the dedicated sensing column. The paper indexes the sensing beam by zero. Move the final code column to the front to obtain the displayed ordering.

The ten powers are the three desired powers, three interference powers, two target powers and two clutter powers. Stack those in order and append a unit denominator. During an exchange, each AP retains and sends equal shares according to its nominal out-degree. The running counter records the sum of attempted shares. The receiver credits only the increase since its last successful reception. Reset the counters and receiver records at each beam update. The reference method uses the exact sum. Raw shares discard the erased share. Multiply the final power-to-mass ratio by the AP count.

The user and sensing noise powers are 0.2 and 0.1. The communication, sensing and squared-shortfall weights are 1/3, 0.6/2 and 2/3. Each rate target is 1.8 bit/s/Hz. Evaluate the projected-gradient residual against the exact aggregate. The common empirical step is 0.035. The burst study uses a local line search and reports stationarity at the same reference step. For detection, use four snapshots, a false-alarm probability of 0.001 and a return factor of 10^(−1.5). Find the integer-gamma survival threshold by bisection and average the resulting conditional detection probabilities over the two cells within each run.

## Reference experiment · former Appendix B

Run `python simulator.py`. Use the 24 channel seeds 1000–1023 with one initialization each. The six directed ring edges begin with 1→2 and end with 6→1. Append 1→3, 3→5 and 5→1. The nominal erasure probabilities in this order are (0.15, 0.70, 0.25, 0.60, 0.35, 0.55, 0.65, 0.20, 0.75).

For channel seed s, use s + 10000 for the array of uniform erasure draws with shape (400, 32, 9). A draw below the corresponding erasure probability removes that packet. After four successive failures on an edge, force a delivery. The baseline processes the full 32-position trace continuously, including across update boundaries. The eight-round method consumes the first eight positions of each epoch. All methods share the channel, starting beams and trace.

Run 400 projected updates. Record the initial point and then every 20th update for the median curves. Report medians of the final objective, residual, sum rate, minimum rate and mean cellwise SCNR in dB. Count the runs whose minimum rate is at least 1.8. For each of the last 40 epochs, take the largest AP estimation error norm divided by the norm of the true sum. Pool these 960 observations and report their median. The simulator checks a centered directional derivative, power feasibility and mass balance including outstanding shares.

## Topology, initialization and tree studies · former Appendix C

Run `python analysis/revision-study/run.py` and `python analysis/revision-study/trees.py`. Use 12 channel seeds 1200–1211 and draw two consecutive initializations after each channel. Both starts share the link draws. For n = 6, 12, 24 use the directed ring and the ring with shortcuts from every odd-numbered AP to the AP floor(n/3) steps ahead. Repeat the nine edge probabilities in edge order. Multiply by 0.55 for mild loss and by 1 for severe loss.

Seed the delivery stream with s + 50000. Its axes are 160 epochs, 32 attempt positions and the ordered edges. Reset the fifth-miss count at every epoch in bounded runs. The IID study uses the original independent draws. Use the first 8 or 32 positions for fixed budgets. The growing schedule takes the larger of 8 and ceil(ln(t+2)²), starting with t = 0. Only the certified run uses the reciprocal of the smoothness bound. Precision variants round the transmitted cumulative snapshot, including the mass. Local calculations use binary64. The six-bit test rounds the significand to six binary digits without limiting the exponent.

The topology sweep uses the median of each run's final 20 aggregate errors. The tree contributes an error only when all APs have the complete sum. Compute availability separately. Report final medians over 24 runs. For paired gaps, subtract the exact result at the same channel and start before resampling. Use 4000 bootstrap samples of the 12 channel indices with both starts retained, seed 20261205, and the 2.5% and 97.5% quantiles. The figure samples every ten updates. Its tree curve includes setup and a separate point at the completion of discovery, before any optimization step.

### Discovery and repeat counts

Each AP initially knows its own out-degree and an empty edge map. A successful reception records the incoming edge and merges the sender's previous map. Each directed edge takes one bit in the simulation. Learning the full edge mask also delivers every transmitting AP's degree. For each channel, seed setup with s + 88021 and draw nine uniforms per round. Use 30 rounds for bounded delivery and 32 for IID. For the separate 100,000 discovery trials use seeds 2026120619 and 2026120618, respectively, and draw a (100000, 9) array each round. In 100,000 trials per model, every AP discovered the full graph in 100,000 bounded trials and 99,939 IID trials.

Label the root AP 1. Sort edges by forward cyclic distance, then by sender and receiver. Breadth-first search in edge order chooses both trees. Collect in reversed search order and distribute in forward order. Use the first m attempt positions for the first traversal of an edge and the next m for its second traversal. When 2m exceeds 32, append independent uniforms of shape (160, 2m − 32, 9) using s + 90000. Use m = 5 for bounded delivery and 5, 10, 20, 28 for IID.

Each failed batch invalidates the subtotal on that route. Only APs with a complete current sum update. The tree charges nine setup attempts per round and ten batches per update. Serialize the 23-byte setup, 96-byte data and 104-byte running-sum frames at 10 Mbit/s. The setup totals are 270 and 288 attempts. The CSV records availability for each epoch and the median residual after each completed update. The first epoch below a chosen residual threshold can be read directly from this history.

### Burst outages · former Appendix C.1

Run `python analysis/burst-comparison/run.py`. Charge each method for all reserved transmissions at 10 Mbit/s over 1.20 seconds. The 1,500,000-byte budget includes discovery, route refreshes, retries and data. A 25-byte tick corresponds to 20 microseconds. Sample an edge at the tick containing the start of an attempt. A good-state attempt fails with probability q/10 and a bad-state attempt always fails. For each affected edge, start in stationarity with bad-state fraction (q − q/10)/(1 − q/10). Draw independent exponential bad and good intervals with respective means b and b times the good-to-bad stationary probability ratio. The shortcut-only case retains IID ring losses.

In table order, the four cases are 8 ms on every edge, 40 ms on every edge, 40 ms on shortcuts, and 40 ms on every edge after 15 ms of IID operation. For family a = 0, 1, 2, 1 respectively, tune on 12 pilots seeded by 60000 + 1000a + j, j = 0,…,11. Evaluate on independent seeds 210000 + 1000a + s, s = 1200,…,1211. Replace the first 15 ms with draws from the same trace seed plus 70000 for the last case. All methods share the held-out trace and both starts. Pair differences within each run, then resample whole channels 4000 times. The export uses seed 998 plus the case index for the 32-round comparison against the fixed tree.

Each setup or refresh begins with three 16-byte probes per edge. APs flood 31-byte reports containing their outgoing links and incoming probe counts. The root retains learned topology and uses the latest reports from this refresh. It distributes a versioned schedule in 21-byte packets. Fixed routes can use a previous plan after a missed refresh. A reroutable AP waits for a valid current schedule. The edge weight is 1 + β times the squared observed failure fraction + 0.15q. The nominal failure probability replaces missing measurements. The tree sends consecutive copies or spaces attempts over ordered passes. A complete current subtotal or total can propagate in later passes.

Choose the configuration maximizing the total number of AP updates with complete sums on the pilots. Attempt counts are 1, 2, 3, 5, 10, 20, 40 and 80. Refresh intervals in milliseconds are 30, 60, 120, 240 and 600, with 1200 also available for fixed routes. For fixed routes, screen route and retry-order pairs at (30, 1), (60, 5), (120, 20) and (1200, 5). Tune the four leading combinations using 12 or 24 rounds in each control flood. Rerouting tests 12, 24 and 36 rounds and β equal to 2 or 6.

| Condition | Fixed route | Reroutable |
| --- | --- | --- |
| All edges, 8 ms | 30 / 1 / 12 | 120 / 40 / 36 |
| All edges, 40 ms | 30 / 1 / 12 | 30 / 1 / 12 |
| Shortcuts only, 40 ms | 1200 / 5 / 12 | 240 / 5 / 24 |
| All edges, 40 ms after IID startup | 600 / 1 / 12 | 600 / 1 / 24 |

Each triple gives the refresh period in milliseconds, attempts per traversal and rounds per flood. The reroutable method uses spaced passes in the first case and consecutive repeats in the third. The other cases have one attempt per traversal. The JSON file retains the selected routes and pilot scores. The extra fixed-policy diagnostic in the observations is excluded from Tables 5 and 6.

### Feedback and precision

Run `python analysis/harq-comparison/run.py`. This study reuses the 24 reference channels and starts, with 24 frozen-input replays per channel and 400 independently keyed epochs per beamforming run. Frozen trace IDs are 30000000 + 1000s + replay, starting at replay zero. Update trace IDs are 80000000 + 1000s + t. The C++ transport maps the trace ID, edge and attempt time to a repeatable draw. Its startup checks cover airtime, loss-free agreement and equal behavior when the combining multiplier is one.

A forward frame occupies 100 ticks. Reliable feedback takes 10 ticks per attempt in the reference comparison, and the sensitivity runs also use 0 and 25. Charge fallback frames and incomplete rounds to the budget. The main 288-unit budget means 28,800 ticks. The independent budgets of 72, 144, 288 and 576 units apply to frozen inputs. After the initial attempt, test one or five retries. The retry failure probability is q for ARQ and q times 0.1 raised to the retry index for HARQ. Bounded trials force the fifth attempt after four misses on that edge. Table 7 combines the medians of frozen-input runs with residuals from the separate 400-step study. The detailed CSVs include per-trace errors and costs, per-run beamforming metrics and the feedback-cost sensitivity study.
