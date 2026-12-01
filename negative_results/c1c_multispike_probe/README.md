# C_1c (Barnard-Steinerberger): Multi-Spike and Extended-Support Probe

Quantitative negative structural probe (`gpu_c1c_probe.py`, fp64 CUDA) testing whether measures outside [Sag2026]'s 1-spike-on-unit-support family (`0.410378195722515...`) can improve the lower bound for `C_1c`.

Across 12 configurations at `K = 2048` covering 0-spike, 1-spike, 2-spike, and 3-spike measures on domains `[0, 1.0]` through `[0, 2.5]`:
- Every 2-spike and 3-spike run drove all secondary spike weights to `0.0000` and converged back to a single spike carrying `~36.4%-39.4%` of the mass.
- Highest achieved discrete value: `0.4102632633` (`3-spike {0, 1.15, 2.3}` on `[0, 2.5]` with collapsed spike weights `[0.0, 0.3941, 0.0]`), `1.149e-4` below [Sag2026]'s 1-spike continuum limit (consistent with `~0.2/K` grid discretization loss).
