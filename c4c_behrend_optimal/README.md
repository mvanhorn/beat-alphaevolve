# Optimal Two-Band Building Block for the Behrend Constant C_4c

This directory contains a complete, zero-sorry Lean 4 formalization and independent exact Python verifiers proving an improved upper bound on the Behrend constant C_4c for three-term arithmetic progression-free subsets of {1, ..., N}:

- Limiting two-band building block area: A* = 1/2 - 1/(2*sqrt(6)) = 5 / (12 + 2*sqrt(6)) = 0.2958758547680685...
- Base-2 Behrend constant upper bound: C_4c <= 2 * sqrt(log_2((12 + 2*sqrt(6)) / 5)) = 2.650989344422...
- Natural-log Behrend constant upper bound: 2 * sqrt(log((12 + 2*sqrt(6)) / 5)) = 2.207093402828...
- Explicit rational witness (slope k = 49/80): area 6959 / 23520 = 0.295875850340..., giving C_4c <= 2 * sqrt(log_2(23520 / 6959)) = 2.650989360711...

Comparison with prior bounds:
- Behrend (1946): area 1/4 = 0.250000, C_4c <= 2*sqrt(2) = 2.828427
- Elsholtz, Hunter, Proske, Sauermann (2024, arXiv:2406.12290): area 7/24 = 0.291667, C_4c <= 2*sqrt(log_2(24/7)) = 2.666539
- 555tery (Nov 2026): area 73/250 = 0.292000, C_4c <= 2*sqrt(log_2(250/73)) = 2.665303
- This construction: area 5/(12 + 2*sqrt(6)) = 0.295876, C_4c <= 2*sqrt(log_2((12 + 2*sqrt(6))/5)) = 2.650989

## Geometric construction

For any slope parameter k in [1/2, 3/4] and band separation eps in (0, 1/48], define the linear parameters c0 = 1/4 - k/3, c1 = k/6, and c2 = k/3. The building block in [0, 1) x (R / Z) consists of:
- Lower band (0 < s <= 1/2): |t| < min(1/4, c0 + k * s)
- Upper band (1/2 + eps <= s < 5/6): |t - 1/4| < min(1/8, c1 + k*(s - 1/2), c2 - k*(s - 1/2)) or |t - 3/4| < min(1/8, c1 + k*(s - 1/2), c2 - k*(s - 1/2))

As eps -> 0, the exact area of this two-band block is:

Area(k) = 1/2 - k/6 - 1/(16*k)

By AM-GM, this area is uniquely maximized at k* = sqrt(6)/4, giving A* = 1/2 - 1/(2*sqrt(6)) = 5 / (12 + 2*sqrt(6)). Using the quadratic potential Phi(s, u) = (6 / eps^2) * s^2 + 2 * u^2, every modular 3-AP in the block pays at least the squared Euclidean endpoint distance in potential curvature. Product-shell pigeonhole on (ZMod p x ZMod p)^m followed by slope-and-shift averaging produces 3-AP-free subsets of {1, ..., N} matching this full limiting area.

## Lean 4 formalization

Toolchain: leanprover/lean4:v4.33.1 with Mathlib v4.33.1.

Main theorems in BehrendOptimal.lean:
- BehrendOptimal.behrend_constant_optimal_2band (line 1770): for every C > 2 * Real.sqrt (Real.log ((12 + 2 * Real.sqrt 6) / 5)), there exists N0 such that for all N >= N0, N * Real.exp (-C * Real.sqrt (Real.log N)) <= addRothNumber (Finset.Icc 1 N).
- BehrendOptimal.behrend_constant_optimal_2band_base2 (line 1824): for every C > 2 * Real.sqrt (Real.logb 2 ((12 + 2 * Real.sqrt 6) / 5)), there exists N0 such that for all N >= N0, N * 2 ^ (-C * Real.sqrt (Real.logb 2 N)) <= addRothNumber (Finset.Icc 1 N).
- BehrendOptimal.areaFormula_rational_49_80 (line 1860): exact rational verification that areaFormula (49 / 80) = 6959 / 23520 > 73 / 250.

To build and verify from scratch:

```bash
lake exe cache get
lake build
```

Reported axioms from #print axioms:
- BehrendOptimal.behrend_constant_optimal_2band: [propext, Classical.choice, Quot.sound]
- BehrendOptimal.behrend_constant_optimal_2band_base2: [propext, Classical.choice, Quot.sound]
- BehrendOptimal.areaFormula_rational_49_80: [propext, Classical.choice, Quot.sound]

## Independent exact Python verification

Zero-dependency standard-library scripts using exact fractions.Fraction and 80-digit decimal.Decimal arithmetic:

```bash
python3 verify_c4c_exact.py
python3 verify_c4c_controls.py
```

verify_c4c_exact.py checks the exact rational area identity, 80-digit constant evaluations, large-prime lattice densities up to p = 4001, and exhaustive modular 3-AP potential-gap checks over finiteBlock(p) for p = 67, 101, 151, 251 (more than 54.7 million modular triples with 0 violations). verify_c4c_controls.py runs three planted-bug adversarial controls (perturbed c0, perturbed c1, insufficient M) and one calibration control (k = 3/5).

## SHA-256 digests

- BehrendOptimal.lean: fef63c15afe9d87e7b7a141efa0ea5d4d0886d2885844c593ff6edd8110c451a
- lakefile.toml: a13ae8493ea24c657795a3e98f5fdb81fca00df6f3e663c1665bc4f75feff3fe
- lean-toolchain: 3aac669c7a910ec2389f4e4f921b605adf6ebf2d1e0c9b9cd0be4d33f3f5db71
- lake-manifest.json: 47542dd32f75e9b443503f1f936ee7628ead2fea8abb38367c5602957f09db84
- verify_c4c_exact.py: e069323b9189336906eee62e0e21a5cfa40e533c4d3b6290b0be5c1525a830d7
- verify_c4c_controls.py: a20332efa28ae542b37aec2ddeb4496b59763416f04de65d3b0341eced2898b3

## Attribution

Prepared with AI assistance (Google Antigravity / Gemini) under the direction and review of Matt Van Horn (mvanhorn), who takes responsibility for the submission.
