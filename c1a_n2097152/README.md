# C_1a (Sidon Set Autocorrelation Constant): 1.502664613363157 at N = 2,097,152

Certified nonnegative step-function upper bound for the first autocorrelation constant `C_1a` on `[-1/4, 1/4]` with `N = 2,097,152` equal cells (8x the resolution of [Kir2026]):

- Exact rational bound: `39104493905150013064544528629760 / 26023434342829914681000605772801`
- Decimal expansion: `1.5026646133631569096951110...` (rounded up: `1.502664613363157`)
- Margin below [Kir2026] (`1.502664613439359822...`): `-7.620291e-11`
- Sum `S = 5101316922406401`, max weight `10^12`, exact zeros `760,499`, peak at zero-based lag `m = 3464135` (`M = 9323237873351577058921940`), `849,947` knots within `10^-10` of the peak.

## Provenance and Method

Warm-started from the published `N = 262,144` integer heights of [Kir2026] (`witness_262144_v3.json`, SHA-256 `3d395c6a3ce7616d2ff4360b3e78484663a8a0f28bdf7ec641b4875ab6908775`; no code from [Kir2026] was read or run). Refined across the resolution ladder `N = 262,144 -> 524,288 -> 1,048,576 -> 2,097,152` using pure-GPU fp64 Bertsekas active-set projected L-BFGS (`gpu_c1a_from_kir.py`) on a shifted log-sum-exp objective (`beta` up to `2e12`) enforcing `v_i >= 0`, then quantized to nonnegative 64-bit integers up to `10^12`.

## Independent Zero-Float Verification

Two separately written zero-float verifiers sharing no code confirm the exact rational fraction and reproduce [Kir2026]'s exact value (`24440309691768679463247675392 / 16264647129627086646956500225`, peak at lag `271058`):

1. `verify_c1a_ntt.c`: zero-dependency C99 3-prime 60-bit NTT + exact 192-bit Garner CRT + direct `O(N)` integer knot check + strict `v_i >= 0` check (3/3 planted controls pass).
2. `verify_c1a_flint.py`: `python-flint` exact `fmpz_poly` squaring + 4-point Mersenne-prime (`2^61 - 1`) polynomial identity check + direct `O(N)` knot check + strict `v_i >= 0` check.

### Reproduction

```sh
gunzip -k c1a_n2097152.i64le.gz
cc -O3 -std=c99 verify_c1a_ntt.c -o verify_c1a_ntt
./verify_c1a_ntt c1a_n2097152.i64le
python3 verify_c1a_flint.py c1a_n2097152.i64le.gz
```
