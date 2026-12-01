# Certified Upper Bound for C_1d (Signed Third Autocorrelation Constant, N = 13,107,200)

Author: Matt Van Horn (`mvanhorn`), with AI assistance (Google Antigravity / Gemini).
Date: December 1, 2026.

## Certified Bound

For any real-valued function f in L^1(R) supported on [-1/4, 1/4], the signed third autocorrelation constant C_1d is the largest constant such that max_t |(f * f)(t)| >= C_1d (integral f)^2.

This package provides an explicit signed step function on N = 13,107,200 equal cells on [-1/4, 1/4] (cell width h = 1 / 26,214,400) with exact 64-bit signed integer heights v_0, ..., v_{N-1}:

- Exact reduced rational bound:
  `43987396778007833583006186112391525171200 / 30308969004077266164028312825900888744321`
- Decimal expansion (24 digits): `1.451299672123142774536247...`
- 15-decimal ceiling: `C_1d <= 1.451299672123143`
- Deciding knot: `m = 5,036,348` (`c_m = +1,677,986,022,110,284,179,039,237,446,303,998`)
- Height invariants: `min_i v_i = -6,690,619,804,168,727`, `max_i v_i = +18,014,398,509,481,984 = 2^54`, `S = sum_i v_i = 174,094,712,740,155,512,639`
- Normalized height range (scaled to mean 1): `[-503.7217, +1356.2636]` (`L0 = +915.10`, `R0 = +1356.26`)
- Flat knots within 1e-10 of maximum: `11,143,165` of `26,214,399` interior knots

This breaks the 1.451300 barrier and improves our own prior merged record (`[VH2026b]`, `N = 1,638,400`, `1.451300424491136`) by `7.5237e-7`, and improves `[Kir2026]` (`1.451304858253017`) by `5.1861e-6`.

## Lineage and Boundary-Layer Scaling

Every step in this lineage started strictly from our own prior published certificates (`[VH2026]` -> `[VH2026b]` -> `N = 6,553,600` -> `N = 13,107,200`) with zero external code or vectors from `[Kir2026]`.

| Resolution N | Certified Upper Bound | Normalized Range | Right Peak R0 | Ratio R0 / R0(1.64M) |
| --- | --- | --- | --- | --- |
| 1,638,400 (`[VH2026b]`) | `1.451300424491136` | `[-197.06, +486.51]` | `+486.51` | `1.000` |
| 6,553,600 (4x) | `1.451300017850755` | `[-357.11, +951.88]` | `+951.88` | `1.957` (`sqrt(4) = 2.000`) |
| 13,107,200 (8x) | `1.451299672123143` | `[-503.72, +1356.26]` | `+1356.26` | `2.788` (`sqrt(8) = 2.828`) |

The endpoint spike near `x = +1/4` scales as `|1/4 - x|^{-alpha}` with `alpha ~ 1/2` (log-log window `[2..128]` gives `alpha = 0.5228`, `R^2 = 0.9866`; window `[1..32]` gives `alpha = 0.5750`, `R^2 = 0.9923`), and the discrete peak height tracks `sqrt(N)` within 1.4% across an 8x refinement.

## Independent Zero-Float Verification

Because `2*N - 1 = 26,214,399 < 2^25` and `N * (2^54)^2 < 2^132 << (1/2) p_1 p_2 p_3` (`> 2^178`), the exact same unmodified verifiers from `c1d_signed_autocorrelation_v2` certify all `26,214,399` knots with zero floating-point arithmetic:

1. Standalone C99 3-prime 60-bit NTT + 192-bit Garner CRT + direct O(N) deciding-knot check:
   ```sh
   cc -O3 -std=c99 verify_c1d_ntt.c -o verify_c1d_ntt
   gzip -dc c1d_upper_n13107200.i64le.gz > /tmp/c1d_13m.i64le
   ./verify_c1d_ntt /tmp/c1d_13m.i64le
   ```
2. Independent `python-flint` (`fmpz_poly`) polynomial squaring + mod `2^61 - 1` identity check + direct O(N) deciding-knot check + metadata/SHA-256 verification:
   ```sh
   uv run --with python-flint --with numpy python3 verify_c1d_flint.py c1d_upper_n13107200.i64le.gz --meta c1d_upper_n13107200_meta.json
   ```
3. Exact `Fraction` off-knot overlap integration (10 points) and 4 adversarial rejection controls on both verifiers:
   ```sh
   uv run --with python-flint --with numpy python3 verify_c1d_controls.py c1d_upper_n13107200.i64le.gz --c-bin ./verify_c1d_ntt --best-m 5036348
   ```
