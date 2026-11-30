# Improved Upper Bound for the Signed Third Autocorrelation Constant C_1d (v2, N = 1,638,400)

Permanent Zenodo DOI (preprint PDF, LaTeX source, exact certificate, and independent verifiers): https://doi.org/10.5281/zenodo.24689303

Exact rational step-function certificate establishing

    C_1d <= 5341326588368679863892085894007344332800 / 3680372787213570889898988457884093820401
         =  1.451300424491135751005305520020...
         <= 1.451300424491136

where C_1d is the signed third autocorrelation constant tracked as constant `1d` in Terence Tao's `teorth/optimizationproblems` (Problem 6.4 of Georgiev, Gomez-Serrano, Tao, and Wagner, `arXiv:2511.02864`):

    max_{t in R} | (f * f)(t) | >= C_1d * ( int_{-1/4}^{1/4} f(x) dx )^2

over real-valued (signed) functions `f` supported on `[-1/4, 1/4]`.

At the exact same grid resolution (`N = 1,638,400`), this improves the prior best upper bound `[Kir2026]` (`1.45130485825301615805...`, printed as `1.451304858253017*`) by `4.43376188e-6` (7.19x larger than `[Kir2026]`'s gain over `[VH2026]`), and improves `[VH2026]` (`1.4513054752925889347...`) by `5.05080145e-6`.

## Certificate Summary

- Grid: `N = 1,638,400` equal cells on `[-1/4, 1/4]`, cell width `h = 1 / 3,276,800`.
- Integer cell heights: signed 64-bit little-endian integers `v_0, ..., v_{1638399}` in `c1d_upper_n1638400.i64le.gz` with `min_i v_i = -7296789206284763`, `max_i v_i = 18014398509481984 = 2^54`, and `S = sum_i v_i = 60666076082218890201`.
- Exact piecewise-linearity: `f * f` is continuous and piecewise linear on `[-1/2, 1/2]` with knots at `t_m = -1/2 + (m + 1)h` (`m = 0, ..., 2N - 2`). By convexity of `|.|`, `max_{t in R} |(f * f)(t)|` is attained at a knot, where `(f * f)(t_m) = h * c_m` with `c_m = sum_{i+j=m} v_i v_j`. Hence

      max_t |(f * f)(t)| / (int f)^2 = (2 * N * max_m |c_m|) / S^2.

- Autoconvolution extrema:
  - `min_m c_m = -1630043514515997016652313113335460`
  - `max_m c_m = +1630043514516809040494410978395796` (unique global maximum of `|c_m|` at knot `m = 490911`)
- Peak flatness: `1,508,177` of the `3,276,799` knots lie within `1e-10` of the maximum.
- Exact reduced fraction: `5341326588368679863892085894007344332800 / 3680372787213570889898988457884093820401`.
- Exact 30-digit decimal: `1.451300424491135751005305520020...` (rounded up at 15 decimal places to `1.451300424491136`).

## Independent Exact Verification (Zero Floating-Point Arithmetic)

Two completely independent exact integer verifiers sharing no code compute the identical reduced fraction across all `3,276,799` knots:

```bash
# Verifier 1: Zero-dependency C99 3-prime 60-bit NTT + 192-bit Garner CRT + direct O(N) deciding-knot sum (~4.9s)
cc -O3 -std=c99 verify_c1d_ntt.c -o verify_c1d_ntt
gzip -dc c1d_upper_n1638400.i64le.gz > c1d_upper_n1638400.i64
./verify_c1d_ntt c1d_upper_n1638400.i64

# Verifier 2: python-flint (fmpz_poly) exact integer polynomial squaring + mod (2^61 - 1) check + direct O(N) sum (~2.5s)
python3 verify_c1d_flint.py c1d_upper_n1638400.i64le.gz --meta c1d_upper_n1638400_meta.json

# Sanity & adversarial controls: exact Fraction off-knot overlap integration at 10 knot/off-knot points
# + rejection of tighter claims, +1 single-cell tampering, zero-sum vectors, and malformed/float inputs (~5.5s)
python3 verify_c1d_controls.py c1d_upper_n1638400.i64le.gz --best-m 490911
```

Both verifiers were calibrated unchanged on `[VH2026]` (`c1d_upper_n819200.json.gz`, SHA-256 `d6cad1be8a0d898be77a51ea0e27267770ab8f34f7db8f88702349dbaf4dd7a4`) and reproduced its exact reduced fraction `1949516888592680059852669907037867980800 / 1343285009105095348743847474054775337361` at `m = 244112` bit-for-bit.

## Method and Singularity Scaling

Warm-started strictly from our own prior certificate `[VH2026]` (`N = 819,200`; no external vector or code from `[Kir2026]` was read, loaded, or executed). High-beta LogSumExp continuation (`beta >= 2e5`) freezes the extremal function's singular peaks near `[-47.6, +201.3]`. Dwelling in the low-beta Golden Zone (`beta = 5e3..3e5`) under our inverse-spectrum Fourier preconditioner unlocks a sharp negative near-boundary spike at `x ~ -0.24992` paired with the positive endpoint spike at `x = +1/4`:

| Stage | `N` | Upper bound (`C_1d`) | `min(v)` | `max(v)` | Flat knots (`<= 1e-10`) |
| --- | --- | --- | --- | --- | --- |
| High-beta `[VH2026]` | `102,400` | `1.451306186952053` | `-47.41` | `+196.11` | `97,153` |
| High-beta `[VH2026]` | `819,200` | `1.451305475292589` | `-47.61` | `+201.32` | `735,626` |
| Low-beta v2 | `204,800` | `1.451303904804425` | `-61.36` | `+216.31` | `196,721` |
| Low-beta v2 | `409,600` | `1.451302886575000` | `-79.74` | `+235.56` | `387,792` |
| Low-beta v2 | `819,200` | `1.451301111519320` | `-137.95` | `+335.86` | `768,819` |
| Low-beta v2 (R1) | `1,638,400` | `1.451300884082159` | `-165.12` | `+380.14` | `912,607` |
| Low-beta v2 (final, certified) | `1,638,400` | `1.451300424491136` | `-197.06` | `+486.51` | `1,508,177` |

## Files and SHA-256 Checksums

| File | SHA-256 |
| --- | --- |
| `c1d_upper_n1638400.i64le.gz` | `86802d6d85f1c95643b6452cf5d41c9647475bbd98662a53e096745f18f461fb` |
| `c1d_upper_n1638400_meta.json` | `4ea1f39b91a6b1fbc8dc88b505f8806cdbda4e0c921f6ba519a43cca0e8a3991` |
| `verify_c1d_ntt.c` | `5cc82cadf0bc7a836f4e8500d11ecea91ea4502a1ba6763c1582811f1ed2b802` |
| `verify_c1d_flint.py` | `a41c4576db89e14c36225cf1b97de28f40d56d680d892494453857753e486370` |
| `verify_c1d_controls.py` | `c84d2fc25752be7081e0464c35256b73479ab5e17bfd5489a22c4677bb1294f8` |
| `gpu_c1d_1m6_deep.py` | `cb838117efee68060214a0fae87794ca896eb5ae5491c341ef5bf4d620093f1f` |
| `gpu_c1d_final_quench.py` | `7326e9b94795c0881e276fdc522eca0d4f55169fe167a0e7ac122365db15f17e` |

## Disclosure

Directed by Matt Van Horn (GitHub: `mvanhorn`), who takes responsibility for the submission. The GPU optimizers, exact C99 NTT and `python-flint` verifiers, controls, and writeup were prepared with AI assistance (Google Antigravity / Gemini). Only our own prior certificate `[VH2026]` was used as a warm start; no external certificate, optimizer, or verifier from `[Kir2026]` was read, loaded, or executed. No independent third party has replayed this certificate yet.
