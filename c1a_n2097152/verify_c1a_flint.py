#!/usr/bin/env python3
"""
Independent exact zero-float verifier for C_1a nonnegative step-function upper-bound certificates
using python-flint (FLINT fmpz_poly exact integer polynomial squaring).

Shares ZERO code with verify_c1a_ntt.c (which uses a 3-prime 60-bit NTT + Garner CRT).
Supports both compact little-endian signed 64-bit binary (.i64le / .i64le.gz) and
JSON (.json / .json.gz) certificates.

Mathematical theorem verified:
  For a step function f supported on [-1/4, 1/4] with N equal cells of width h = 1/(2N)
  and signed integer cell heights v[0..N-1] (with S = sum(v) != 0), the autoconvolution
  (f * f)(t) is continuous, supported on [-1/2, 1/2], and piecewise affine with knots at
  t_m = -1/2 + (m + 1) * h for m = 0, ..., 2N - 2, where
      (f * f)(t_m) = h * c_m,   c_m = sum_{i + j = m} v[i] * v[j].
  By convexity of |.| on each affine piece,
      max_{t in R} |(f * f)(t)| / (int f)^2 = (2 * N * max_m |c_m|) / S^2.
  Every step below uses exact arbitrary-precision integers (FLINT fmpz + Python int/Fraction).
"""
import argparse
import gzip
import hashlib
import json
import struct
import sys
import time
from fractions import Fraction
import flint


def load_heights(path: str):
    raw = open(path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    payload = gzip.decompress(raw) if path.endswith(".gz") else raw
    if path.endswith(".json") or path.endswith(".json.gz"):
        data = json.loads(payload.decode("utf-8"))
        v = data["v_int"]
        if not isinstance(v, list) or len(v) == 0:
            raise ValueError("v_int must be a non-empty list")
        for x in v:
            if isinstance(x, bool) or not isinstance(x, int):
                raise ValueError(f"Non-integer height encountered: {x!r}")
        return v, sha, data
    if len(payload) == 0 or len(payload) % 8 != 0:
        raise ValueError(f"Binary payload length {len(payload)} is not a positive multiple of 8")
    n = len(payload) // 8
    v = list(struct.unpack(f"<{n}q", payload))
    return v, sha, None


def decimal_floor(num: int, den: int, digits: int = 24) -> str:
    q, r = divmod(num, den)
    rem = (r * (10 ** digits)) // den
    return f"{q}.{rem:0{digits}d}"


def decimal_ceil(num: int, den: int, digits: int = 15) -> str:
    scale = 10 ** digits
    scaled = (num * scale + den - 1) // den
    q, r = divmod(scaled, scale)
    return f"{q}.{r:0{digits}d}"


def verify_certificate(path: str, meta_path: str | None = None):
    t0 = time.time()
    v, sha, embedded = load_heights(path)
    N = len(v)
    min_v = min(v)
    if min_v < 0:
        raise ValueError(f"Negative cell height {min_v} violates C_1a nonnegativity!")
    n_zero = sum(1 for x in v if x == 0)
    S = sum(v)
    if S <= 0:
        raise ValueError("Sum of cell heights S is zero")
    max_abs_v = max(abs(x) for x in v)

    # 1. Exact polynomial squaring via FLINT fmpz_poly (Schönhage-Strassen / Kronecker in C)
    p = flint.fmpz_poly(v)
    c_poly = p * p
    coeffs = [int(x) for x in c_poly.coeffs()]
    M = 2 * N - 1
    if len(coeffs) < M:
        coeffs.extend([0] * (M - len(coeffs)))
    elif len(coeffs) > M:
        raise AssertionError(f"Unexpected degree: {len(coeffs)} > {M}")

    # 2. Independent polynomial identity check modulo Mersenne prime 2^61 - 1
    MOD = (1 << 61) - 1
    for r in (1, 2, 3, 20261130):
        pv = 0
        for x in reversed(v):
            pv = (pv * r + x) % MOD
        cv = 0
        for x in reversed(coeffs):
            cv = (cv * r + x) % MOD
        if (pv * pv) % MOD != cv:
            raise AssertionError(f"Polynomial identity failed at r={r}")

    # 3. Exact scan for global extremum across all 2N - 1 knots
    best_m = 0
    best_c = coeffs[0]
    best_abs = abs(best_c)
    for m, cm in enumerate(coeffs):
        acm = abs(cm)
        if acm > best_abs:
            best_abs = acm
            best_m = m
            best_c = cm

    # 4. Direct O(N) integer convolution recomputation at the deciding knot
    lo = 0 if best_m < N else best_m - N + 1
    hi = best_m if best_m < N else N - 1
    direct_c = sum(v[i] * v[best_m - i] for i in range(lo, hi + 1))
    if direct_c != best_c:
        raise AssertionError(f"Direct knot check mismatch at m={best_m}: {direct_c} != {best_c}")

    # 5. Count flat knots within 1e-10 of maximum using exact integer cross-multiplication
    # |c_m| >= best_abs - (1e-10) * S^2 / (2N)  <=>  2*N*(best_abs - |c_m|) * 10^10 <= S^2
    S2 = S * S
    thresh_rhs = S2
    scale_flat = 2 * N * (10 ** 10)
    flat10 = sum(1 for cm in coeffs if (best_abs - abs(cm)) * scale_flat <= thresh_rhs)

    frac = Fraction(2 * N * best_abs, S2)
    num, den = frac.numerator, frac.denominator
    dt = time.time() - t0

    # Check against metadata JSON or embedded JSON fields if present
    meta = None
    if meta_path is not None:
        meta = json.load(open(meta_path, "r", encoding="utf-8"))
    elif embedded is not None and "score_num" in embedded and "score_den" in embedded:
        meta = {
            "N": embedded.get("n", N),
            "exact_numerator": str(embedded["score_num"]),
            "exact_denominator": str(embedded["score_den"]),
            "claim": embedded.get("claim"),
        }

    if meta is not None:
        if "N" in meta:
            assert int(meta["N"]) == N, f"N mismatch: {meta['N']} vs {N}"
        if "binary_sha256" in meta:
            assert meta["binary_sha256"] == sha, f"SHA-256 mismatch: {meta['binary_sha256']} vs {sha}"
        if "exact_numerator" in meta and "exact_denominator" in meta:
            assert int(meta["exact_numerator"]) == num, "Exact numerator mismatch"
            assert int(meta["exact_denominator"]) == den, "Exact denominator mismatch"
        if meta.get("claim"):
            claim_frac = Fraction(meta["claim"])
            assert frac <= claim_frac, f"Exact fraction {frac} exceeds claimed bound {meta['claim']}"

    res = {
        "verifier": "python-flint (fmpz_poly)",
        "file": path,
        "sha256": sha,
        "N": N,
        "S": str(S),
        "max_abs_v": max_abs_v,
        "best_m": best_m,
        "best_sign": 1 if best_c >= 0 else -1,
        "best_c": str(best_c),
        "best_abs_c": str(best_abs),
        "flat10": flat10,
        "exact_numerator": str(num),
        "exact_denominator": str(den),
        "decimal_24": decimal_floor(num, den, 24),
        "ceil_15": decimal_ceil(num, den, 15),
        "direct_check": "PASS",
        "poly_mod_check": "PASS",
        "elapsed_sec": round(dt, 3),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("certificate", help="Path to .i64le, .i64le.gz, .json, or .json.gz")
    ap.add_argument("--meta", default=None, help="Optional metadata JSON to cross-check")
    args = ap.parse_args()
    res = verify_certificate(args.certificate, args.meta)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
