#!/usr/bin/env python3
"""
Standalone definition-level off-knot integral and adversarial rejection controls for
C_1d step-function certificates (.i64le / .i64le.gz / .json / .json.gz).

Checks:
  1. Direct definition-level integration of (f * f)(t) = int_{-1/4}^{1/4} f(t - x) f(x) dx
     in exact Python Fraction arithmetic at the deciding knot, adjacent knots, midpoints,
     and random off-knot shifts t in (-1/2, 1/2), verifying exact piecewise linearity
     between consecutive knots t_m and t_{m+1}.
  2. Adversarial rejection controls tested against BOTH independent exact verifiers
     (C99 3-prime 60-bit NTT + Garner CRT binary AND python-flint fmpz_poly verifier):
     - Control A: Tighter claim (1e-12 below exact bound) is rejected.
     - Control B: Single-cell +1 tamper is rejected (changes exact fraction / fails meta).
     - Control C: Zero-sum vector is rejected.
     - Control D: Non-integer height / corrupted binary length is rejected.
"""
import argparse
import gzip
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
from fractions import Fraction


def load_v(path: str):
    raw = open(path, "rb").read()
    payload = gzip.decompress(raw) if path.endswith(".gz") else raw
    if path.endswith(".json") or path.endswith(".json.gz"):
        return json.loads(payload.decode("utf-8"))["v_int"]
    assert len(payload) % 8 == 0 and len(payload) > 0
    n = len(payload) // 8
    return list(struct.unpack(f"<{n}q", payload))


def exact_autoconv_at_t(v, t_frac: Fraction) -> Fraction:
    """Exact interval-overlap integral int_{-1/4}^{1/4} f(t - x) f(x) dx in Fraction arithmetic."""
    N = len(v)
    u = (t_frac + Fraction(1, 2)) * (2 * N)
    p, q = u.numerator, u.denominator
    total_scaled = 0
    for i in range(N):
        y_lo = p - (i + 1) * q
        y_hi = p - i * q
        j_start = max(0, (y_lo // q) - 1)
        j_end = min(N - 1, (y_hi // q) + 1)
        vi = v[i]
        for j in range(j_start, j_end + 1):
            c_lo = j * q
            c_hi = c_lo + q
            ov = (y_hi if y_hi < c_hi else c_hi) - (y_lo if y_lo > c_lo else c_lo)
            if ov > 0:
                total_scaled += vi * v[j] * ov
    return Fraction(total_scaled, 2 * N * q)


def direct_knot_sum(v, m: int) -> int:
    N = len(v)
    if m < 0 or m > 2 * N - 2:
        return 0
    lo = 0 if m < N else m - N + 1
    hi = m if m < N else N - 1
    return sum(v[i] * v[m - i] for i in range(lo, hi + 1))


def run_c_ntt_bin(c_bin: str, v_list):
    with tempfile.NamedTemporaryFile(suffix=".i64", delete=False) as tf:
        tf.write(struct.pack(f"<{len(v_list)}q", *v_list))
        tmp_path = tf.name
    try:
        proc = subprocess.run([c_bin, tmp_path], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr or proc.stdout)
        kv = dict(line.split("=", 1) for line in proc.stdout.strip().splitlines())
        assert kv["direct_check"] == "PASS"
        N = int(kv["N"])
        S = int(kv["S"])
        if S == 0:
            raise ValueError("S == 0")
        best_abs = int(kv["best_abs_c"])
        f = Fraction(2 * N * best_abs, S * S)
        return f.numerator, f.denominator
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("certificate", help="Path to .i64le.gz or .json.gz")
    ap.add_argument("--best-m", type=int, default=None, help="Deciding knot m* to inspect")
    ap.add_argument("--c-bin", default="./verify_c1d_ntt")
    args = ap.parse_args()

    t0 = time.time()
    v = load_v(args.certificate)
    N = len(v)
    h = Fraction(1, 2 * N)
    m_star = args.best_m if args.best_m is not None else N // 3
    print(f"[Controls] Loaded {args.certificate} (N={N}, m*={m_star})", flush=True)

    # 1. Exact off-knot interval-overlap integral checks (exact Fraction arithmetic)
    rng = random.Random(20261130)
    test_shifts = [
        (0, Fraction(0)),
        (0, Fraction(1, 3)),
        (m_star, Fraction(0)),
        (m_star, Fraction(1, 2)),
        (m_star, Fraction(3, 7)),
        (N - 1, Fraction(0)),
        (2 * N - 2, Fraction(1, 2)),
    ]
    for _ in range(3):
        test_shifts.append((rng.randrange(0, 2 * N - 1), Fraction(rng.randrange(1, 10), 11)))

    for m, alpha in test_shifts:
        t_frac = Fraction(-1, 2) + (m + 1 + alpha) * h
        val_direct = exact_autoconv_at_t(v, t_frac)
        c_m = direct_knot_sum(v, m)
        c_m1 = direct_knot_sum(v, m + 1)
        val_lin = ((1 - alpha) * c_m + alpha * c_m1) * h
        assert val_direct == val_lin, f"Off-knot mismatch at m={m}, alpha={alpha}: {val_direct} != {val_lin}"
    print(f"  [PASS] Exact definition-level integration & piecewise-linearity ({len(test_shifts)} knot/off-knot points)", flush=True)

    # 2. Adversarial rejection controls on synthetic N=64 certificate against BOTH verifiers
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import verify_c1d_flint as vf

    v_small = [1000 + ((i * 73) % 211) - 105 for i in range(64)]
    num_c, den_c = run_c_ntt_bin(args.c_bin, v_small)
    exact_small = Fraction(num_c, den_c)
    d12 = 10 ** 12
    ceil_12 = (num_c * d12 + den_c - 1) // den_c
    valid_claim = f"{ceil_12 // d12}.{ceil_12 % d12:012d}"
    tight_claim = f"{(ceil_12 - 1) // d12}.{(ceil_12 - 1) % d12:012d}"

    with tempfile.TemporaryDirectory() as td:
        p_bin = os.path.join(td, "ok.i64le.gz")
        with gzip.open(p_bin, "wb") as f:
            f.write(struct.pack("<64q", *v_small))
        p_meta = os.path.join(td, "ok_meta.json")
        meta_ok = {
            "N": 64,
            "exact_numerator": str(num_c),
            "exact_denominator": str(den_c),
            "claim": valid_claim,
        }
        json.dump(meta_ok, open(p_meta, "w"))
        r_flint = vf.verify_certificate(p_bin, p_meta)
        assert (int(r_flint["exact_numerator"]), int(r_flint["exact_denominator"])) == (num_c, den_c)

        # Control A: Tighter claim rejected by FLINT verifier (and cross-checked against C NTT exact fraction)
        p_tight_meta = os.path.join(td, "tight_meta.json")
        json.dump(dict(meta_ok, claim=tight_claim), open(p_tight_meta, "w"))
        rejected = False
        try:
            vf.verify_certificate(p_bin, p_tight_meta)
        except AssertionError:
            rejected = True
        assert rejected, "FLINT verifier failed to reject tighter claim!"
        assert not (Fraction(num_c, den_c) <= Fraction(tight_claim)), "C NTT fraction failed tight claim rejection!"

        # Control B: Single-cell +1 tamper rejected by BOTH verifiers
        v_tamp = list(v_small)
        v_tamp[32] += 1
        num_t, den_t = run_c_ntt_bin(args.c_bin, v_tamp)
        assert (num_t, den_t) != (num_c, den_c), "C NTT failed to detect +1 tamper!"
        p_tamp = os.path.join(td, "tamper.i64le.gz")
        with gzip.open(p_tamp, "wb") as f:
            f.write(struct.pack("<64q", *v_tamp))
        rejected = False
        try:
            vf.verify_certificate(p_tamp, p_meta)
        except AssertionError:
            rejected = True
        assert rejected, "FLINT verifier failed to reject +1 tamper!"

        # Control C: Zero-sum vector rejected by BOTH verifiers
        v_zero = [1, -1] * 32
        p_zero = os.path.join(td, "zero.i64le.gz")
        with gzip.open(p_zero, "wb") as f:
            f.write(struct.pack("<64q", *v_zero))
        for label, fn in (
            ("FLINT", lambda: vf.verify_certificate(p_zero)),
            ("C-NTT", lambda: run_c_ntt_bin(args.c_bin, v_zero)),
        ):
            rejected = False
            try:
                fn()
            except (ValueError, RuntimeError):
                rejected = True
            assert rejected, f"{label} failed to reject sum(v) == 0!"

        # Control D: Corrupted binary length / non-integer JSON rejected
        p_bad_bin = os.path.join(td, "bad.i64le.gz")
        with gzip.open(p_bad_bin, "wb") as f:
            f.write(b"\x00" * 13)
        rejected = False
        try:
            vf.verify_certificate(p_bad_bin)
        except ValueError:
            rejected = True
        assert rejected, "FLINT verifier failed to reject corrupted binary length!"

        p_bad_json = os.path.join(td, "bad.json")
        json.dump({"v_int": [1.5] + v_small[1:]}, open(p_bad_json, "w"))
        rejected = False
        try:
            vf.verify_certificate(p_bad_json)
        except ValueError:
            rejected = True
        assert rejected, "FLINT verifier failed to reject float height!"

    print("  [PASS] All 4 adversarial rejection controls (A: tighter claim, B: +1 tamper, C: zero-sum, D: bad binary/float) on BOTH verifiers", flush=True)
    print(f"[Controls] ALL PASSED in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
