#!/usr/bin/env python3
"""
Planted-bug adversarial controls + calibration tests for verify_c4c_exact.py.
Every planted bug MUST be rejected; every valid calibration MUST pass!
"""
from fractions import Fraction
from verify_c4c_exact import exact_area_from_k, check_potential_gap_exhaustive

def main():
    k = Fraction(49, 80)
    c2 = k / 3
    c1 = k / 6
    c0 = Fraction(1, 4) - c2
    eps = Fraction(1, 240)
    M_scale = Fraction(20, 1) / (eps * eps)

    # Control 1: Planted LL violation (c0 + c2 = 1/4 + 1/50 > 1/4) -> MUST fail!
    n, chk, viol1, fv1 = check_potential_gap_exhaustive(101, c0 + Fraction(1, 50), c1, c2, k, eps, M_scale)
    print(f"Control 1 (planted LL bug, c0 + 1/50): violations={viol1} (expected > 0), sample={fv1}")
    assert viol1 > 0, "Control 1 FAILED: did not catch LL violation!"

    # Control 2: Planted LH violation (c1 + c2 = k/2 + 1/50) -> MUST fail!
    n, chk, viol2, fv2 = check_potential_gap_exhaustive(101, c0, c1 + Fraction(1, 50), c2, k, eps, M_scale)
    print(f"Control 2 (planted LH bug, c1 + 1/50): violations={viol2} (expected > 0), sample={fv2}")
    assert viol2 > 0, "Control 2 FAILED: did not catch LH violation!"

    # Control 3: Planted insufficient potential scale M=1 (fails cross-band gap!) -> MUST fail!
    n, chk, viol3, fv3 = check_potential_gap_exhaustive(101, c0, c1, c2, k, eps, Fraction(1, 1))
    print(f"Control 3 (planted small M=1 bug):     violations={viol3} (expected > 0), sample={fv3}")
    assert viol3 > 0, "Control 3 FAILED: did not catch small M violation!"

    # Control 4: Calibration on [555tery2026] k = 3/5 -> MUST reproduce exact 71/240 and 0 violations!
    A_555 = exact_area_from_k(Fraction(3, 5))
    assert A_555 == Fraction(71, 240), f"Expected 71/240, got {A_555}"
    n, chk, viol4, _ = check_potential_gap_exhaustive(101, Fraction(1, 20), Fraction(1, 10), Fraction(1, 5), Fraction(3, 5), eps, M_scale)
    print(f"Control 4 (calibration k=3/5):         Area={A_555} (exact 71/240), violations={viol4} (expected 0)")
    assert viol4 == 0

    print("\nALL 4 ADVERSARIAL & CALIBRATION CONTROLS PASSED!")

if __name__ == "__main__":
    main()
