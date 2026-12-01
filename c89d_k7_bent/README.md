# C_89d (Ramsey Multiplicity of K_7): 0.6614986139 * 2^-20 via a Degree-4 Bent Function on F_2^10

This directory contains the construction, exact integer polynomial, certificate, and two independent zero-float C99 verifiers for the upper bound

```
C_89d <= 0.6614986138299627596360065... * 2^-20 < 0.6614986139 * 2^-20
```

which improves the prior upper bound `0.6825446529 * 2^-20` ([Dem2026]) by `0.0210460390 * 2^-20` (-3.0835%).

## Construction

Let `V = F_2^10` (`1024` equal-weight blocks), and for `z = (z_0, ..., z_9) in F_2^10` define:

- `n_1(z)`: number of `i in {0, 1, 2, 3}` with `z_{2i} + z_{2i+1} = 1`
- `n_2(z)`: number of `i in {0, 1, 2, 3}` with `z_{2i} = z_{2i+1} = 1`
- Elliptic quadratic form `Q(z) = (n_2(z) + (z_8 | z_9)) mod 2` (496 zeros including `0`)
- `F = {z : z_8 = 1, n_1(z) = 0, n_2(z) even} U {z : z_8 = 0, z_9 = 1, n_1(z) = 4}` (`|F| = 32`, `Q = 1`)
- `W = {z != 0 : z_8 = z_9 = 0, n_1(z) = 0, n_2(z) even}` (`|W| = 7`, `Q = 0`)
- `G = {z : z_8 = 1, n_1(z) = 0, n_2(z) odd} U {z : z_8 = 0, z_9 = 0, n_1(z) = 4}` (`|G| = 32`, `Q = 0`)

Define the degree-4 non-quadratic bent function

```
Q'(z) = Q(z) XOR 1_{F U G}(z).
```

Every Walsh-Hadamard coefficient of `Q'` has magnitude `32` (`WHT |spectrum| = {32}`), its Algebraic Normal Form has degree `4` (`(1,1), (2,13), (3,24), (4,48)`), and its zero set `{z != 0 : Q'(z) = 0}` generates a strongly regular Cayley graph `SRG(1024, 495, 238, 240)` with identical `K_6` density (`0.740698319 * 2^-14`) to `Q` but strictly lower `K_7` density.

Already as a pure 0/1 Cayley graph (`q(z) = 1` if `Q'(z) = 0`, `0` otherwise, red inside blocks), `Q'` gives

```
t(K_7, Q') + t(K_7, 1 - Q') = 738323070976 * 2^-60 = 0.6715009212493896484375 * 2^-20,
```

which beats both the previous pure 0/1 record (`0.6869 * 2^-20`, [DFL2012]) and the fractional record (`0.6825446529 * 2^-20`, [Dem2026]).

Setting two fractional red densities on `W` and `G` while keeping `q = 1` on `Q' = 0 \ W` (which includes `F` and `0`) and `q = 0` on `Q' = 1 \ G`:

- `p_W = 496309 / 500000` on `W` (7 offsets)
- `p_G = 18003 / 125000` on `G` (32 offsets)

yields the exact monochromatic `K_7` density

```
n / (2^157 * 5^119) = 0.6614986138299627596360065... * 2^-20,
```

where `n = 17340789262384175766202131160955524551429761381999546842924002029216323978028668915928247117391967396260902910231148178438673` (ratio to `2^-20` is `n / (2^137 * 5^119)`).

## Independent Zero-Float Verification

Two separately written C99 exact integer counters sharing no code or data structures compute the full 3-variable exact integer polynomial `P(p_F, p_W, p_G)` (421 RED terms + 400 BLUE terms = 821 terms total):

1. `c89d_poly_exact.c`: `uint64_t` bitset clique enumeration exploiting the 384-element `S_4 x Z_2^4` orbit symmetry (59 nonzero orbits).
2. `verify_c89d_no_orbit.c`: zero-orbit sorted `uint16_t` adjacency-list 2-pointer merge enumerating every simple `r`-clique `{0 < v_1 < ... < v_{r-1}}` directly across all 1023 nonzero vertices.

`certify_c89d_full.py` checks:
- Exact 821/821 term-by-term identity between both C99 verifiers.
- Exact 122-digit calibration match to [Dem2026] at `(p_F, p_W, p_G) = (93877/500000, 467743/500000, 1)`.
- Exact integer values at all 8 binary corners `{0, 1}^3`.
- Exact rational inequality `< [Dem2026]` via Python `fractions.Fraction`.
- 4/4 planted negative controls.

### Reproduction

```sh
cc -O3 -pthread c89d_poly_exact.c -o c89d_poly_exact
cc -O3 -pthread verify_c89d_no_orbit.c -o verify_c89d_no_orbit
./c89d_poly_exact 8 > poly1.txt
./verify_c89d_no_orbit 8 > poly2.txt
diff -u poly1.txt poly2.txt
python3 certify_c89d_full.py poly1.txt poly2.txt
```
