# C_89c (K_6 Ramsey Multiplicity): Exact 1st- and 2nd-Order Optimality Audit of [Jac2026] on F_2^10

Quantitative negative structural result on the 1,024-block Cayley step graphon of [Jac2026] (`0.740698319065961 * 2^-14`):

1. Exact 1,024-offset first-order KKT scan (`gpu_c89c_exact_grad.py`, fp64 CUDA):
   - Reproduces [Jac2026] to `6.776e-21`.
   - `q = 0` (496 offsets): min grad = `+1.547717e-7` (0 KKT violations).
   - `q = 1` (496 offsets): max grad = `-3.132952e-8` (0 KKT violations).
   - `F` (32 offsets): grad = `+1.350165e-14`, std = `9.285e-23`.

2. Complete exact 16,384-dimensional non-Cayley Hessian spectrum on `F` (`gpu_c89c_noncayley_hessian.py`, fp64 CUDA):
   - Because the base graphon is XOR-translation invariant on `F_2^10`, the full `16,384 x 16,384` symmetric Hessian on all undirected `F`-edges block-diagonalizes via the Walsh-Hadamard Transform into 1,024 symmetric blocks of size at most `32 x 32`.
   - Result: `0 / 1024` characters have a negative eigenvalue. Minimum eigenvalue across the entire space is `lambda_min = +6.55123490e-8` (at `chi = 51` and its 6 orbit partners).
   - Direct finite-difference verification of the lowest eigenmode (`a = 0.01`): predicted `c_2 = +1.49915368e-7`, empirical `c_2 = +1.49915880e-7` (ratio `1.000003`).

Conclusion: [Jac2026] is a strict second-order local minimum over the full `1024 x 1024` symmetric graphon space (both Cayley and non-Cayley perturbations).
