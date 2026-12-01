#!/usr/bin/env python3
"""
Exact Complete Non-Cayley Hessian Diagonalization of [Jac2026] (C_89c, K_6) on F_2^10!

Because [Jac2026] is a Cayley graphon on F_2^10 and has ZERO first-order gradient on all
16,384 undirected F-edges (x, x^f) (f in F, |F|=32), the exact 16,384 x 16,384 Hessian
H((x1, f1), (x2, f2)) = d^2 [t(K_6, q) + t(K_6, 1-q)] / (dq(x1,x1^f1) dq(x2,x2^f2))
is XOR-translation invariant in (x1, x2) and block-diagonalizes under the Walsh-Hadamard
Transform (WHT) on F_2^10 into 1,024 symmetric matrices H_hat(chi) of size <= 32x32!

Any negative eigenvalue lambda_min(H_hat(chi)) < 0 IMMEDIATELY yields an exact non-Cayley
perturbation q(x, x^f) = p + a * c_f * (-1)^<chi, x> (with <chi, f> = 0 so symmetric!)
that STRICTLY BEATS [Jac2026]'s K_6 world record!

Also verifies the exact Hessian formula against direct finite differences on the full
1024 x 1024 non-Cayley K_6 density evaluator!
"""
import time
import numpy as np
import torch

JAC_EXACT = 4757458776713226325231370030032091 / 105233402846062332139835966609296457728
SCALE_2_14 = float(1 << 14)


def build_jac2026(p=1105.0 / 1541.0):
    q = np.zeros(1024, dtype=np.float64)
    F_mask = np.zeros(1024, dtype=bool)
    for z in range(1024):
        b = [(z >> i) & 1 for i in range(10)]
        n1 = sum(1 for i in range(4) if b[2 * i] + b[2 * i + 1] == 1)
        n2 = sum(1 for i in range(4) if b[2 * i] == 1 and b[2 * i + 1] == 1)
        qz = (n2 + (b[8] | b[9])) % 2
        in_F = (b[8] == 1 and n1 == 0 and (n2 % 2 == 0)) or (b[8] == 0 and b[9] == 1 and n1 == 4)
        F_mask[z] = in_F
        if qz == 0:
            q[z] = 0.0
        elif in_F:
            q[z] = p
        else:
            q[z] = 1.0
    return q, np.where(F_mask)[0]


def fwht_axis0(a: np.ndarray) -> np.ndarray:
    """In-place-like fast Walsh-Hadamard transform along axis 0 (length power of 2)."""
    res = a.copy()
    N = res.shape[0]
    h = 1
    while h < N:
        res = res.reshape(-1, 2, h, *a.shape[1:])
        u = res[:, 0].copy()
        v = res[:, 1].copy()
        res[:, 0] = u + v
        res[:, 1] = u - v
        res = res.reshape(N, *a.shape[1:])
        h <<= 1
    return res


@torch.no_grad()
def compute_single_color_kernel(w_np: np.ndarray, F_idx: np.ndarray, device):
    """
    Computes the exact second-order kernel K_color[d, i, j] for t(K_6, w)
    where d in F_2^10, i,j in 0..31 (f1 = F_idx[i], f2 = F_idx[j]).

    Let variables be delta(x, i) for x in F_2^10, i in 0..31, with symmetry delta(x, i) = delta(x^f_i, i),
    representing the perturbation to the undirected edge {x, x^f_i} (both matrix entries W[x, x^f_i] and W[x^f_i, x]).
    Then for an undirected symmetric perturbation W -> W + Delta where Delta[x, x^f_i] = delta(x, i):
      t(K_6, W + Delta) = (1 / N^6) sum_{v0..v5} prod_{a<b} (W[va,vb] + Delta[va,vb]).
    The exact 2nd-order term in Delta is:
      (1 / N^6) * sum_{pairs of distinct unordered pairs {a,b} != {c,d} in K_6}
                  sum_{v0..v5} Delta[va,vb] Delta[vc,vd] * prod_{other 13 edges} W[vp,vq].

    There are C(15, 2) = 105 pairs of distinct edges in K_6:
      - 60 ADJACENT pairs (sharing 1 vertex, e.g. {v0, v1} and {v0, v2}):
        60 * (1/N^6) sum_{v0, v1, v2} Delta[v0,v1] Delta[v0,v2] * W[v1,v2] * TriSum(v0, v1, v2)
        where TriSum(v0, v1, v2) = sum_{v3,v4,v5} (prod_{k=3..5} W[v0,vk]W[v1,vk]W[v2,vk]) W[v3,v4]W[v4,v5]W[v5,v3].
        Setting v0 = x, v1 = x^f1, v2 = x^f2: delta(x, i) * delta(x, j) has offset d = 0 (and also
        by symmetry delta(x, i) = delta(x^f1, i) so we keep exact (x, i) vs (x^d, j) convention!).
      - 45 DISJOINT pairs (sharing 0 vertices, e.g. {v0, v1} and {v2, v3}):
        45 * (1/N^6) sum_{v0,v1,v2,v3} Delta[v0,v1] Delta[v2,v3]
                     * (W[v0,v2]W[v0,v3]W[v1,v2]W[v1,v3]) * EdgeSum(v0, v1, v2, v3)
        where EdgeSum(v0,v1,v2,v3) = sum_{v4,v5} (prod_{k=4,5} prod_{r=0..3} W[vr,vk]) W[v4,v5].
        Setting v0 = x, v1 = x^f1, v2 = x^d, v3 = x^d^f2:
        Notice sum_{v0,v1,v2,v3} ALREADY sums over BOTH orientations of (v0,v1) and (v2,v3),
        i.e., x1 in {v0, v1} and x2 in {v2, v3}, which gives delta(x, i) * delta(x^d, j) directly!
        Wait: since v0 = x, v1 = x^f1 uniquely fixes (v0, v1) from (x, f1), summing x over F_2^10
        and d over F_2^10 covers EVERY ordered quadruple (v0, v1, v2, v3) with v0^v1=f1, v2^v3=f2 ONCE!
        So the exact coefficient in (1/2) * delta^T H delta is:
          t_2nd = (1 / N^6) * [
              60 * sum_{x, i, j} delta(x, i) delta(x, j) * A[i, j]
            + 45 * sum_{x, d, i, j} delta(x, i) delta(x^d, j) * D[d, i, j]
          ]
        WAIT: in the adjacent term, can f1 == f2? If i == j, then v1 = x^f1 = v2!
        In homomorphism density t(K_6, W), v1 == v2 IS ALLOWED (it's a homomorphism sum over ALL v0..v5 in V^6),
        and W[v1, v2] = W[v1, v1] = w[0] = 0 for red (and 1 for blue!!).
        WAIT A SECOND! What if {v0, v1} and {v0, v2} happen to hit the SAME undirected edge in Delta?
        They are STILL two DIFFERENT edges of K_6 ({0,1} and {0,2}), so in prod_{e in E(K_6)} (W + Delta),
        the expansion has Delta[v0,v1] * Delta[v0,v2] = Delta[v0,v1]^2 — THAT'S EXACTLY RIGHT!
        (Because (w + delta)^2 = w^2 + 2 w delta + delta^2, and C(15,2) counts ordered pairs of K_6-edges!)
    Let's compute BOTH A[i, j] (32x32) and D[d, i, j] (1024x32x32) in exact fp64!
    """
    N = 1024
    m = len(F_idx)  # 32
    idx = torch.arange(N, device=device)
    xor_idx = idx.unsqueeze(1) ^ idx.unsqueeze(0)  # (N, N)
    w = torch.tensor(w_np, dtype=torch.float64, device=device)
    W = w[xor_idx]  # (N, N)
    F_t = torch.tensor(F_idx, dtype=torch.long, device=device)

    # 1. Adjacent term A[i, j]: fix v0 = 0, v1 = f1, v2 = f2
    #    u(y) = w[y] * W[f1, y] * W[f2, y]
    #    TriSum = sum_{a,b,c} u(a) u(b) u(c) W[a,b] W[b,c] W[c,a] = tr((diag(u) W)^3)
    #    Wait: A[i, j] = W[f1, f2] * TriSum(0, f1, f2).
    A = torch.zeros((m, m), dtype=torch.float64, device=device)
    for i in range(m):
        f1 = F_idx[i]
        u1 = w * W[f1]  # (N,)
        nz = torch.nonzero(u1 > 0.0, as_tuple=False).squeeze(1)
        if nz.numel() == 0:
            continue
        u1_s = u1[nz]       # (s,)
        W_s = W[nz][:, nz]  # (s, s)
        # For all j in 0..m-1: u_ij(y) = u1_s(y) * W[F_t[j], nz]
        U_j = u1_s.unsqueeze(0) * W[F_t][:, nz]  # (m, s)
        # B[j, a, b] = U_j[j, a] * W_s[a, b]
        B = U_j.unsqueeze(2) * W_s.unsqueeze(0)  # (m, s, s)
        B2 = torch.bmm(B, B)
        tr3 = (B2 * B.transpose(1, 2)).sum(dim=(1, 2))  # (m,)
        A[i] = W[f1, F_t] * tr3

    # 2. Disjoint term D[d, i, j]: fix v0 = 0, v1 = f1, v2 = d, v3 = d^f2
    #    Prefactor P(d, i, j) = W[0, d] * W[0, d^f2] * W[f1, d] * W[f1, d^f2]
    #    EdgeSum(d, i, j) = sum_{a,b} u(a) u(b) W[a, b] where u(a) = w[a]*W[f1,a]*W[d,a]*W[d^f2,a].
    D = torch.zeros((N, m, m), dtype=torch.float64, device=device)
    for i in range(m):
        f1 = F_idx[i]
        u1 = w * W[f1]  # (N,)
        nz = torch.nonzero(u1 > 0.0, as_tuple=False).squeeze(1)
        s = nz.numel()
        if s == 0:
            continue
        u1_s = u1[nz]       # (s,)
        W_s = W[nz][:, nz]  # (s, s)
        W_to_nz = W[:, nz]  # (N, s): row x is W[x, nz]

        # Prefactor for all d (0..N-1) and j (0..m-1):
        # d_f2[d, j] = d ^ F_t[j]
        d_f2 = idx.unsqueeze(1) ^ F_t.unsqueeze(0)  # (N, m)
        P_left = (w * W[f1]).unsqueeze(1)  # (N, 1): W[0, d] * W[f1, d]
        P_right = w[d_f2] * W[f1][d_f2]    # (N, m): W[0, d^f2] * W[f1, d^f2]
        P = P_left * P_right               # (N, m)

        # Only evaluate d where P_left[d] > 0 (about 256..288 values of d!)
        active_d = torch.nonzero(P_left.squeeze(1) > 0.0, as_tuple=False).squeeze(1)
        # Process active_d in chunks of 64
        chunk = 64
        for c0 in range(0, active_d.numel(), chunk):
            ds = active_d[c0:c0 + chunk]  # (cb,)
            cb = ds.numel()
            # base_u[k, y] = u1_s[y] * W_to_nz[ds[k], y]  -> (cb, s)
            base_u = u1_s.unsqueeze(0) * W_to_nz[ds]  # (cb, s)
            # df2_chunk = ds[:, None] ^ F_t[None, :] -> (cb, m)
            df2_c = ds.unsqueeze(1) ^ F_t.unsqueeze(0)  # (cb, m)
            # U[k, j, y] = base_u[k, y] * W_to_nz[df2_c[k, j], y] -> (cb, m, s)
            U = base_u.unsqueeze(1) * W_to_nz[df2_c]  # (cb, m, s)
            U2d = U.reshape(cb * m, s)
            UW = U2d @ W_s  # (cb * m, s)
            esum = (UW * U2d).sum(dim=1).reshape(cb, m)
            D[ds, i, :] = P[ds] * esum

    # Combine into kernel K[d, i, j] such that:
    # t_2nd = (1 / N^6) * sum_{x, d, i, j} delta(x, i) * delta(x^d, j) * K[d, i, j]
    # Note: for a fixed x, sum_{d, i, j} delta(x, i) delta(x^d, j) K[d, i, j].
    # Since K is multiplied by 1/N^6, let's keep exact scaling:
    # Wait: t(K_6) = t0 + g^T delta + (1/2) delta^T H delta + ...
    # So (1/2) delta^T H delta = (1 / N^6) * sum_{x, d, i, j} delta(x, i) delta(x^d, j) * (60 * I_{d=0} A[i,j] + 45 * D[d,i,j]).
    K = 45.0 * D
    K[0] += 60.0 * A
    return K.cpu().numpy() / (float(N) ** 6)


@torch.no_grad()
def exact_noncayley_k6_from_matrix(W: torch.Tensor):
    """
    Exact monochromatic K_6 homomorphism density t(K_6, W) for an ARBITRARY symmetric (N, N)
    graphon W on N=1024 vertices — used ONLY to verify a specific candidate perturbation!
    Wait: for general W (without Cayley symmetry), we can still compute t(K_6, W) for any
    perturbation of the form W[x, y] = q(x^y) + a * c_{x^y} * (-1)^<chi, x> because
    it IS invariant under the index-2 subgroup H_chi = {t : <chi, t> = 0} (size 512)!!
    Wait: for ANY single character chi != 0, there are only TWO orbits of vertices:
      Orbit 0: {x : <chi, x> = 0} (512 vertices, pick representative v0 = 0)
      Orbit 1: {x : <chi, x> = 1} (512 vertices, pick representative v0 = x_1 with <chi, x_1> = 1)
    So t(K_6, W) = 0.5 * (t_from(v0=0) + t_from(v0=x_1))!!
    THAT TAKES ONLY 2x THE CAYLEY TIME (actually even faster: just fix v0=0 and v0=x_1)!
    """
    pass


@torch.no_grad()
def eval_chi_perturbation_k6(q_np: np.ndarray, F_idx: np.ndarray, chi: int, c_vec: np.ndarray, a_val: float, device):
    """
    Exact K_6 monochromatic density for the non-Cayley perturbation:
      W_a[x, y] = q[x^y] + a * c[x^y] * (-1)^<chi, x>   (requires <chi, f> = 0 whenever c[f] != 0!)
    Since <chi, x^t> = <chi, x> ^ <chi, t>, translating by any t in ker(chi) leaves W_a invariant!
    Wait: translating by t with <chi, t> = 1 flips the sign of a -> -a!
    Therefore:
      t_from(v0 = x_1, +a) == t_from(v0 = 0, -a) !!
    Wait: let's check both v0 = 0 and v0 = x_1 directly on W_a to be 1000% sure (zero assumptions)!
    """
    N = 1024
    idx_np = np.arange(N, dtype=np.int64)
    # popcount parity of (chi & x)
    parity = np.array([bin(chi & x).count("1") & 1 for x in range(N)], dtype=np.int64)
    sgn = 1.0 - 2.0 * parity  # +1 if <chi, x> == 0, -1 if <chi, x> == 1

    # Verify symmetry: for every f in F with |c_vec| > 1e-12, <chi, f> must be 0
    for j, f in enumerate(F_idx):
        if abs(c_vec[j]) > 1e-12:
            assert (bin(chi & int(f)).count("1") & 1) == 0, f"Non-symmetric chi={chi} f={f}!"

    xor_np = idx_np[:, None] ^ idx_np[None, :]
    W_np = q_np[xor_np].copy()
    for j, f in enumerate(F_idx):
        if abs(c_vec[j]) > 1e-15:
            # For each x, y = x ^ f: W[x, y] += a * c_vec[j] * sgn[x]
            W_np[idx_np, idx_np ^ int(f)] += a_val * c_vec[j] * sgn

    assert np.allclose(W_np, W_np.T, atol=1e-15), "W_np not symmetric!"
    assert W_np.min() >= -1e-15 and W_np.max() <= 1.0 + 1e-15, f"Out of [0,1]: [{W_np.min()}, {W_np.max()}]"
    W_np = np.clip(W_np, 0.0, 1.0)

    W_red = torch.tensor(W_np, dtype=torch.float64, device=device)
    W_blue = 1.0 - W_red

    # Pick one representative from parity 0 (v0 = 0) and one from parity 1 (if chi != 0)
    reps = [0]
    if chi != 0:
        x1 = int(np.where(parity == 1)[0][0])
        reps.append(x1)

    def single_color_from_reps(W: torch.Tensor):
        tot = 0.0
        for v0 in reps:
            w0 = W[v0]  # (N,)
            acc_v0 = 0.0
            for v1 in range(N):
                w01 = w0[v1].item()
                if w01 == 0.0:
                    continue
                u = w0 * W[v1]
                nz = torch.nonzero(u > 0.0, as_tuple=False).squeeze(1)
                s = nz.numel()
                if s == 0:
                    continue
                u_s = u[nz]
                W_s = W[nz][:, nz]
                V = W_s * u_s.unsqueeze(0)
                sub = 0.0
                chunk = 64
                for b0 in range(0, s, chunk):
                    b1 = min(s, b0 + chunk)
                    Vb = V[b0:b1]
                    B = Vb.unsqueeze(2) * W_s.unsqueeze(0)
                    B2 = torch.bmm(B, B)
                    tr3 = (B2 * B.transpose(1, 2)).sum(dim=(1, 2))
                    sub += torch.dot(u_s[b0:b1], tr3).item()
                acc_v0 += w01 * sub
            tot += acc_v0 / (float(N) ** 5)
        return tot / len(reps)

    tr = single_color_from_reps(W_red)
    tb = single_color_from_reps(W_blue)
    return tr + tb, tr, tb


def main():
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} | EXACT 16,384-DIM NON-CAYLEY HESSIAN SCAN ON [Jac2026] (C_89c K_6)", flush=True)
    q_np, F_idx = build_jac2026()
    print(f"|F| = {len(F_idx)}, p = {1105/1541:.12f}, Jac2026 exact = {JAC_EXACT*SCALE_2_14:.12f} * 2^-14", flush=True)

    t0 = time.time()
    K_red = compute_single_color_kernel(q_np, F_idx, device)
    t1 = time.time()
    print(f"Computed exact red 2nd-order kernel K_red (1024x32x32) in {t1-t0:.2f}s", flush=True)
    K_blue = compute_single_color_kernel(1.0 - q_np, F_idx, device)
    t2 = time.time()
    print(f"Computed exact blue 2nd-order kernel K_blue (1024x32x32) in {t2-t1:.2f}s", flush=True)

    # Note: changing W_red -> W_red + Delta changes W_blue -> W_blue - Delta;
    # quadratic term has (-1)^2 = +1, so K_tot = K_red + K_blue!
    K_tot = K_red + K_blue

    # Walsh-Hadamard Transform along d (axis 0):
    # For delta(x, i) = c_i * (-1)^<chi, x> (with <chi, f_i> = 0):
    #   sum_{x, d} delta(x, i) delta(x^d, j) K[d, i, j]
    #   = sum_x (-1)^<chi, x> (-1)^<chi, x> * sum_d (-1)^<chi, d> K[d, i, j] * c_i c_j
    #   = N * c^T K_hat[chi] c !
    # So t_2nd(a) = a^2 * N * (c^T K_hat[chi] c), i.e., c_2 = N * (c^T K_hat[chi] c)!
    K_hat = fwht_axis0(K_tot) * 1024.0  # (1024, 32, 32): exact coeff of a^2 for unit-norm c!

    # Symmetrize each 32x32 block and restrict to valid symmetric subspace F_chi = {j : <chi, F_idx[j]> = 0}
    results = []
    for chi in range(1024):
        valid = [j for j, f in enumerate(F_idx) if (bin(chi & int(f)).count("1") & 1) == 0]
        if len(valid) == 0:
            continue
        M = K_hat[chi][np.ix_(valid, valid)]
        asym = float(np.max(np.abs(M - M.T)))
        M_sym = 0.5 * (M + M.T)
        evals, evecs = np.linalg.eigh(M_sym)
        lam_min = float(evals[0])
        v_min = evecs[:, 0]
        results.append((lam_min, chi, len(valid), asym, valid, v_min, float(evals[-1])))

    results.sort(key=lambda r: r[0])
    n_neg = sum(1 for r in results if r[0] < -1e-18)
    print(f"\n=== COMPLETE NON-CAYLEY HESSIAN SPECTRUM OVER ALL 1,024 CHARACTERS ===", flush=True)
    print(f"Total characters with STRICTLY NEGATIVE eigenvalue (lambda_min < 0): {n_neg} / 1024", flush=True)
    print(f"Top 15 lowest eigenvalues (c_2 = coeff of a^2 in t(K_6)):", flush=True)
    for rank, (lam, chi, dim, asym, valid, v_min, lam_max) in enumerate(results[:15]):
        print(f"  #{rank+1:2d}: chi={chi:4d} (bin={chi:010b}) dim={dim:2d} lam_min={lam:+.8e} lam_max={lam_max:+.4e} asym={asym:.2e}", flush=True)

    # Also inspect chi=0 (pure Cayley F-split)
    r0 = [r for r in results if r[1] == 0][0]
    print(f"\nchi=0 (pure Cayley F-split): dim={r0[2]} lam_min={r0[0]:+.8e} lam_max={r0[6]:+.4e}", flush=True)

    # Direct verification of the top mode (chi_best) via exact non-Cayley K_6 evaluation!
    lam_best, chi_best, dim_best, _, valid_best, v_best, _ = results[0]
    c_full = np.zeros(32, dtype=np.float64)
    c_full[valid_best] = v_best
    c_full /= np.max(np.abs(c_full))  # scale so max |c_j| = 1 -> valid for |a| <= min(p, 1-p) = 436/1541 ~ 0.2829
    pred_c2 = float(c_full @ (0.5 * (K_hat[chi_best] + K_hat[chi_best].T)) @ c_full)
    print(f"\n=== DIRECT EXACT K_6 VERIFICATION OF BEST MODE chi={chi_best} (bin={chi_best:010b}) ===", flush=True)
    print(f"Predicted c_2 (for max|c|=1) = {pred_c2:+.12e}", flush=True)
    print(f"c_full (nonzero entries): {np.round(c_full[valid_best], 6)}", flush=True)

    # Test a = 0.01 (finite-diff check of c_2) and if negative, sweep a up to 0.2829!
    a_test = 0.01
    t_a, tr_a, tb_a = eval_chi_perturbation_k6(q_np, F_idx, chi_best, c_full, a_test, device)
    emp_c2 = (t_a - JAC_EXACT) / (a_test * a_test)
    print(f"a={a_test}: exact K_6 = {t_a:.18e} | diff = {t_a - JAC_EXACT:+.6e} | emp_c2 = {emp_c2:+.12e} (ratio={emp_c2/pred_c2:.6f})", flush=True)

    if pred_c2 < -1e-18 or t_a < JAC_EXACT:
        print("\n>>> NEGATIVE CURVATURE CONFIRMED!! SWEEPING AMPLITUDE a TO BEAT [Jac2026]!! <<<", flush=True)
        a_max = min(1105.0 / 1541.0, 436.0 / 1541.0) - 1e-6
        best_t = JAC_EXACT
        best_a = 0.0
        for a in [0.02, 0.05, 0.10, 0.15, 0.20, 0.25, a_max]:
            ta, _, _ = eval_chi_perturbation_k6(q_np, F_idx, chi_best, c_full, a, device)
            gain = (JAC_EXACT - ta) * SCALE_2_14
            print(f"  a={a:.6f}: K_6 = {ta*SCALE_2_14:.12f}*2^-14 | gain = {gain:+.6e}*2^-14", flush=True)
            if ta < best_t:
                best_t = ta
                best_a = a
        np.savez("/c89c_best_noncayley.npz", chi=chi_best, c_full=c_full, best_a=best_a, best_t=best_t, F_idx=F_idx)
        print(f">>> SAVED /c89c_best_noncayley.npz | BEST K_6 = {best_t*SCALE_2_14:.12f}*2^-14 at a={best_a:.6f} <<<", flush=True)


if __name__ == "__main__":
    main()
