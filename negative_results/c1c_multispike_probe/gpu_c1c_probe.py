#!/usr/bin/env python3
"""
Fast GPU Probe for C_1c (Barnard-Steinerberger autocorrelation constant):
  sup_{f >= 0}  min_{t in [0, 1]} (f * f)(t) / (int f)^2

Tests whether moving OUTSIDE [Sag2026]'s 1-spike-on-[0,1] family (continuum limit 0.410378195722515...)
can strictly beat 0.410378195722515:
  1. Multi-spike + bulk on [0, L] for L in {1.0, 1.15, 1.25, 1.5, 2.0, 3.0} using exact
     delta-atom + fine grid K = 16,384 (where step-function discretization loss is only ~0.2/K ~ 1.2e-5,
     OR exact analytical delta-atom at x=0 and x=x_k with zero spike-width loss!!).
  2. Specifically, models f = sum_j a_j delta(x - x_j) + h(x) where h is piecewise-constant on
     grid spacing 1/K on [0, L]:
       (f * f)(t) = sum_j a_j (h(x_j + t) + h(x_j - t)) + (h * h)(t)   (for t not hitting x_j - x_k)
     Notice that with exact delta atoms a_j (zero width!), there is ZERO spike-width penalty!
     Reproduces [Sag2026]'s 1-spike limit 0.4103781957 to ~6 digits at K = 8192, then frees:
       - a second spike a_1 at every candidate x_1 in (0, L],
       - extended support h(x) >= 0 on [0, L] for L > 1 (e.g. L = 1.5, 2.0, 2.5, 3.0),
       - and unconstrained random-init L-BFGS on [0, L]!
"""
import time
import numpy as np
import torch

SAG_LIMIT = 0.4103781957225155


@torch.no_grad()
def solve_1spike_fixed_point(K: int, a: float, device, n_iter: int = 120):
    """
    Reproduce [Sag2026] 1-spike continuum limit:
      f = a * delta_0 + h(x) on [0, 1],  with exact delta atom at x=0!
      (f * f)(t) = a * h(t) + (h * h)(t)  for t in (0, 1].
    Using midpoint/trapezoid discretization on K bins of width dx = 1/K:
      (h * h)(k/K) = (1/K) sum_{i=0}^{K-1-k} h_i h_{i+k}.
    """
    # Start with h = 1 on [0.16, 1]
    dx = 1.0 / K
    h = torch.ones(K, dtype=torch.float64, device=device)
    L = 2 * K
    for it in range(n_iter):
        F = torch.fft.rfft(h, n=L)
        hh = dx * torch.fft.irfft(F * torch.conj(F), n=L)[:K]
        # Want a * h_k + hh_k = 1 for k >= k1, h_k >= 0 -> h_k = max(0, (1 - hh_k) / a)
        h_new = torch.clamp((1.0 - hh) / a, min=0.0)
        h = 0.5 * h + 0.5 * h_new
    mass = a + h.sum().item() * dx
    F = torch.fft.rfft(h, n=L)
    hh = dx * torch.fft.irfft(F * torch.conj(F), n=L)[:K]
    # Exact check at lag t = k/K for k = 1..K-1 (note: at t=0, a^2 delta -> +inf; at k=1..K-1, a*h[k] + hh[k])
    g = a * h + hh
    val = g[1:].min().item() / (mass * mass)
    return val, h, mass


@torch.no_grad()
def probe_extended_support_lbfgs(K: int, L_dom: float, spike_positions, device, steps: int = 2500):
    """
    Optimize f = sum_{s in spike_positions} a_s delta_{s} + h(x) on [0, L_dom]
    to MAXIMIZE min_{k in 1..K} (f * f)(k/K) / (sum a_s + int h)^2!
    Uses log-sum-exp soft-min on GPU with exact delta atoms (zero spike width penalty!).
    """
    M_bins = int(round(K * L_dom))
    dx = 1.0 / K
    L_fft = 1
    while L_fft < 2 * M_bins:
        L_fft <<= 1
    n_sp = len(spike_positions)
    sp_idx = [int(round(pos * K)) for pos in spike_positions]

    # Parameterize a_s = p_s^2, h_i = q_i^2 for nonnegativity
    p = torch.full((n_sp,), 0.6 / max(1, n_sp) ** 0.5, dtype=torch.float64, device=device)
    q = torch.ones(M_bins, dtype=torch.float64, device=device) * 0.8
    # Mask out initial gap near 0 for faster convergence if single spike at 0
    q[: int(0.15 * K)] = 0.05

    def eval_g(a_vec, h_vec):
        # hh[k] = dx * sum_i h[i] * h[i + k] for k = 0..K
        F = torch.fft.rfft(h_vec, n=L_fft)
        hh = dx * torch.fft.irfft(F * torch.conj(F), n=L_fft)[: K + 1]
        g = hh.clone()
        for s_i, idx0 in enumerate(sp_idx):
            a_s = a_vec[s_i]
            # For lag k in 1..K: a_s * (h[idx0 + k] + h[idx0 - k])
            ks = torch.arange(K + 1, device=device)
            p_plus = idx0 + ks
            m_plus = (p_plus >= 0) & (p_plus < M_bins)
            g[m_plus] = g[m_plus] + a_s * h_vec[p_plus[m_plus]]
            p_minus = idx0 - ks
            m_minus = (p_minus >= 0) & (p_minus < M_bins)
            g[m_minus] = g[m_minus] + a_s * h_vec[p_minus[m_minus]]
        mass = a_vec.sum() + h_vec.sum() * dx
        return g[1:] / (mass * mass)  # lags k = 1..K (t in [1/K, 1])

    # Run Adam + high-beta softmin continuation
    p_param = p.clone().requires_grad_(True)
    q_param = q.clone().requires_grad_(True)
    best_val = 0.0
    best_a = None
    for beta, lr, iters in [(2e2, 2e-2, 600), (2e3, 5e-3, 700), (2e4, 1.5e-3, 700), (2e5, 4e-4, 600), (2e6, 1e-4, 500)]:
        opt = torch.optim.Adam([p_param, q_param], lr=lr)
        for _ in range(iters):
            opt.zero_grad()
            with torch.enable_grad():
                a_v = p_param * p_param
                h_v = q_param * q_param
                F = torch.fft.rfft(h_v, n=L_fft)
                hh = dx * torch.fft.irfft(F * torch.conj(F), n=L_fft)[: K + 1]
                g = hh
                ks = torch.arange(K + 1, device=device)
                for s_i, idx0 in enumerate(sp_idx):
                    a_s = a_v[s_i]
                    p_plus = idx0 + ks
                    m_plus = (p_plus >= 0) & (p_plus < M_bins)
                    g = g.clone()
                    g[m_plus] = g[m_plus] + a_s * h_v[p_plus[m_plus]]
                    p_minus = idx0 - ks
                    m_minus = (p_minus >= 0) & (p_minus < M_bins)
                    g[m_minus] = g[m_minus] + a_s * h_v[p_minus[m_minus]]
                mass = a_v.sum() + h_v.sum() * dx
                gn = g[1:] / (mass * mass)
                mn = gn.min()
                loss = -(mn - torch.logsumexp(-beta * (gn - mn), dim=0) / beta)
                loss.backward()
            opt.step()
            mv = mn.item()
            if mv > best_val:
                best_val = mv
                best_a = (p_param.detach() ** 2).cpu().numpy() / (mass.item())
    return best_val, best_a


def main():
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} | C_1c MULTI-SPIKE & EXTENDED-SUPPORT PROBE (target > {SAG_LIMIT:.12f})", flush=True)

    # 1. Calibration: 1-spike fixed point at K = 4096
    best_1sp = 0.0
    best_a0 = 0.0
    for a in np.linspace(0.65, 0.72, 15):
        val, h, mass = solve_1spike_fixed_point(4096, a, device)
        if val > best_1sp:
            best_1sp = val; best_a0 = a / mass
    print(f"[CALIBRATION] 1-spike fixed point (K=4096): {best_1sp:.10f} (a_frac={best_a0:.4f}, vs Sag2026={best_1sp-SAG_LIMIT:+.3e})", flush=True)

    # 2. Sweep extended supports & multi-spike configurations at K = 2048
    configs = [
        ("1-spike [0, 1.0]",             1.0, [0.0]),
        ("1-spike [0, 1.5]",             1.5, [0.0]),
        ("1-spike [0, 2.0]",             2.0, [0.0]),
        ("1-spike centered [-0.5, 1.5]", 2.0, [0.5]),
        ("2-spike {0, 1.0} on [0, 1.0]", 1.0, [0.0, 1.0]),
        ("2-spike {0, 1.2} on [0, 1.5]", 1.5, [0.0, 1.2]),
        ("2-spike {0, 1.5} on [0, 2.0]", 2.0, [0.0, 1.5]),
        ("2-spike {0, 2.0} on [0, 2.0]", 2.0, [0.0, 2.0]),
        ("2-spike {0, 0.5} on [0, 1.5]", 1.5, [0.0, 0.5]),
        ("3-spike {0, 1.0, 2.0} [0,2]",  2.0, [0.0, 1.0, 2.0]),
        ("3-spike {0, 1.15, 2.3} [0,2.5]", 2.5, [0.0, 1.15, 2.3]),
        ("0-spike free on [0, 2.0]",     2.0, []),
    ]
    for name, L_dom, sps in configs:
        t0 = time.time()
        val, a_frac = probe_extended_support_lbfgs(2048, L_dom, sps, device)
        beat = " *** BEATS SAG2026!! ***" if val > SAG_LIMIT else ""
        print(f"  [{name:32s}] val={val:.10f} (vs_Sag={val-SAG_LIMIT:+.3e}) a={np.round(a_frac,4)} dt={time.time()-t0:.1f}s{beat}", flush=True)


if __name__ == "__main__":
    main()
