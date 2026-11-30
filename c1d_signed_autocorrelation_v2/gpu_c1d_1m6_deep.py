#!/usr/bin/env python3
"""
Deep N = 1,638,400 Sub-1.451300 Crusher!
Seeded directly from our 1.451300883997042 (N = 1,638,400) world-record checkpoint.
Dwells deeper in the low-beta Golden Zone (beta = 5e3..1.5e5, clip_hi = 140) to push
past 1.451300 at the EXACT same grid resolution as [Kir2026] (N = 1,638,400)!
"""
import math, os, time
import numpy as np
import torch

TARGET = 1.451304858253017  # [Kir2026] N=1,638,400


def smooth_fft_len(N: int) -> int:
    x = 2 * N
    for p in (2, 3, 5):
        while x % p == 0:
            x //= p
    return 2 * N if x == 1 else (1 << (2 * N - 1).bit_length())


@torch.no_grad()
def exact_c1d_gpu(v: torch.Tensor):
    N = v.shape[0]
    L = smooth_fft_len(N)
    u = v * (float(N) / v.sum())
    F = torch.fft.rfft(u, n=L)
    c = (2.0 / float(N)) * torch.fft.irfft(F * F, n=L)[: 2 * N - 1]
    return c.abs().max().item(), c


@torch.no_grad()
def build_fourier_precond(v0: torch.Tensor, alpha_frac: float = 0.007, power: float = 0.92, clip_hi: float = 140.0):
    F_N = torch.fft.rfft(v0)
    mag = F_N.abs()
    alpha = alpha_frac * mag.max() + torch.quantile(mag, 0.15)
    P = (mag * mag + alpha * alpha).pow(-0.5 * power)
    P = P / P.mean()
    return P.clamp(0.03, clip_hi)


def gpu_lbfgs(x0, fg_fn, maxiter=4000, m=18, gtol=1e-16, check_fn=None, check_every=500):
    x = x0.clone()
    f, g = fg_fn(x)
    s_hist, y_hist, rho_hist = [], [], []
    best_x = x.clone()
    best_f = f
    last_it = 0

    for it in range(1, maxiter + 1):
        last_it = it
        gnorm = g.norm().item()
        if gnorm < gtol:
            break
        q = g.clone()
        k_len = len(s_hist)
        alphas = [0.0] * k_len
        for i in range(k_len - 1, -1, -1):
            a = rho_hist[i] * torch.dot(s_hist[i], q).item()
            alphas[i] = a
            q.add_(y_hist[i], alpha=-a)
        if k_len > 0:
            sy_last = torch.dot(s_hist[-1], y_hist[-1]).item()
            yy_last = torch.dot(y_hist[-1], y_hist[-1]).item()
            gamma = max(min(sy_last / (yy_last + 1e-30), 1e7), 1e-13)
        else:
            gamma = min(1.0, 1.0 / (gnorm + 1e-12))
        r = q * gamma
        for i in range(k_len):
            b = rho_hist[i] * torch.dot(y_hist[i], r).item()
            r.add_(s_hist[i], alpha=(alphas[i] - b))
        d = -r
        dg = torch.dot(d, g).item()
        if dg >= 0.0:
            s_hist.clear(); y_hist.clear(); rho_hist.clear()
            d = -g
            dg = -gnorm * gnorm

        step = 1.0
        accepted = False
        for _ in range(30):
            x_new = x + step * d
            f_new, g_new = fg_fn(x_new)
            if math.isfinite(f_new) and f_new <= f + 1e-4 * step * dg:
                accepted = True
                break
            step *= 0.45
        if not accepted:
            if k_len > 0:
                s_hist.clear(); y_hist.clear(); rho_hist.clear()
                continue
            break

        s = x_new - x
        y = g_new - g
        sy = torch.dot(s, y).item()
        if sy > 1e-26 * s.norm().item() * y.norm().item():
            if len(s_hist) >= m:
                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
            s_hist.append(s); y_hist.append(y); rho_hist.append(1.0 / sy)

        x, f, g = x_new, f_new, g_new
        if f < best_f:
            best_f = f
            best_x = x.clone()
        if check_fn is not None and it % check_every == 0:
            check_fn(it, x)

    return best_x, best_f, last_it


def run_lse(v_init, schedule, out_path, tr, m_lbfgs=18, use_precond=True, alpha_frac=0.007, power=0.92, clip_hi=140.0, tag=""):
    device = v_init.device
    N = v_init.shape[0]
    L = smooth_fft_len(N)
    M = 2 * N - 1
    v = v_init.clone()
    v *= float(N) / v.sum()
    OBJ_SCALE = 1e6

    for st_idx, (beta, maxit) in enumerate(schedule):
        t0 = time.time()
        v_base = v.clone()
        P = build_fourier_precond(v_base, alpha_frac=alpha_frac, power=power, clip_hi=clip_hi) if use_precond else None

        def apply_P(z):
            return z if P is None else torch.fft.irfft(P * torch.fft.rfft(z, n=N), n=N)

        @torch.no_grad()
        def fg(z):
            vv = v_base + apply_P(z)
            S = vv.sum()
            scale = float(N) / S
            u = vv * scale
            F = torch.fft.rfft(u, n=L)
            c = (2.0 / float(N)) * torch.fft.irfft(F * F, n=L)[:M]
            mx_c = c.abs().max()
            e_pos = torch.exp(beta * (c - mx_c))
            e_neg = torch.exp(beta * (-c - mx_c))
            Z = e_pos.sum() + e_neg.sum()
            val = OBJ_SCALE * ((mx_c + torch.log(Z) / beta).item() - TARGET)
            w = (OBJ_SCALE / Z) * (e_pos - e_neg)
            Fw = torch.fft.rfft(w, n=L)
            g_u = (4.0 / float(N)) * torch.fft.irfft(Fw * torch.conj(F), n=L)[:N]
            dot_gu = torch.dot(g_u, u) / float(N)
            g_v = scale * (g_u - dot_gu)
            return val, apply_P(g_v)

        def on_check(it, z_cur):
            vv = v_base + apply_P(z_cur)
            mx, _ = exact_c1d_gpu(vv)
            if mx < tr["mx"]:
                tr["mx"] = mx
                tr["v"] = (vv * (float(N) / vv.sum())).clone()
                np.save(out_path, tr["v"].cpu().numpy())

        z0 = torch.zeros(N, dtype=torch.float64, device=device)
        z_opt, _, n_it = gpu_lbfgs(z0, fg, maxiter=maxit, m=m_lbfgs, check_fn=on_check, check_every=500)
        v = v_base + apply_P(z_opt)
        v *= float(N) / v.sum()
        mx, c = exact_c1d_gpu(v)
        if mx < tr["mx"]:
            tr["mx"] = mx
            tr["v"] = v.clone()
            np.save(out_path, tr["v"].cpu().numpy())
        n_flat = int((c.abs() >= mx - 1e-10).sum().item())
        sub = " *** SUB-1.451300!! ***" if tr["mx"] < 1.451300 else ""
        print(
            f"  [{tag} N={N:7d} st={st_idx:2d} P={int(use_precond)} beta={beta:.1e} it={n_it:4d}] "
            f"C1d={mx:.15f} best={tr['mx']:.15f} vs_Kir={TARGET-tr['mx']:+.4e} "
            f"v=[{v.min().item():.1f},{v.max().item():.1f}] flat10={n_flat} dt={time.time()-t0:.1f}s{sub}",
            flush=True,
        )
    return tr["mx"], tr["v"]


def main():
    device = torch.device("cuda")
    v = torch.tensor(np.load("/c1d_brk_N1638400_r1.npy"), dtype=torch.float64, device=device)
    v *= float(v.shape[0]) / v.sum()
    mx0, _ = exact_c1d_gpu(v)
    print(f"GPU: {torch.cuda.get_device_name(0)} | DEEP N=1,638,400 SUB-1.451300 CRUSHER | init={mx0:.15f} (vs_Kir={TARGET-mx0:+.4e})", flush=True)

    out16 = "/c1d_1m6_N1638400.npy"
    tr16 = {"mx": mx0, "v": v.clone()}

    for rnd in range(1, 3):
        print(f"\n=== DEEP N=1,638,400 ROUND {rnd}/2 ===", flush=True)
        sched = [
            (5e3,   3000),
            (1.5e4, 3500),
            (5e4,   3500),
            (2e5,   3500),
            (1.5e6, 3000),
            (1.5e7, 3000),
            (1.5e8, 3000),
            (1.5e9, 3500),
            (1.5e10, 3500),
            (1.5e11, 3500),
            (1e12,  2000),
        ]
        run_lse(tr16["v"], sched, out16, tr16, m_lbfgs=18, alpha_frac=0.007, power=0.92, clip_hi=140.0, tag=f"D16r{rnd}")
    run_lse(tr16["v"], [(4e11, 1500), (1.5e12, 1500)], out16, tr16, m_lbfgs=18, use_precond=False, tag="D16p")
    print(f"\n>>> DEEP N=1,638,400 FINAL BEST: {tr16['mx']:.15f} (vs_Kir={TARGET-tr16['mx']:+.4e})", flush=True)


if __name__ == "__main__":
    main()
