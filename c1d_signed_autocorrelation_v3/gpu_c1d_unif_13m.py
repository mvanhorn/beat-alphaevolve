#!/usr/bin/env python3
"""
gpu_c1d_unif_13m.py
Full-Domain N = 13,107,200 (8x uniform refinement of merged N = 1,638,400; 2x of our N = 6,553,600 record!)
L = 2 * N = 26,214,400 = 2^20 * 5^2 (5-smooth for cuFFT AND 2*N - 1 < 2^25 -> 100% Lemma 2 3-prime NTT certifiable!).
Runs on NVIDIA A100-SXM4-40GB (~5.5 GB VRAM with m=16 L-BFGS).
"""
import os, math, time
import numpy as np
import torch

TARGET_MERGED = 1.451300424491136
TARGET_KIR    = 1.451304858253017
SRC_PATH = "/content/checkpoints/c1d_unif_6m5/best_unif_6m5_deep.npy"
if not os.path.exists(SRC_PATH):
    SRC_PATH = "/content/checkpoints/c1d_unif_6m5/best_unif_6m5.npy"
OUT_DIR = "/content/checkpoints/c1d_unif_13m"
os.makedirs(OUT_DIR, exist_ok=True)
device = torch.device("cuda")
print(f"=== C_1d FULL UNIFORM N=13,107,200 (8x, L=26,214,400) on {torch.cuda.get_device_name(0)} ===", flush=True)

v6 = np.load(SRC_PATH).astype(np.float64)
assert len(v6) == 6553600
v_np = np.repeat(v6, 2)
N = len(v_np)
assert N == 13107200
L = 2 * N
M = 2 * N - 1

@torch.no_grad()
def exact_c1d_gpu(v: torch.Tensor):
    u = v * (float(N) / v.sum())
    F = torch.fft.rfft(u, n=L)
    c = (2.0 / float(N)) * torch.fft.irfft(F * F, n=L)[:M]
    return float(c.abs().max().item()), c

@torch.no_grad()
def build_fourier_precond(v0: torch.Tensor, alpha_frac=0.005, power=0.95, clip_hi=280.0):
    F_N = torch.fft.rfft(v0)
    mag = F_N.abs()
    alpha = alpha_frac * mag.max() + torch.quantile(mag, 0.15)
    P = (mag * mag + alpha * alpha).pow(-0.5 * power)
    P = P / P.mean()
    return P.clamp(0.02, clip_hi)

def gpu_lbfgs(x0, fg_fn, maxiter=3000, m=16, gtol=1e-16, check_fn=None, check_every=500):
    x = x0.clone()
    f, g = fg_fn(x)
    s_hist, y_hist, rho_hist = [], [], []
    best_x = x.clone(); best_f = f; last_it = 0
    for it in range(1, maxiter + 1):
        last_it = it
        gnorm = g.norm().item()
        if gnorm < gtol: break
        q = g.clone()
        k_len = len(s_hist)
        alphas = [0.0] * k_len
        for i in range(k_len - 1, -1, -1):
            a = rho_hist[i] * torch.dot(s_hist[i], q).item()
            alphas[i] = a; q.add_(y_hist[i], alpha=-a)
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
            d = -g; dg = -gnorm * gnorm
        step = 1.0; accepted = False
        for _ in range(30):
            x_new = x + step * d
            f_new, g_new = fg_fn(x_new)
            if math.isfinite(f_new) and f_new <= f + 1e-4 * step * dg:
                accepted = True; break
            step *= 0.45
        if not accepted:
            if k_len > 0:
                s_hist.clear(); y_hist.clear(); rho_hist.clear(); continue
            break
        s = x_new - x; y = g_new - g
        sy = torch.dot(s, y).item()
        if sy > 1e-26 * s.norm().item() * y.norm().item():
            if len(s_hist) >= m:
                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
            s_hist.append(s); y_hist.append(y); rho_hist.append(1.0 / sy)
        x, f, g = x_new, f_new, g_new
        if f < best_f:
            best_f = f; best_x = x.clone()
        if check_fn is not None and it % check_every == 0:
            check_fn(it, x)
    return best_x, best_f, last_it

def run_lse(v_init, schedule, out_path, tr, m_lbfgs=16, use_precond=True, tag="U13M"):
    v = v_init.clone()
    v *= float(N) / v.sum()
    OBJ_SCALE = 1e6
    for st_idx, (beta, maxit) in enumerate(schedule):
        t0 = time.time()
        v_base = v.clone()
        P = build_fourier_precond(v_base) if use_precond else None
        def apply_P(z):
            return z if P is None else torch.fft.irfft(P * torch.fft.rfft(z, n=N), n=N)
        @torch.no_grad()
        def fg(z):
            vv = v_base + apply_P(z)
            S = vv.sum(); scale = float(N) / S; u = vv * scale
            F = torch.fft.rfft(u, n=L)
            c = (2.0 / float(N)) * torch.fft.irfft(F * F, n=L)[:M]
            mx_c = c.abs().max()
            e_pos = torch.exp(beta * (c - mx_c))
            e_neg = torch.exp(beta * (-c - mx_c))
            Z = e_pos.sum() + e_neg.sum()
            val = OBJ_SCALE * ((mx_c + torch.log(Z) / beta).item() - 1.45129)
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
            tr["mx"] = mx; tr["v"] = v.clone(); np.save(out_path, tr["v"].cpu().numpy())
        n_flat = int((c.abs() >= mx - 1e-10).sum().item())
        mark = " *** SUB-1.451300!! ***" if tr["mx"] < 1.451300 else ""
        print(f"  [{tag} st={st_idx:2d} P={int(use_precond)} beta={beta:.1e} it={n_it:4d}] C1d={mx:.15f} best={tr['mx']:.15f} gain={TARGET_MERGED-tr['mx']:+.4e} L0={v[0].item():.1f} R0={v[-1].item():.1f} rng=[{v.min().item():.1f},{v.max().item():.1f}] flat10={n_flat} dt={time.time()-t0:.1f}s{mark}", flush=True)
    return tr["mx"], tr["v"]

v = torch.tensor(v_np, dtype=torch.float64, device=device)
mx0, _ = exact_c1d_gpu(v)
out_path = os.path.join(OUT_DIR, "best_unif_13m.npy")
tr = {"mx": mx0, "v": v.clone()}
print(f"[INIT] N={N} C_1d = {mx0:.15f} (L0={v[0].item():.1f}, R0={v[-1].item():.1f}, min={v.min().item():.1f})", flush=True)

t_all = time.time()
for rnd in range(1, 3):
    print(f"\n=== FULL UNIFORM N=13,107,200 GOLDEN-ZONE ROUND {rnd}/2 ===", flush=True)
    sched = [
        (1.5e3,  2500),
        (5.0e3,  3000),
        (1.5e4,  3000),
        (5.0e4,  3000),
        (2.0e5,  3000),
        (1.5e6,  2500),
        (1.5e7,  2500),
        (1.5e8,  2500),
        (1.5e9,  3000),
        (1.5e10, 3000),
        (1.5e11, 2500),
        (1.0e12, 2000),
    ]
    run_lse(tr["v"], sched, out_path, tr, m_lbfgs=16, use_precond=True, tag=f"U13Mr{rnd}")
run_lse(tr["v"], [(4e11, 1200), (1.5e12, 1200), (4e12, 1000)], out_path, tr, m_lbfgs=16, use_precond=False, tag="U13Mp")
print(f"\n>>> TOTAL TIME {time.time()-t_all:.1f}s | FINAL UNIFORM N={N} C_1d = {tr['mx']:.15f} (gain vs merged = {TARGET_MERGED-tr['mx']:+.4e}, vs Kir = {TARGET_KIR-tr['mx']:+.4e})", flush=True)
