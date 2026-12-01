#!/usr/bin/env python3
"""
gpu_c1d_unif_6m5.py
Full-Domain N = 6,553,600 (4x uniform refinement of N = 1,638,400, L = 13,107,200 = 2^19 * 5^2 5-smooth!)
Exact Fourier-Preconditioned GPU L-BFGS (gpu_c1d_1m6_deep.py architecture) on NVIDIA A100-40GB.
Targets SUB-1.451300 (1.45129x) while staying 100% compatible with Lemma 2's 3-prime NTT verifier (2N-1 < 2^24 < 2^25)!
"""
import os, gzip, math, time
import numpy as np
import torch

TARGET_MERGED = 1.451300424491136
TARGET_KIR    = 1.451304858253017
OUT_DIR = "/content/checkpoints/c1d_unif_6m5"
os.makedirs(OUT_DIR, exist_ok=True)
device = torch.device("cuda")
print(f"=== C_1d FULL UNIFORM N=6,553,600 (4x, L=13,107,200) SUB-1.451300 CRUSHER on {torch.cuda.get_device_name(0)} ===", flush=True)

gz_path = "/c1d_upper_n1638400.i64le.gz"
if not os.path.exists(gz_path):
    gz_path = "/content/c1d_upper_n1638400.i64le.gz"
with gzip.open(gz_path, "rb") as fp:
    raw_int = np.frombuffer(fp.read(), dtype="<i8")
f0 = raw_int.astype(np.float64)
f0 = f0 * (float(len(f0)) / f0.sum())

# Upsample 4x uniformly: N = 6,553,600 (L = 2*N = 13,107,200 = 2^19 * 5^2, 5-smooth!)
v_np = np.repeat(f0, 4)
N = len(v_np)
assert N == 6553600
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

def gpu_lbfgs(x0, fg_fn, maxiter=3000, m=18, gtol=1e-16, check_fn=None, check_every=500):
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

def run_lse(v_init, schedule, out_path, tr, m_lbfgs=18, use_precond=True, tag="U6M5"):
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
            val = OBJ_SCALE * ((mx_c + torch.log(Z) / beta).item() - TARGET_MERGED)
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
        mark = " *** SUB-1.451300!! ***" if tr["mx"] < 1.451300 else (" *NEW RECORD*" if tr["mx"] < TARGET_MERGED - 1e-10 else "")
        print(f"  [{tag} st={st_idx:2d} P={int(use_precond)} beta={beta:.1e} it={n_it:4d}] C1d={mx:.15f} best={tr['mx']:.15f} gain={TARGET_MERGED-tr['mx']:+.4e} L0={v[0].item():.1f} R0={v[-1].item():.1f} rng=[{v.min().item():.1f},{v.max().item():.1f}] flat10={n_flat} dt={time.time()-t0:.1f}s{mark}", flush=True)
    return tr["mx"], tr["v"]

v = torch.tensor(v_np, dtype=torch.float64, device=device)
mx0, _ = exact_c1d_gpu(v)
print(f"[CALIBRATION] Init uniform N={N} C_1d = {mx0:.15f}", flush=True)
out_path = os.path.join(OUT_DIR, "best_unif_6m5.npy")
tr = {"mx": mx0, "v": v.clone()}

t_all = time.time()
for rnd in range(1, 3):
    print(f"\n=== FULL UNIFORM N=6,553,600 GOLDEN-ZONE ROUND {rnd}/2 ===", flush=True)
    sched = [
        (1.5e3,  3000),
        (5.0e3,  3500),
        (1.5e4,  3500),
        (5.0e4,  3500),
        (2.0e5,  3500),
        (1.5e6,  3000),
        (1.5e7,  3000),
        (1.5e8,  3000),
        (1.5e9,  3500),
        (1.5e10, 3500),
        (1.5e11, 3500),
        (1.0e12, 2500),
    ]
    run_lse(tr["v"], sched, out_path, tr, m_lbfgs=18, use_precond=True, tag=f"U6M5r{rnd}")
run_lse(tr["v"], [(4e11, 1500), (1.5e12, 1500), (4e12, 1000)], out_path, tr, m_lbfgs=18, use_precond=False, tag="U6M5p")

# Boundary-layer scaling analysis on the N=6.55M record!
bv = tr["v"].cpu().numpy()
print(f"\n=== BOUNDARY-LAYER SCALING ANALYSIS (N={N}, C_1d={tr['mx']:.15f}) ===", flush=True)
for side_name, arr in [("Left (x -> -1/4+)", bv[:8192]), ("Right (x -> +1/4-)", bv[-8192:][::-1])]:
    print(f"  {side_name}: [0]={arr[0]:+.2f} [1]={arr[1]:+.2f} [2]={arr[2]:+.2f} [4]={arr[4]:+.2f} [16]={arr[16]:+.2f} [64]={arr[64]:+.2f}", flush=True)
    for lo, hi in [(1, 32), (2, 128), (4, 512), (8, 2048)]:
        xs = (np.arange(lo, hi) + 0.5) * (0.5 / N)
        ys = np.abs(arr[lo:hi])
        mask = ys > 1e-6
        if mask.sum() > 5:
            lx = np.log(xs[mask]); ly = np.log(ys[mask])
            slope, intercept = np.polyfit(lx, ly, 1)
            pred = slope * lx + intercept
            r2 = 1.0 - np.sum((ly - pred)**2) / np.sum((ly - ly.mean())**2)
            print(f"    win [{lo:4d}..{hi:4d}] eps=[{xs[0]:.2e},{xs[-1]:.2e}]: alpha={-slope:.5f}, C={math.exp(intercept):.5f}, R^2={r2:.6f}", flush=True)

print(f"\n>>> TOTAL TIME {time.time()-t_all:.1f}s | FINAL UNIFORM N={N} C_1d = {tr['mx']:.15f} (gain vs merged = {TARGET_MERGED-tr['mx']:+.4e}, vs Kir = {TARGET_KIR-tr['mx']:+.4e})", flush=True)
