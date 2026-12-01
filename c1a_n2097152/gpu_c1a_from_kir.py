#!/usr/bin/env python3
"""
Pure-GPU fp64 Projected L-BFGS + Multi-Scale Resolution Ladder for C_1a
(N = 262,144 -> 524,288 -> 1,048,576 -> 2,097,152) warm-started from published
[Kir2026] N=262,144 integer heights (SHA-256 3d395c6a..., 1.502664613439359822...).

Uses shifted fp64 log-sum-exp objective f_shift = (mx - TARGET) + log(Z)/beta
to eliminate catastrophic cancellation near 1.5026646..., plus Bertsekas Active-Set
Projected L-BFGS (m=40) strictly enforcing v >= 0!
"""
import math, time
import numpy as np
import torch

TARGET = 1.502664613439359822  # Exact [Kir2026] value


@torch.no_grad()
def eval_c1a(v: torch.Tensor):
    N = v.numel()
    L = 2 * N
    u = v * (float(N) / v.sum())
    F = torch.fft.rfft(u, n=L)
    c = (2.0 / float(N)) * torch.fft.irfft(F * F, n=L)[: 2 * N - 1]
    return c.max().item(), c


@torch.no_grad()
def lse_fg_shifted(v: torch.Tensor, beta: float):
    N = v.numel()
    L = 2 * N
    M = 2 * N - 1
    S = v.sum()
    scale = float(N) / S
    u = v * scale
    F = torch.fft.rfft(u, n=L)
    c = (2.0 / float(N)) * torch.fft.irfft(F * F, n=L)[:M]
    mx_c = c.max()
    mx = mx_c.item()
    e = torch.exp(beta * (c - mx_c))
    Z = e.sum()
    f_shift = (mx - TARGET) + (torch.log(Z).item() / beta)
    w = e / Z
    Fw = torch.fft.rfft(w, n=L)
    g_u = (4.0 / float(N)) * torch.fft.irfft(Fw * torch.conj(F), n=L)[:N]
    dot_gu = torch.dot(g_u, u) / float(N)
    g_v = scale * (g_u - dot_gu)
    return f_shift, g_v, mx


@torch.no_grad()
def gpu_projected_lbfgs(v_init: torch.Tensor, beta: float, maxiter: int, out_path: str, tr: dict, tag: str, m_hist: int = 40):
    t0 = time.time()
    N = v_init.numel()
    v = torch.clamp(v_init.clone(), min=0.0)
    v *= float(N) / v.sum()

    f, g, mx = lse_fg_shifted(v, beta)
    if mx < tr["mx"]:
        tr["mx"] = mx
        tr["v"] = v.clone()
        np.save(out_path, tr["v"].cpu().numpy())

    s_list, y_list, rho_list = [], [], []
    for it in range(1, maxiter + 1):
        active = (v <= 1e-14) & (g > 0.0)
        pg = torch.where(active, torch.zeros_like(g), g)
        pg_norm = pg.norm().item()
        if pg_norm < 1e-18:
            break

        q = pg.clone()
        alphas = []
        for s_k, y_k, rho_k in zip(reversed(s_list), reversed(y_list), reversed(rho_list)):
            a_k = rho_k * torch.dot(s_k, q).item()
            alphas.append(a_k)
            q = q - a_k * y_k
        if s_list:
            sy = torch.dot(s_list[-1], y_list[-1]).item()
            yy = torch.dot(y_list[-1], y_list[-1]).item()
            H0 = max(1e-12, min(1e12, sy / max(yy, 1e-30)))
        else:
            H0 = min(1.0, 1e-3 / max(pg_norm, 1e-12))
        r = H0 * q
        for s_k, y_k, rho_k, a_k in zip(s_list, y_list, rho_list, reversed(alphas)):
            b_k = rho_k * torch.dot(y_k, r).item()
            r = r + s_k * (a_k - b_k)

        d = torch.where(active, torch.zeros_like(r), -r)
        gd = torch.dot(g, d).item()
        if gd >= 0.0 or not math.isfinite(gd):
            s_list.clear(); y_list.clear(); rho_list.clear()
            d = -pg * min(1.0, 1e-3 / max(pg_norm, 1e-12))
            gd = torch.dot(g, d).item()

        step = 1.0
        accepted = False
        for _ in range(25):
            v_new = torch.clamp(v + step * d, min=0.0)
            S_new = v_new.sum().item()
            if S_new <= 1e-30:
                step *= 0.25
                continue
            v_new *= float(N) / S_new
            f_new, g_new, mx_new = lse_fg_shifted(v_new, beta)
            if mx_new < tr["mx"]:
                tr["mx"] = mx_new
                tr["v"] = v_new.clone()
                np.save(out_path, tr["v"].cpu().numpy())
            s_try = v_new - v
            gs = torch.dot(g, s_try).item()
            if f_new <= f + 1e-4 * min(gs, 0.0):
                accepted = True
                break
            step *= 0.35

        if not accepted:
            s_list.clear(); y_list.clear(); rho_list.clear()
            step = 1e-4 / max(pg_norm, 1e-12)
            v_new = torch.clamp(v - step * pg, min=0.0)
            v_new *= float(N) / v_new.sum()
            f_new, g_new, mx_new = lse_fg_shifted(v_new, beta)
            if mx_new < tr["mx"]:
                tr["mx"] = mx_new
                tr["v"] = v_new.clone()
                np.save(out_path, tr["v"].cpu().numpy())
            if f_new >= f:
                break

        s_k = v_new - v
        y_k = g_new - g
        free = ~((v_new <= 1e-14) & (g_new > 0.0))
        s_f = torch.where(free, s_k, torch.zeros_like(s_k))
        y_f = torch.where(free, y_k, torch.zeros_like(y_k))
        sy = torch.dot(s_f, y_f).item()
        ss = torch.dot(s_f, s_f).item()
        if sy > 1e-30 * max(ss, 1e-30):
            s_list.append(s_f); y_list.append(y_f); rho_list.append(1.0 / sy)
            if len(s_list) > m_hist:
                s_list.pop(0); y_list.pop(0); rho_list.pop(0)
        v, f, g, mx = v_new, f_new, g_new, mx_new

    z6 = int((tr["v"] <= 1e-6).sum().item())
    beat = " *** NEW #1 WORLD RECORD!! ***" if tr["mx"] < TARGET - 1e-13 else ""
    print(
        f"  [{tag} N={N:7d} it={it:4d}] cur={mx:.15f} best={tr['mx']:.15f} "
        f"gain={TARGET-tr['mx']:+.4e} maxv={tr['v'].max().item():.1f} z6={z6:7d} dt={time.time()-t0:.1f}s{beat}",
        flush=True,
    )
    return v


def main():
    device = torch.device("cuda")
    raw = np.fromfile("/kir2026_n262144.i64le", dtype=np.int64).astype(np.float64)
    assert len(raw) == 262144
    v0 = torch.tensor(raw, dtype=torch.float64, device=device)
    v0 *= float(v0.numel()) / v0.sum()
    mx0, _ = eval_c1a(v0)
    print(f"GPU: {torch.cuda.get_device_name(0)} | C_1a MULTI-SCALE CRUSHER | seed [Kir2026] N=262144 C1a={mx0:.15f}", flush=True)

    # Stage 1: N = 524,288 (2x Kir2026) — 2 full rounds!
    print("\n=== STAGE 1: N = 524,288 ===", flush=True)
    v524 = v0.repeat_interleave(2)
    v524 *= float(v524.numel()) / v524.sum()
    tr524 = {"mx": mx0, "v": v524.clone()}
    cur = v524.clone()
    for rnd in range(1, 3):
        for beta, iters in [(2e9, 1000), (1e10, 1500), (5e10, 2000), (3e11, 2500), (2e12, 2500)]:
            cur = gpu_projected_lbfgs(cur, beta, iters, "/c1a_kir_N524288.npy", tr524, f"S524r{rnd} b={beta:.0e}")

    # Stage 2: N = 1,048,576 (4x Kir2026) — 2 full rounds!
    print("\n=== STAGE 2: N = 1,048,576 ===", flush=True)
    v1m = tr524["v"].repeat_interleave(2)
    v1m *= float(v1m.numel()) / v1m.sum()
    tr1m = {"mx": tr524["mx"], "v": v1m.clone()}
    cur = v1m.clone()
    for rnd in range(1, 3):
        for beta, iters in [(2e9, 1000), (1e10, 1500), (5e10, 2000), (3e11, 2500), (2e12, 2500)]:
            cur = gpu_projected_lbfgs(cur, beta, iters, "/c1a_kir_N1048576.npy", tr1m, f"S1Mr{rnd} b={beta:.0e}")

    # Stage 3: N = 2,097,152 (8x Kir2026!) — 1 focused polish round!
    print("\n=== STAGE 3: N = 2,097,152 ===", flush=True)
    v2m = tr1m["v"].repeat_interleave(2)
    v2m *= float(v2m.numel()) / v2m.sum()
    tr2m = {"mx": tr1m["mx"], "v": v2m.clone()}
    cur = v2m.clone()
    for beta, iters in [(1e10, 1000), (5e10, 1500), (3e11, 2000), (2e12, 2000)]:
        cur = gpu_projected_lbfgs(cur, beta, iters, "/c1a_kir_N2097152.npy", tr2m, f"S2M b={beta:.0e}")

    print(f"\n>>> C_1a MULTI-SCALE FINAL: N524={tr524['mx']:.15f} | N1M={tr1m['mx']:.15f} | N2M={tr2m['mx']:.15f} (gain={TARGET-tr2m['mx']:+.4e}) <<<", flush=True)


if __name__ == "__main__":
    main()
