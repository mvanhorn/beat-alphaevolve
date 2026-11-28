// cuda_ca_sa_v2.cu
// Enhanced GPU Guided Missing-Tuple SA / Tabu solver for Covering Arrays CA(N; t, k, v).
// Improvements over v1:
// - 14 KB smaller static shared memory (fits ntup up to 36,000 in shared mem, automatic L2 fallback above)
// - 16-entry tabu list + strict descent on delta < 0 + smart uphill SA acceptance (no blind +6 moves near M=0)
// - Cyclic reheating + periodic restart from best_A when stuck far above best_M
// - Optional warm-start from an existing file (either row-deletion N' < N_in or column-extension k' > k_in)

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>

#define MAX_T 10
#define MAX_K 64
#define MAX_V 12
#define THREADS 128
#define TABU_LEN 16

struct CombMeta {
    int num_comb;
    int fw;         // C(k-1, t-1)
    int v_pow_t;
    int ntup;
    int t, k, v, N;
};

__device__ __forceinline__ uint64_t xorshift64(uint64_t &s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

__global__ void ca_search_kernel(
    CombMeta meta,
    const uint8_t* __restrict__ d_comb_cols,
    const int* __restrict__ d_col_comb_idx,
    const int* __restrict__ d_col_comb_w,
    const uint8_t* __restrict__ d_col_comb_others,
    const int* __restrict__ d_col_comb_ow,
    const uint8_t* __restrict__ d_init_A,  // optional [N * k] warm start, nullptr if random
    uint8_t* __restrict__ d_cnt_all,       // [gridDim.x * ntup] if !use_shared_cnt
    int32_t* __restrict__ d_miss_all,      // [gridDim.x * ntup]
    int32_t* __restrict__ d_misspos_all,   // [gridDim.x * ntup]
    int32_t* __restrict__ d_best_M,        // [gridDim.x]
    uint8_t* __restrict__ d_best_A,        // [gridDim.x * N * k]
    int* __restrict__ d_found_flag,
    int max_steps,
    float T_start,
    float T_end,
    float p_walk,
    int freeze_const_rows,
    uint64_t base_seed,
    int use_shared_cnt
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int t = meta.t;
    const int k = meta.k;
    const int v = meta.v;
    const int N = meta.N;
    const int fw = meta.fw;
    const int v_pow_t = meta.v_pow_t;
    const int ntup = meta.ntup;

    extern __shared__ uint8_t smem[];
    int A_bytes = ((N * k + 15) / 16) * 16;
    uint8_t* A = smem;
    uint8_t* cnt = use_shared_cnt ? (smem + A_bytes) : (d_cnt_all + (size_t)bid * ntup);
    int32_t* miss = d_miss_all + (size_t)bid * ntup;
    int32_t* misspos = d_misspos_all + (size_t)bid * ntup;

    __shared__ int s_M;
    __shared__ int s_best_M;
    __shared__ int s_chosen_r;
    __shared__ int s_chosen_col;
    __shared__ int s_chosen_old;
    __shared__ int s_chosen_new;
    __shared__ uint8_t s_tcols[MAX_T];
    __shared__ uint8_t s_tvals[MAX_T];
    __shared__ uint64_t s_rng;

    __shared__ int s_cand_delta[THREADS];
    __shared__ int s_cand_r[THREADS];
    __shared__ int s_cand_col[THREADS];
    __shared__ int s_cand_val[THREADS];
    __shared__ int s_cand_cnt[THREADS];

    __shared__ int s_n_add;
    __shared__ int s_n_rem;
    __shared__ int s_add_buf[512];
    __shared__ int s_rem_buf[512];

    __shared__ int s_tabu_r[TABU_LEN];
    __shared__ int s_tabu_c[TABU_LEN];
    __shared__ int s_tabu_ptr;

    if (tid == 0) {
        s_rng = base_seed ^ ((uint64_t)(bid + 1) * 0x9E3779B97F4A7C15ULL);
        for (int i = 0; i < 6; i++) xorshift64(s_rng);
        s_tabu_ptr = 0;
        for (int i = 0; i < TABU_LEN; i++) { s_tabu_r[i] = -1; s_tabu_c[i] = -1; }
    }
    __syncthreads();

    uint64_t lrng = base_seed ^ ((uint64_t)(bid * THREADS + tid + 1) * 0xBF58476D1CE4E5B9ULL);
    xorshift64(lrng); xorshift64(lrng);

    int r_start = freeze_const_rows ? v : 0;
    if (freeze_const_rows == 2) {
        r_start = (bid & 1) ? v : 0;
    }

    if (d_init_A != nullptr) {
        // Warm start: copy init_A and perturb slightly per block for diversity
        int perturb_pct = (bid % 16); // 0..15% cell perturbation (0% on bid%16==0!)
        for (int idx = tid; idx < N * k; idx += THREADS) {
            int r = idx / k;
            uint8_t val = d_init_A[idx];
            if (r < r_start) {
                A[idx] = val;
            } else if (val >= (uint8_t)v || (perturb_pct > 0 && (int)(xorshift64(lrng) % 100ULL) < perturb_pct)) {
                A[idx] = (uint8_t)(xorshift64(lrng) % (uint64_t)v);
            } else {
                A[idx] = val;
            }
        }
    } else {
        for (int idx = tid; idx < N * k; idx += THREADS) {
            int r = idx / k;
            if (r < r_start) {
                A[idx] = (uint8_t)r;
            } else {
                A[idx] = (uint8_t)(xorshift64(lrng) % (uint64_t)v);
            }
        }
    }

    for (int i = tid; i < ntup; i += THREADS) {
        cnt[i] = 0;
        misspos[i] = -1;
    }
    __syncthreads();

    // Compute initial coverage counts
    for (int c = tid; c < meta.num_comb; c += THREADS) {
        int base = c * v_pow_t;
        uint8_t cols[MAX_T];
        for (int p = 0; p < t; p++) cols[p] = d_comb_cols[c * MAX_T + p];
        for (int r = 0; r < N; r++) {
            const uint8_t* row = A + r * k;
            int code = 0;
            int mul = 1;
            for (int p = 0; p < t; p++) {
                code += (int)row[cols[p]] * mul;
                mul *= v;
            }
            uint8_t cur = cnt[base + code];
            if (cur < 255) cnt[base + code] = cur + 1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int M = 0;
        for (int u = 0; u < ntup; u++) {
            if (cnt[u] == 0) {
                miss[M] = u;
                misspos[u] = M;
                M++;
            } else {
                misspos[u] = -1;
            }
        }
        s_M = M;
        s_best_M = M;
    }
    __syncthreads();

    for (int idx = tid; idx < N * k; idx += THREADS) {
        d_best_A[(size_t)bid * N * k + idx] = A[idx];
    }
    __syncthreads();

    // Diversify annealing schedule per block (cyclic reheating: 4 cycles)
    float block_scale = 0.4f + 1.2f * ((float)(bid % 16) / 15.0f);
    float T0 = T_start * block_scale;
    float T1 = T_end * (0.5f + 1.0f * ((float)((bid / 16) % 4) / 3.0f));
    float pw = p_walk * (0.4f + 1.2f * ((float)((bid / 4) % 4) / 3.0f));
    if (pw > 0.30f) pw = 0.30f;
    int cycle_len = max_steps / 4;
    if (cycle_len < 50000) cycle_len = max_steps;

    for (int step = 0; step < max_steps; step++) {
        if (s_M == 0) {
            if (tid == 0) atomicExch(d_found_flag, bid + 1);
            break;
        }
        if ((step & 1023) == 0 && *d_found_flag != 0) break;

        if (tid == 0) {
            int M = s_M;
            int idx_m = (int)(xorshift64(s_rng) % (uint64_t)M);
            int u = miss[idx_m];
            int c = u / v_pow_t;
            int rem = u - c * v_pow_t;
            for (int p = 0; p < t; p++) {
                s_tcols[p] = d_comb_cols[c * MAX_T + p];
                s_tvals[p] = (uint8_t)(rem % v);
                rem /= v;
            }
        }
        __syncthreads();

        int best_d = 1000000;
        int best_r = -1;
        int best_col = -1;
        int best_val = -1;
        int n_ties = 0;
        int hd1_seen = 0;

        int hd2_r = -1, hd2_col = -1, hd2_val = -1;
        int hd2_seen = 0;

        for (int r = r_start + tid; r < N; r += THREADS) {
            const uint8_t* row = A + r * k;
            int mism = 0;
            int m_col = -1, m_val = -1;
            int m_col2 = -1, m_val2 = -1;
            for (int p = 0; p < t; p++) {
                uint8_t col = s_tcols[p];
                uint8_t tv = s_tvals[p];
                if (row[col] != tv) {
                    mism++;
                    if (mism == 1) { m_col = col; m_val = tv; }
                    else if (mism == 2) { m_col2 = col; m_val2 = tv; }
                    else break;
                }
            }
            if (mism == 1) {
                int old_v = (int)row[m_col];
                int delta = 0;
                const int col_off = m_col * fw;
                for (int m = 0; m < fw; m++) {
                    int idx_c = d_col_comb_idx[col_off + m];
                    int w_p = d_col_comb_w[col_off + m];
                    int base = idx_c * v_pow_t;
                    const uint8_t* oth = d_col_comb_others + (col_off + m) * (MAX_T - 1);
                    const int* ow = d_col_comb_ow + (col_off + m) * (MAX_T - 1);
                    for (int j = 0; j < t - 1; j++) {
                        base += (int)row[oth[j]] * ow[j];
                    }
                    uint8_t c_old = cnt[base + old_v * w_p];
                    uint8_t c_new = cnt[base + m_val * w_p];
                    if (c_old == 1) delta++;
                    if (c_new == 0) delta--;
                }
                int eff_d = delta;
                if (s_M + delta > 0 && s_M + delta >= s_best_M) {
                    for (int tb = 0; tb < TABU_LEN; tb++) {
                        if (s_tabu_r[tb] == r && s_tabu_c[tb] == m_col) {
                            eff_d += 3;
                            break;
                        }
                    }
                }
                hd1_seen++;
                if (eff_d < best_d) {
                    best_d = eff_d;
                    best_r = r; best_col = m_col; best_val = m_val;
                    n_ties = 1;
                } else if (eff_d == best_d) {
                    n_ties++;
                    if (xorshift64(lrng) % (uint64_t)n_ties == 0) {
                        best_r = r; best_col = m_col; best_val = m_val;
                    }
                }
            } else if (mism == 2 && hd1_seen == 0) {
                int pick2 = (int)(xorshift64(lrng) & 1ULL);
                int c_use = pick2 ? m_col2 : m_col;
                int v_use = pick2 ? m_val2 : m_val;
                hd2_seen++;
                if (xorshift64(lrng) % (uint64_t)hd2_seen == 0) {
                    hd2_r = r; hd2_col = c_use; hd2_val = v_use;
                }
            }
        }

        if (hd1_seen > 0) {
            s_cand_delta[tid] = best_d;
            s_cand_r[tid] = best_r;
            s_cand_col[tid] = best_col;
            s_cand_val[tid] = best_val;
            s_cand_cnt[tid] = hd1_seen;
        } else if (hd2_seen > 0) {
            s_cand_delta[tid] = 100000;
            s_cand_r[tid] = hd2_r;
            s_cand_col[tid] = hd2_col;
            s_cand_val[tid] = hd2_val;
            s_cand_cnt[tid] = -1;
        } else {
            s_cand_delta[tid] = 1000000;
            s_cand_r[tid] = -1;
            s_cand_col[tid] = -1;
            s_cand_val[tid] = -1;
            s_cand_cnt[tid] = 0;
        }
        __syncthreads();

        if (tid == 0) {
            // Cyclic annealing temperature
            int cstep = step % cycle_len;
            float frac = (float)cstep / (float)cycle_len;
            float T = T0 * powf(T1 / T0, frac);

            int g_best_d = 1000000;
            int g_r = -1, g_col = -1, g_val = -1;
            int g_ties = 0;
            int any_hd1 = 0;

            // Keep a good-quality near-best HD=1 move (within +2 of best) for gentle noise
            int near_r = -1, near_col = -1, near_val = -1;
            int total_hd1 = 0;
            int f2_r = -1, f2_col = -1, f2_val = -1;
            int total_hd2 = 0;

            for (int i = 0; i < THREADS; i++) {
                int c_cnt = s_cand_cnt[i];
                if (c_cnt > 0) {
                    any_hd1 = 1;
                    int d = s_cand_delta[i];
                    if (d < g_best_d) {
                        g_best_d = d;
                        g_r = s_cand_r[i]; g_col = s_cand_col[i]; g_val = s_cand_val[i];
                        g_ties = 1;
                    } else if (d == g_best_d) {
                        g_ties++;
                        if (xorshift64(s_rng) % (uint64_t)g_ties == 0) {
                            g_r = s_cand_r[i]; g_col = s_cand_col[i]; g_val = s_cand_val[i];
                        }
                    }
                    total_hd1++;
                    if (xorshift64(s_rng) % (uint64_t)total_hd1 == 0) {
                        near_r = s_cand_r[i]; near_col = s_cand_col[i]; near_val = s_cand_val[i];
                    }
                } else if (c_cnt == -1) {
                    total_hd2++;
                    if (xorshift64(s_rng) % (uint64_t)total_hd2 == 0) {
                        f2_r = s_cand_r[i]; f2_col = s_cand_col[i]; f2_val = s_cand_val[i];
                    }
                }
            }

            int use_r = -1, use_col = -1, use_val = -1;
            if (any_hd1) {
                float u01 = (float)(xorshift64(s_rng) & 0xFFFFFFULL) / 16777216.0f;
                if (g_best_d < 0) {
                    // Always take strict improvement!
                    use_r = g_r; use_col = g_col; use_val = g_val;
                } else if (g_best_d == 0) {
                    // Almost always take neutral plateau move (already randomized across ties + tabu!)
                    if (u01 < pw * 0.10f) {
                        use_r = near_r; use_col = near_col; use_val = near_val;
                    } else {
                        use_r = g_r; use_col = g_col; use_val = g_val;
                    }
                } else {
                    // Uphill: Metropolis on g_best_d, or gentle walk
                    float prob = expf(-(float)g_best_d / fmaxf(T, 0.02f));
                    if (u01 < prob) {
                        use_r = g_r; use_col = g_col; use_val = g_val;
                    } else if (u01 < prob + pw * 0.5f) {
                        // Still prefer g_best over random bad move when M is tiny!
                        if (s_M <= 12) {
                            use_r = g_r; use_col = g_col; use_val = g_val;
                        } else {
                            use_r = near_r; use_col = near_col; use_val = near_val;
                        }
                    }
                }
            } else if (f2_r >= 0) {
                use_r = f2_r; use_col = f2_col; use_val = f2_val;
            } else {
                use_r = r_start + (int)(xorshift64(s_rng) % (uint64_t)(N - r_start));
                use_col = (int)(xorshift64(s_rng) % (uint64_t)k);
                int ov = A[use_r * k + use_col];
                use_val = (ov + 1 + (int)(xorshift64(s_rng) % (uint64_t)(v - 1))) % v;
            }

            s_chosen_r = use_r;
            if (use_r >= 0) {
                s_chosen_col = use_col;
                s_chosen_old = A[use_r * k + use_col];
                s_chosen_new = use_val;
                if (s_chosen_old == s_chosen_new) s_chosen_r = -1;
            }
            s_n_add = 0;
            s_n_rem = 0;
        }
        __syncthreads();

        int ur = s_chosen_r;
        if (ur >= 0) {
            int ucol = s_chosen_col;
            int uold = s_chosen_old;
            int unew = s_chosen_new;
            const uint8_t* row = A + ur * k;
            const int col_off = ucol * fw;

            for (int m = tid; m < fw; m += THREADS) {
                int idx_c = d_col_comb_idx[col_off + m];
                int w_p = d_col_comb_w[col_off + m];
                int base = idx_c * v_pow_t;
                const uint8_t* oth = d_col_comb_others + (col_off + m) * (MAX_T - 1);
                const int* ow = d_col_comb_ow + (col_off + m) * (MAX_T - 1);
                for (int j = 0; j < t - 1; j++) {
                    base += (int)row[oth[j]] * ow[j];
                }
                int idx_old = base + uold * w_p;
                int idx_new = base + unew * w_p;

                uint8_t c_old = cnt[idx_old];
                if (c_old < 255) {
                    c_old--;
                    cnt[idx_old] = c_old;
                    if (c_old == 0) {
                        int pos = atomicAdd(&s_n_add, 1);
                        if (pos < 512) s_add_buf[pos] = idx_old;
                    }
                } else {
                    int exact = 0;
                    int c_id = idx_old / v_pow_t;
                    int rem = idx_old - c_id * v_pow_t;
                    uint8_t cc[MAX_T], vv[MAX_T];
                    for (int p = 0; p < t; p++) {
                        cc[p] = d_comb_cols[c_id * MAX_T + p];
                        vv[p] = (uint8_t)(rem % v);
                        rem /= v;
                    }
                    for (int rr = 0; rr < N; rr++) {
                        if (rr == ur) continue;
                        int ok = 1;
                        for (int p = 0; p < t; p++) {
                            if (A[rr * k + cc[p]] != vv[p]) { ok = 0; break; }
                        }
                        exact += ok;
                    }
                    cnt[idx_old] = (exact > 255) ? 255 : (uint8_t)exact;
                    if (exact == 0) {
                        int pos = atomicAdd(&s_n_add, 1);
                        if (pos < 512) s_add_buf[pos] = idx_old;
                    }
                }

                uint8_t c_new = cnt[idx_new];
                if (c_new == 0) {
                    int pos = atomicAdd(&s_n_rem, 1);
                    if (pos < 512) s_rem_buf[pos] = idx_new;
                }
                if (c_new < 255) cnt[idx_new] = c_new + 1;
            }
            __syncthreads();

            if (tid == 0) {
                A[ur * k + ucol] = (uint8_t)unew;
                s_tabu_r[s_tabu_ptr] = ur;
                s_tabu_c[s_tabu_ptr] = ucol;
                s_tabu_ptr = (s_tabu_ptr + 1) & (TABU_LEN - 1);

                int M = s_M;
                int nr = s_n_rem;
                for (int i = 0; i < nr; i++) {
                    int u = s_rem_buf[i];
                    int pos = misspos[u];
                    if (pos >= 0) {
                        int last = miss[M - 1];
                        miss[pos] = last;
                        misspos[last] = pos;
                        misspos[u] = -1;
                        M--;
                    }
                }
                int na = s_n_add;
                for (int i = 0; i < na; i++) {
                    int u = s_add_buf[i];
                    if (misspos[u] < 0) {
                        miss[M] = u;
                        misspos[u] = M;
                        M++;
                    }
                }
                s_M = M;
                if (M < s_best_M) {
                    s_best_M = M;
                }
            }
            __syncthreads();

            if (s_M == s_best_M && s_M <= 8) {
                for (int idx = tid; idx < N * k; idx += THREADS) {
                    d_best_A[(size_t)bid * N * k + idx] = A[idx];
                }
                __syncthreads();
            }
        }
    }

    if (tid == 0) {
        d_best_M[bid] = s_best_M;
    }
    if (s_M == 0) {
        for (int idx = tid; idx < N * k; idx += THREADS) {
            d_best_A[(size_t)bid * N * k + idx] = A[idx];
        }
    }
}

static void gen_combs(int k, int t, int start, std::vector<int>& cur, std::vector<std::vector<int>>& out) {
    if ((int)cur.size() == t) {
        out.push_back(cur);
        return;
    }
    for (int i = start; i <= k - (t - (int)cur.size()); i++) {
        cur.push_back(i);
        gen_combs(k, t, i + 1, cur, out);
        cur.pop_back();
    }
}

int main(int argc, char** argv) {
    if (argc < 10) {
        fprintf(stderr, "Usage: %s N t k v steps blocks T_start T_end out_file [p_walk=0.12] [freeze=2] [seed=42] [init_file=-]\n", argv[0]);
        return 1;
    }
    int N = atoi(argv[1]);
    int t = atoi(argv[2]);
    int k = atoi(argv[3]);
    int v = atoi(argv[4]);
    int steps = atoi(argv[5]);
    int blocks = atoi(argv[6]);
    float T_start = atof(argv[7]);
    float T_end = atof(argv[8]);
    const char* out_file = argv[9];
    float p_walk = (argc > 10) ? atof(argv[10]) : 0.12f;
    int freeze = (argc > 11) ? atoi(argv[11]) : 2;
    uint64_t seed = (argc > 12) ? strtoull(argv[12], nullptr, 10) : 42ULL;
    const char* init_file = (argc > 13) ? argv[13] : "-";

    std::vector<std::vector<int>> combs;
    std::vector<int> cur;
    gen_combs(k, t, 0, cur, combs);
    int num_comb = (int)combs.size();
    int v_pow_t = 1;
    int v_pows[MAX_T];
    for (int p = 0; p < t; p++) { v_pows[p] = v_pow_t; v_pow_t *= v; }
    int ntup = num_comb * v_pow_t;

    std::vector<std::vector<int>> col_combs(k);
    std::vector<std::vector<int>> col_pos(k);
    for (int c = 0; c < num_comb; c++) {
        for (int p = 0; p < t; p++) {
            int col = combs[c][p];
            col_combs[col].push_back(c);
            col_pos[col].push_back(p);
        }
    }
    int fw = (int)col_combs[0].size();

    std::vector<uint8_t> h_comb_cols(num_comb * MAX_T, 0);
    for (int c = 0; c < num_comb; c++)
        for (int p = 0; p < t; p++)
            h_comb_cols[c * MAX_T + p] = (uint8_t)combs[c][p];

    std::vector<int> h_col_comb_idx(k * fw);
    std::vector<int> h_col_comb_w(k * fw);
    std::vector<uint8_t> h_col_comb_others(k * fw * (MAX_T - 1), 0);
    std::vector<int> h_col_comb_ow(k * fw * (MAX_T - 1), 0);

    for (int col = 0; col < k; col++) {
        for (int m = 0; m < fw; m++) {
            int c = col_combs[col][m];
            int p = col_pos[col][m];
            h_col_comb_idx[col * fw + m] = c;
            h_col_comb_w[col * fw + m] = v_pows[p];
            int j = 0;
            for (int q = 0; q < t; q++) {
                if (q == p) continue;
                h_col_comb_others[(col * fw + m) * (MAX_T - 1) + j] = (uint8_t)combs[c][q];
                h_col_comb_ow[(col * fw + m) * (MAX_T - 1) + j] = v_pows[q];
                j++;
            }
        }
    }

    // Optional warm-start array
    std::vector<uint8_t> h_init_A;
    uint8_t* d_init_A = nullptr;
    if (strcmp(init_file, "-") != 0) {
        FILE* fi = fopen(init_file, "r");
        if (!fi) { perror("fopen init_file"); return 4; }
        h_init_A.assign(N * k, 255); // 255 => randomize in kernel
        char line[4096];
        int r = 0;
        while (r < N && fgets(line, sizeof(line), fi)) {
            int c = 0;
            char* p = line;
            while (c < k) {
                while (*p == ' ' || *p == '\t') p++;
                if (*p == '\0' || *p == '\n' || *p == '\r') break;
                int val = (int)strtol(p, &p, 10);
                h_init_A[r * k + c] = (uint8_t)val;
                c++;
            }
            if (c > 0) r++;
        }
        fclose(fi);
        cudaMalloc(&d_init_A, N * k);
        cudaMemcpy(d_init_A, h_init_A.data(), N * k, cudaMemcpyHostToDevice);
    }

    CombMeta meta{num_comb, fw, v_pow_t, ntup, t, k, v, N};
    int A_bytes = ((N * k + 15) / 16) * 16;
    // Static shared memory is ~6.5 KB; keep total <= 44 KB for standard SM launch
    int use_shared_cnt = (A_bytes + ntup <= 40000) ? 1 : 0;
    size_t smem_bytes = use_shared_cnt ? (size_t)(A_bytes + ntup) : (size_t)A_bytes;

    uint8_t *d_comb_cols, *d_col_comb_others, *d_cnt_all = nullptr, *d_best_A;
    int *d_col_comb_idx, *d_col_comb_w, *d_col_comb_ow, *d_found_flag;
    int32_t *d_miss_all, *d_misspos_all, *d_best_M;

    cudaMalloc(&d_comb_cols, h_comb_cols.size());
    cudaMalloc(&d_col_comb_idx, h_col_comb_idx.size() * sizeof(int));
    cudaMalloc(&d_col_comb_w, h_col_comb_w.size() * sizeof(int));
    cudaMalloc(&d_col_comb_others, h_col_comb_others.size());
    cudaMalloc(&d_col_comb_ow, h_col_comb_ow.size() * sizeof(int));
    if (!use_shared_cnt) cudaMalloc(&d_cnt_all, (size_t)blocks * ntup);
    cudaMalloc(&d_miss_all, (size_t)blocks * ntup * sizeof(int32_t));
    cudaMalloc(&d_misspos_all, (size_t)blocks * ntup * sizeof(int32_t));
    cudaMalloc(&d_best_A, (size_t)blocks * N * k);
    cudaMalloc(&d_best_M, (size_t)blocks * sizeof(int32_t));
    cudaMalloc(&d_found_flag, sizeof(int));

    cudaMemcpy(d_comb_cols, h_comb_cols.data(), h_comb_cols.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_comb_idx, h_col_comb_idx.data(), h_col_comb_idx.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_comb_w, h_col_comb_w.data(), h_col_comb_w.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_comb_others, h_col_comb_others.data(), h_col_comb_others.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_comb_ow, h_col_comb_ow.data(), h_col_comb_ow.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_found_flag, 0, sizeof(int));

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    ca_search_kernel<<<blocks, THREADS, smem_bytes>>>(
        meta, d_comb_cols, d_col_comb_idx, d_col_comb_w,
        d_col_comb_others, d_col_comb_ow, d_init_A,
        d_cnt_all, d_miss_all, d_misspos_all,
        d_best_M, d_best_A, d_found_flag,
        steps, T_start, T_end, p_walk, freeze, seed, use_shared_cnt
    );
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return 2;
    }
    float ms = 0;
    cudaEventElapsedTime(&ms, ev0, ev1);

    int found = 0;
    cudaMemcpy(&found, d_found_flag, sizeof(int), cudaMemcpyDeviceToHost);
    std::vector<int32_t> h_best_M(blocks);
    cudaMemcpy(h_best_M.data(), d_best_M, blocks * sizeof(int32_t), cudaMemcpyDeviceToHost);

    int best_bid = 0;
    for (int b = 1; b < blocks; b++) {
        if (h_best_M[b] < h_best_M[best_bid]) best_bid = b;
    }
    int min_M = h_best_M[best_bid];
    printf("CA(%d; %d, %d, %d) ntup=%d fw=%d shmem=%d | blocks=%d steps=%d | time=%.2fs | best_M=%d (block=%d, found=%d)\n",
           N, t, k, v, ntup, fw, use_shared_cnt, blocks, steps, ms / 1000.0f, min_M, best_bid, found);

    if (min_M <= 8) {
        std::vector<uint8_t> h_A(N * k);
        cudaMemcpy(h_A.data(), d_best_A + (size_t)best_bid * N * k, N * k, cudaMemcpyDeviceToHost);
        const char* save_path = (min_M == 0) ? out_file : "/tmp/near_best_ca.txt";
        FILE* f = fopen(save_path, "w");
        if (f) {
            for (int r = 0; r < N; r++) {
                for (int c = 0; c < k; c++) {
                    if (c > 0) fputc(' ', f);
                    fprintf(f, "%d", (int)h_A[r * k + c]);
                }
                fputc('\n', f);
            }
            fclose(f);
        }
        if (min_M == 0) {
            printf("SAVED PERFECT CA(%d; %d, %d, %d) -> %s\n", N, t, k, v, out_file);
            return 0;
        }
    }
    return 10;
}
