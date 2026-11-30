// cuda_ca_group.cu
// High-throughput GPU Arbitrary-Group-Action Guided Missing-Tuple SA/Tabu solver
// for Covering Arrays CA(N; t, k, v) invariant under any finite subgroup G <= S_v.
//
// Supports: Z_v, D_v, S_v, AGL(1,q), AGL(1,q-1)+inf, PGL(2,q), PSL(2,q), and
// mixed-stabilizer orbits (frozen constant rows, 2-symbol half-orbits, full orbits).
// Any t-tuple in {0..v-1}^t (v^t <= 4096) maps via an L1 shared-memory lookup table
// s_canon[v^t] to its G-orbit ID in [0..R-1] (R <= 256).

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <set>
#include <algorithm>

#define MAX_T 8
#define MAX_K 32
#define MAX_V 12
#define MAX_H 256
#define MAX_VT 4096
#define MAX_R 256
#define THREADS 128
#define TABU_LEN 16

struct GroupMeta {
    int num_comb;
    int fw;       // C(k-1, t-1)
    int R;        // number of G-orbits on v^t tuples
    int vt;       // v^t
    int ntup;     // num_comb * R
    int t, k, v, H;
    int v_pow[MAX_T];
};

__device__ __forceinline__ uint64_t xorshift64(uint64_t &s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

__device__ __forceinline__ int extract_code(const uint8_t* row, const uint8_t* cols, const int* v_pow, int t) {
    int code = 0;
    #pragma unroll
    for (int p = 0; p < MAX_T; ++p) {
        if (p < t) code += (int)row[cols[p]] * v_pow[p];
    }
    return code;
}

__global__ void group_ca_kernel(
    GroupMeta meta,
    const uint8_t* __restrict__ d_canon,       // [vt] -> orbit id in [0..R-1]
    const uint8_t* __restrict__ d_orb_rep,     // [R * MAX_T] representative tuple per orbit
    const uint8_t* __restrict__ d_row_cap,     // [H]: 0 = frozen to init_row, >=2 = free in [0..cap-1]
    const uint8_t* __restrict__ d_init_rows,   // [H * MAX_K]
    const uint8_t* __restrict__ d_comb_cols,   // [num_comb * MAX_T]
    const int* __restrict__ d_col_comb_idx,    // [k * fw]
    uint8_t* __restrict__ d_cnt_all,           // [gridDim.x * ntup] if !use_shared
    int32_t* __restrict__ d_miss_all,          // [gridDim.x * ntup]
    int32_t* __restrict__ d_misspos_all,       // [gridDim.x * ntup]
    int32_t* __restrict__ d_best_M,            // [gridDim.x]
    uint8_t* __restrict__ d_best_rows,         // [gridDim.x * H * MAX_K]
    int* __restrict__ d_found_flag,
    int max_steps,
    float T_start,
    float T_end,
    float p_walk,
    uint64_t base_seed,
    int use_shared_cnt
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int t = meta.t;
    const int k = meta.k;
    const int H = meta.H;
    const int R = meta.R;
    const int vt = meta.vt;
    const int ntup = meta.ntup;
    const int fw = meta.fw;

    extern __shared__ uint8_t smem[];
    uint8_t* s_cnt = use_shared_cnt ? smem : (d_cnt_all + (size_t)bid * ntup);
    int32_t* g_miss = d_miss_all + (size_t)bid * ntup;
    int32_t* g_misspos = d_misspos_all + (size_t)bid * ntup;

    __shared__ uint8_t s_canon[MAX_VT];
    __shared__ uint8_t s_rows[MAX_H * MAX_K];
    __shared__ uint8_t s_row_cap[MAX_H];
    __shared__ int s_free_rows[MAX_H];
    __shared__ int s_n_free;
    __shared__ int s_M;
    __shared__ int s_best_M;
    __shared__ int s_cand_r[THREADS];
    __shared__ int s_cand_c[THREADS];
    __shared__ int s_cand_v[THREADS];
    __shared__ int s_cand_d[THREADS];
    __shared__ uint8_t s_sel_cols[MAX_T];
    __shared__ uint8_t s_sel_rep[MAX_T];
    __shared__ int s_sel_orb;
    __shared__ int s_pick_r, s_pick_c, s_pick_v;
    __shared__ uint64_t s_rng;
    __shared__ int s_tabu[TABU_LEN];
    __shared__ int s_tabu_ptr;
    __shared__ int s_done;
    __shared__ int s_n_add, s_n_rem;
    __shared__ int s_add_buf[512];
    __shared__ int s_rem_buf[512];
    __shared__ uint8_t s_old_row[MAX_K];

    for (int i = tid; i < vt; i += THREADS) s_canon[i] = d_canon[i];
    if (tid == 0) {
        uint64_t seed = base_seed ^ ((uint64_t)(bid + 1) * 0x9e3779b97f4a7c15ULL);
        seed ^= seed >> 30; seed *= 0xbf58476d1ce4e5b9ULL;
        seed ^= seed >> 27; seed *= 0x94d049bb133111ebULL;
        seed ^= seed >> 31;
        s_rng = seed ? seed : 1ULL;
        s_tabu_ptr = 0;
        for (int i = 0; i < TABU_LEN; ++i) s_tabu[i] = -1;
        s_done = 0;
        int nf = 0;
        for (int r = 0; r < H; ++r) {
            uint8_t cap = d_row_cap[r];
            s_row_cap[r] = cap;
            if (cap == 0) {
                for (int c = 0; c < k; ++c) s_rows[r * MAX_K + c] = d_init_rows[r * MAX_K + c];
            } else {
                s_free_rows[nf++] = r;
                for (int c = 0; c < k; ++c) {
                    s_rows[r * MAX_K + c] = (uint8_t)(xorshift64(s_rng) % (uint64_t)cap);
                }
            }
        }
        s_n_free = nf;
    }
    __syncthreads();

    for (int i = tid; i < ntup; i += THREADS) {
        s_cnt[i] = 0;
        g_misspos[i] = -1;
    }
    __syncthreads();

    for (int c_idx = tid; c_idx < meta.num_comb; c_idx += THREADS) {
        const uint8_t* cols = d_comb_cols + c_idx * MAX_T;
        int base = c_idx * R;
        for (int r = 0; r < H; ++r) {
            int orb = s_canon[extract_code(&s_rows[r * MAX_K], cols, meta.v_pow, t)];
            uint8_t prev = s_cnt[base + orb];
            if (prev < 255) s_cnt[base + orb] = prev + 1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int m = 0;
        for (int i = 0; i < ntup; ++i) {
            if (s_cnt[i] == 0) {
                g_miss[m] = i;
                g_misspos[i] = m;
                m++;
            }
        }
        s_M = m;
        s_best_M = m;
        uint8_t* out_best = d_best_rows + (size_t)bid * H * MAX_K;
        for (int r = 0; r < H; ++r)
            for (int c = 0; c < k; ++c)
                out_best[r * MAX_K + c] = s_rows[r * MAX_K + c];
        if (m == 0) {
            s_done = 1;
            atomicExch(d_found_flag, 1);
        }
    }
    __syncthreads();

    const int cycle_len = 250000;
    const float log_ratio = logf(T_end / T_start);
    const int n_free = s_n_free;

    for (int step = 0; step < max_steps; ++step) {
        if ((step & 2047) == 0) {
            if (tid == 0 && (*d_found_flag != 0)) s_done = 1;
            __syncthreads();
            if (s_done) break;
        }

        // Step 1: pick a random uncovered (comb, orbit)
        if (tid == 0) {
            int mi = (int)(xorshift64(s_rng) % (uint64_t)s_M);
            int tidx = g_miss[mi];
            int c_idx = tidx / R;
            int orb = tidx - c_idx * R;
            s_sel_orb = orb;
            const uint8_t* cols = d_comb_cols + c_idx * MAX_T;
            const uint8_t* rep = d_orb_rep + orb * MAX_T;
            for (int p = 0; p < t; ++p) {
                s_sel_cols[p] = cols[p];
                s_sel_rep[p] = rep[p];
            }
        }
        __syncthreads();

        // Step 2: Parallel scan over all (free_row, pos in 0..t-1) pairs!
        // With n_free * t tasks across 128 threads, even tiny H (H=4..20) gets great parallelism!
        int my_r = -1, my_c = -1, my_v = -1, my_d = 1000000;
        const int target_orb = s_sel_orb;
        const int total_pairs = n_free * t;

        for (int idx = tid; idx < total_pairs; idx += THREADS) {
            int fi = idx / t;
            int p = idx - fi * t;
            int r = s_free_rows[fi];
            int cap = s_row_cap[r];
            const uint8_t* row = &s_rows[r * MAX_K];
            int base_code = extract_code(row, s_sel_cols, meta.v_pow, t);
            int col = s_sel_cols[p];
            int ov = row[col];
            int vp = meta.v_pow[p];
            int base_no_p = base_code - ov * vp;

            int matched = 0;
            for (int nv = 0; nv < cap; ++nv) {
                if (nv == ov) continue;
                int nc_sel = base_no_p + nv * vp;
                if ((int)s_canon[nc_sel] == target_orb) {
                    matched = 1;
                    uint8_t tmp_row[MAX_K];
                    for (int j = 0; j < k; ++j) tmp_row[j] = row[j];
                    tmp_row[col] = (uint8_t)nv;

                    int delta = 0;
                    const int* my_combs = d_col_comb_idx + col * fw;
                    for (int m = 0; m < fw; ++m) {
                        int ci = my_combs[m];
                        const uint8_t* cols = d_comb_cols + ci * MAX_T;
                        int o_orb = s_canon[extract_code(row, cols, meta.v_pow, t)];
                        int n_orb = s_canon[extract_code(tmp_row, cols, meta.v_pow, t)];
                        if (o_orb != n_orb) {
                            int base = ci * R;
                            if (s_cnt[base + o_orb] == 1) delta++;
                            if (s_cnt[base + n_orb] == 0) delta--;
                        }
                    }
                    if (delta < my_d) {
                        my_r = r; my_c = col; my_v = nv; my_d = delta;
                    }
                    break;
                }
            }

            // Fallback move (distance >= 2) if no 1-flip covers target_orb yet
            if (!matched && my_d > 500 && ((fi + p + step) & 3) == 0) {
                int nv = s_sel_rep[p];
                if (nv < cap && nv != ov) {
                    uint8_t tmp_row[MAX_K];
                    for (int j = 0; j < k; ++j) tmp_row[j] = row[j];
                    tmp_row[col] = (uint8_t)nv;
                    int delta = 0;
                    const int* my_combs = d_col_comb_idx + col * fw;
                    for (int m = 0; m < fw; ++m) {
                        int ci = my_combs[m];
                        const uint8_t* cols = d_comb_cols + ci * MAX_T;
                        int o_orb = s_canon[extract_code(row, cols, meta.v_pow, t)];
                        int n_orb = s_canon[extract_code(tmp_row, cols, meta.v_pow, t)];
                        if (o_orb != n_orb) {
                            int base = ci * R;
                            if (s_cnt[base + o_orb] == 1) delta++;
                            if (s_cnt[base + n_orb] == 0) delta--;
                        }
                    }
                    int score = delta + 1000;
                    if (score < my_d) {
                        my_r = r; my_c = col; my_v = nv; my_d = score;
                    }
                }
            }
        }

        s_cand_r[tid] = my_r;
        s_cand_c[tid] = my_c;
        s_cand_v[tid] = my_v;
        s_cand_d[tid] = my_d;
        __syncthreads();

        // Step 3: Lane 0 picks move with tabu + SA + walk
        if (tid == 0) {
            float cyc = (float)(step % cycle_len) / (float)cycle_len;
            float T = T_start * expf(log_ratio * cyc);
            int best_idx = -1, best_d = 1000000;
            int valid_cnt = 0;
            int valid_idxs[THREADS];

            for (int i = 0; i < THREADS; ++i) {
                if (s_cand_r[i] < 0) continue;
                int d = s_cand_d[i];
                int real_d = (d >= 500) ? (d - 1000) : d;
                int move_key = (s_cand_r[i] << 10) | (s_cand_c[i] << 4) | s_cand_v[i];
                bool is_tabu = false;
                for (int j = 0; j < TABU_LEN; ++j) {
                    if (s_tabu[j] == move_key) { is_tabu = true; break; }
                }
                if (is_tabu && (s_M + real_d >= s_best_M)) continue;
                valid_idxs[valid_cnt++] = i;
                if (d < best_d || (d == best_d && (xorshift64(s_rng) & 1))) {
                    best_d = d;
                    best_idx = i;
                }
            }

            s_pick_r = -1;
            if (best_idx >= 0) {
                int real_d = (best_d >= 500) ? (best_d - 1000) : best_d;
                float u = (float)(xorshift64(s_rng) >> 40) * (1.0f / 16777216.0f);
                if (u < p_walk && valid_cnt > 1) {
                    int ri = valid_idxs[xorshift64(s_rng) % (uint64_t)valid_cnt];
                    int rd = s_cand_d[ri];
                    int r_real = (rd >= 500) ? (rd - 1000) : rd;
                    if (r_real <= 4) {
                        s_pick_r = s_cand_r[ri]; s_pick_c = s_cand_c[ri]; s_pick_v = s_cand_v[ri];
                    }
                }
                if (s_pick_r < 0) {
                    bool accept = (real_d <= 0) || (u < expf(-(float)real_d / T));
                    if (accept) {
                        s_pick_r = s_cand_r[best_idx]; s_pick_c = s_cand_c[best_idx]; s_pick_v = s_cand_v[best_idx];
                    }
                }
            } else if (n_free > 0) {
                int r = s_free_rows[xorshift64(s_rng) % (uint64_t)n_free];
                int cap = s_row_cap[r];
                int c = s_sel_cols[xorshift64(s_rng) % (uint64_t)t];
                int ov = s_rows[r * MAX_K + c];
                int nv = (ov + 1 + (int)(xorshift64(s_rng) % (uint64_t)(cap - 1))) % cap;
                s_pick_r = r; s_pick_c = c; s_pick_v = nv;
            }

            s_n_add = 0;
            s_n_rem = 0;
            if (s_pick_r >= 0) {
                int r = s_pick_r, col = s_pick_c, nv = s_pick_v;
                int ov = s_rows[r * MAX_K + col];
                if (ov == nv) {
                    s_pick_r = -1;
                } else {
                    for (int j = 0; j < k; ++j) s_old_row[j] = s_rows[r * MAX_K + j];
                    s_rows[r * MAX_K + col] = (uint8_t)nv;
                    s_tabu[s_tabu_ptr] = (r << 10) | (col << 4) | ov;
                    s_tabu_ptr = (s_tabu_ptr + 1) & (TABU_LEN - 1);
                }
            }
        }
        __syncthreads();

        // Step 4: Parallel count update over fw affected subsets
        if (s_pick_r >= 0) {
            int r = s_pick_r, col = s_pick_c;
            const uint8_t* new_row = &s_rows[r * MAX_K];
            const int* my_combs = d_col_comb_idx + col * fw;
            for (int m = tid; m < fw; m += THREADS) {
                int ci = my_combs[m];
                const uint8_t* cols = d_comb_cols + ci * MAX_T;
                int o_orb = s_canon[extract_code(s_old_row, cols, meta.v_pow, t)];
                int n_orb = s_canon[extract_code(new_row, cols, meta.v_pow, t)];
                if (o_orb != n_orb) {
                    int base = ci * R;
                    int oidx = base + o_orb;
                    int nidx = base + n_orb;
                    uint8_t co = s_cnt[oidx];
                    if (co > 0) {
                        co--;
                        s_cnt[oidx] = co;
                        if (co == 0) {
                            int pos = atomicAdd(&s_n_add, 1);
                            if (pos < 512) s_add_buf[pos] = oidx;
                        }
                    }
                    uint8_t cn = s_cnt[nidx];
                    if (cn == 0) {
                        int pos = atomicAdd(&s_n_rem, 1);
                        if (pos < 512) s_rem_buf[pos] = nidx;
                    }
                    if (cn < 255) s_cnt[nidx] = cn + 1;
                }
            }
            __syncthreads();

            if (tid == 0) {
                int M = s_M;
                int nr = min(s_n_rem, 512);
                for (int i = 0; i < nr; ++i) {
                    int u = s_rem_buf[i];
                    int pos = g_misspos[u];
                    if (pos >= 0) {
                        int last = g_miss[M - 1];
                        g_miss[pos] = last;
                        g_misspos[last] = pos;
                        g_misspos[u] = -1;
                        M--;
                    }
                }
                int na = min(s_n_add, 512);
                for (int i = 0; i < na; ++i) {
                    int u = s_add_buf[i];
                    if (g_misspos[u] < 0) {
                        g_miss[M] = u;
                        g_misspos[u] = M;
                        M++;
                    }
                }
                s_M = M;
                if (M < s_best_M) {
                    s_best_M = M;
                    uint8_t* out_best = d_best_rows + (size_t)bid * H * MAX_K;
                    for (int rr = 0; rr < H; ++rr)
                        for (int cc = 0; cc < k; ++cc)
                            out_best[rr * MAX_K + cc] = s_rows[rr * MAX_K + cc];
                    if (M == 0) {
                        s_done = 1;
                        atomicExch(d_found_flag, 1);
                    }
                }
            }
        }
        __syncthreads();
        if (s_done) break;
    }

    if (tid == 0) d_best_M[bid] = s_best_M;
}

static void gen_combs(int k, int t, int start, std::vector<uint8_t>& cur, std::vector<std::vector<uint8_t>>& out) {
    if ((int)cur.size() == t) { out.push_back(cur); return; }
    for (int i = start; i <= k - (t - (int)cur.size()); ++i) {
        cur.push_back((uint8_t)i);
        gen_combs(k, t, i + 1, cur, out);
        cur.pop_back();
    }
}

int main(int argc, char** argv) {
    if (argc < 8) {
        fprintf(stderr, "Usage: %s config.bin steps blocks T0 T1 out_file [p_walk=0.08] [seed=42]\n", argv[0]);
        return 1;
    }
    const char* cfg_path = argv[1];
    int steps = atoi(argv[2]);
    int blocks = atoi(argv[3]);
    float T0 = atof(argv[4]);
    float T1 = atof(argv[5]);
    const char* out_file = argv[6];
    float p_walk = (argc > 7) ? atof(argv[7]) : 0.08f;
    uint64_t seed = (argc > 8) ? strtoull(argv[8], nullptr, 10) : 42ULL;

    FILE* cf = fopen(cfg_path, "rb");
    if (!cf) { perror("fopen config.bin"); return 1; }
    int32_t hdr[6];
    if (fread(hdr, sizeof(int32_t), 6, cf) != 6) { fprintf(stderr, "Bad header\n"); fclose(cf); return 1; }
    int t = hdr[0], k = hdr[1], v = hdr[2], R = hdr[3], H = hdr[4], n_perms = hdr[5];
    if (t < 2 || t > MAX_T || k < t || k > MAX_K || v < 2 || v > MAX_V || R < 1 || R > MAX_R || H < 1 || H > MAX_H || n_perms < 1 || n_perms > 5040) {
        fprintf(stderr, "Header out of range: t=%d k=%d v=%d R=%d H=%d n_perms=%d\n", t, k, v, R, H, n_perms);
        fclose(cf);
        return 1;
    }
    int vt = 1;
    int v_pow[MAX_T] = {0};
    for (int p = 0; p < t; ++p) { v_pow[p] = vt; vt *= v; }
    if (vt > MAX_VT) { fprintf(stderr, "v^t=%d > %d\n", vt, MAX_VT); fclose(cf); return 1; }

    std::vector<uint8_t> h_canon(vt), h_orb_rep(R * MAX_T, 0), h_row_cap(H), h_init_rows(H * MAX_K, 0), h_perms((size_t)n_perms * v);
    if (fread(h_canon.data(), 1, vt, cf) != (size_t)vt) { fprintf(stderr, "Bad canon\n"); fclose(cf); return 1; }
    for (int r = 0; r < R; ++r) {
        if (fread(&h_orb_rep[r * MAX_T], 1, t, cf) != (size_t)t) { fprintf(stderr, "Bad orb_rep\n"); fclose(cf); return 1; }
    }
    if (fread(h_row_cap.data(), 1, H, cf) != (size_t)H) { fprintf(stderr, "Bad row_cap\n"); fclose(cf); return 1; }
    for (int r = 0; r < H; ++r) {
        if (fread(&h_init_rows[r * MAX_K], 1, k, cf) != (size_t)k) { fprintf(stderr, "Bad init_rows\n"); fclose(cf); return 1; }
    }
    if (fread(h_perms.data(), 1, (size_t)n_perms * v, cf) != (size_t)n_perms * v) { fprintf(stderr, "Bad perms\n"); fclose(cf); return 1; }
    fclose(cf);

    std::vector<uint8_t> cur;
    std::vector<std::vector<uint8_t>> combs;
    gen_combs(k, t, 0, cur, combs);
    int num_comb = (int)combs.size();
    int ntup = num_comb * R;

    std::vector<std::vector<int>> col_combs(k);
    std::vector<uint8_t> h_comb_cols(num_comb * MAX_T, 0);
    for (int ci = 0; ci < num_comb; ++ci) {
        for (int p = 0; p < t; ++p) {
            h_comb_cols[ci * MAX_T + p] = combs[ci][p];
            col_combs[combs[ci][p]].push_back(ci);
        }
    }
    int fw = (int)col_combs[0].size();
    if (fw > 512) { fprintf(stderr, "fw=%d > 512\n", fw); return 1; }
    std::vector<int> h_col_comb_idx(k * fw);
    for (int c = 0; c < k; ++c)
        for (int m = 0; m < fw; ++m)
            h_col_comb_idx[c * fw + m] = col_combs[c][m];

    GroupMeta meta;
    meta.num_comb = num_comb; meta.fw = fw; meta.R = R; meta.vt = vt;
    meta.ntup = ntup; meta.t = t; meta.k = k; meta.v = v; meta.H = H;
    for (int p = 0; p < MAX_T; ++p) meta.v_pow[p] = v_pow[p];

    int dev = 0;
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);
    // Static smem is ~20KB (s_canon 4KB + s_rows 8KB + cand/add/rem 6.5KB + misc)
    int max_dyn_smem = (int)prop.sharedMemPerBlockOptin - 24576;
    int use_shared_cnt = (ntup <= max_dyn_smem) ? 1 : 0;
    size_t smem_bytes = use_shared_cnt ? (size_t)ntup : 16;
    if (use_shared_cnt && smem_bytes > 24000) {
        cudaFuncSetAttribute(group_ca_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
    }

    uint8_t *d_canon, *d_orb_rep, *d_row_cap, *d_init_rows, *d_comb_cols, *d_cnt_all = nullptr, *d_best_rows;
    int *d_col_comb_idx, *d_found_flag;
    int32_t *d_miss_all, *d_misspos_all, *d_best_M;

    cudaMalloc(&d_canon, vt);
    cudaMalloc(&d_orb_rep, R * MAX_T);
    cudaMalloc(&d_row_cap, H);
    cudaMalloc(&d_init_rows, H * MAX_K);
    cudaMalloc(&d_comb_cols, h_comb_cols.size());
    cudaMalloc(&d_col_comb_idx, h_col_comb_idx.size() * sizeof(int));
    if (!use_shared_cnt) cudaMalloc(&d_cnt_all, (size_t)blocks * ntup);
    cudaMalloc(&d_miss_all, (size_t)blocks * ntup * sizeof(int32_t));
    cudaMalloc(&d_misspos_all, (size_t)blocks * ntup * sizeof(int32_t));
    cudaMalloc(&d_best_M, (size_t)blocks * sizeof(int32_t));
    cudaMalloc(&d_best_rows, (size_t)blocks * H * MAX_K);
    cudaMalloc(&d_found_flag, sizeof(int));

    cudaMemcpy(d_canon, h_canon.data(), vt, cudaMemcpyHostToDevice);
    cudaMemcpy(d_orb_rep, h_orb_rep.data(), R * MAX_T, cudaMemcpyHostToDevice);
    cudaMemcpy(d_row_cap, h_row_cap.data(), H, cudaMemcpyHostToDevice);
    cudaMemcpy(d_init_rows, h_init_rows.data(), H * MAX_K, cudaMemcpyHostToDevice);
    cudaMemcpy(d_comb_cols, h_comb_cols.data(), h_comb_cols.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_comb_idx, h_col_comb_idx.data(), h_col_comb_idx.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_found_flag, 0, sizeof(int));

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    group_ca_kernel<<<blocks, THREADS, smem_bytes>>>(
        meta, d_canon, d_orb_rep, d_row_cap, d_init_rows, d_comb_cols, d_col_comb_idx,
        d_cnt_all, d_miss_all, d_misspos_all, d_best_M, d_best_rows, d_found_flag,
        steps, T0, T1, p_walk, seed, use_shared_cnt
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

    std::vector<int32_t> h_best_M(blocks);
    cudaMemcpy(h_best_M.data(), d_best_M, blocks * sizeof(int32_t), cudaMemcpyDeviceToHost);
    int best_bid = 0;
    for (int b = 1; b < blocks; ++b) if (h_best_M[b] < h_best_M[best_bid]) best_bid = b;
    int min_M = h_best_M[best_bid];

    if (min_M <= 40) {
        std::vector<uint8_t> h_R((size_t)H * MAX_K);
        cudaMemcpy(h_R.data(), d_best_rows + (size_t)best_bid * H * MAX_K, (size_t)H * MAX_K, cudaMemcpyDeviceToHost);
        // Expand each base row under G and deduplicate!
        std::set<std::vector<uint8_t>> expanded;
        std::vector<uint8_t> tmp(k);
        for (int r = 0; r < H; ++r) {
            for (int g = 0; g < n_perms; ++g) {
                const uint8_t* p = &h_perms[(size_t)g * v];
                for (int c = 0; c < k; ++c) tmp[c] = p[h_R[r * MAX_K + c]];
                expanded.insert(tmp);
            }
        }
        int real_N = (int)expanded.size();
        std::string save_path = (min_M == 0) ? std::string(out_file) : (std::string(out_file) + ".partial");
        FILE* f = fopen(save_path.c_str(), "w");
        if (!f) { perror("fopen out_file"); return 3; }
        for (const auto& row : expanded) {
            for (int c = 0; c < k; ++c) {
                if (c > 0) fputc(' ', f);
                fprintf(f, "%d", (int)row[c]);
            }
            fputc('\n', f);
        }
        if (ferror(f) || fclose(f) != 0) { perror("write/close out_file"); return 3; }
        printf("GCA(N=%d H=%d |G|=%d R=%d; t=%d k=%d v=%d) ntup=%d fw=%d shmem=%d | time=%.2fs | best_M=%d (block=%d) -> %s\n",
               real_N, H, n_perms, R, t, k, v, ntup, fw, use_shared_cnt, ms / 1000.0f, min_M, best_bid, save_path.c_str());
        return (min_M == 0) ? 0 : 10;
    }

    printf("GCA(H=%d |G|=%d R=%d; t=%d k=%d v=%d) ntup=%d fw=%d shmem=%d | time=%.2fs | best_M=%d (block=%d)\n",
           H, n_perms, R, t, k, v, ntup, fw, use_shared_cnt, ms / 1000.0f, min_M, best_bid);
    return 10;
}
