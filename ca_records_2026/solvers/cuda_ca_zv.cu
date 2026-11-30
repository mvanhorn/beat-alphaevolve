// cuda_ca_zv.cu
// High-throughput GPU Z_v-Cyclic (Orbit-Reduced) Guided Missing-Tuple SA/Tabu solver
// for Covering Arrays CA(N = v * H; t, k, v) with any v in [2..12], t in [2..8],
// k in [t..32], H <= 320.
//
// Each base row r in [0..H-1] represents the v-row Z_v orbit:
//   { (row + s) mod v : s in 0..v-1 }.
// Every t-tuple (x_0..x_{t-1}) reduces to its unique canonical difference tuple:
//   d_p = (x_p - x_0 + v) % v for p = 1..t-1,
// indexed in [0 .. v^(t-1) - 1]. This cuts both row count and tuple space by v-fold!
// Uses O(t) pigeonhole shift detection (checking only shifts s_0, s_1, s_2), so v=10
// runs at the same inner-loop speed as v=3.

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

#define MAX_T 8
#define MAX_K 32
#define MAX_V 12
#define MAX_H 320
#define THREADS 128
#define TABU_LEN 16

struct ZvMeta {
    int num_comb;
    int fw;         // C(k-1, t-1)
    int red_pow;    // v^(t-1)
    int ntup;       // num_comb * v^(t-1)
    int t, k, v, H; // N = v * H
};

__device__ __forceinline__ uint64_t xorshift64(uint64_t &s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

__device__ __forceinline__ int extract_zv(const uint8_t* row, const uint8_t* cols, int t, int v) {
    int a0 = row[cols[0]];
    int code = 0;
    int mult = 1;
    #pragma unroll
    for (int p = 1; p < MAX_T; ++p) {
        if (p < t) {
            int d = row[cols[p]] - a0;
            if (d < 0) d += v;
            code += d * mult;
            mult *= v;
        }
    }
    return code;
}

__global__ void zv_ca_kernel(
    ZvMeta meta,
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
    int freeze_rows,
    uint64_t base_seed,
    int use_shared_cnt
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int t = meta.t;
    const int k = meta.k;
    const int v = meta.v;
    const int H = meta.H;
    const int ntup = meta.ntup;
    const int fw = meta.fw;
    const int red_pow = meta.red_pow;

    extern __shared__ uint8_t smem[];
    uint8_t* s_cnt = use_shared_cnt ? smem : (d_cnt_all + (size_t)bid * ntup);
    int32_t* g_miss = d_miss_all + (size_t)bid * ntup;
    int32_t* g_misspos = d_misspos_all + (size_t)bid * ntup;

    __shared__ uint8_t s_rows[MAX_H * MAX_K];
    __shared__ int s_M;
    __shared__ int s_best_M;
    __shared__ int s_cand_r[THREADS];
    __shared__ int s_cand_c[THREADS];
    __shared__ int s_cand_v[THREADS];
    __shared__ int s_cand_d[THREADS];
    __shared__ uint8_t s_sel_cols[MAX_T];
    __shared__ uint8_t s_sel_target[MAX_T];
    __shared__ int s_pick_r, s_pick_c, s_pick_v, s_pick_d;
    __shared__ uint64_t s_rng;
    __shared__ int s_tabu[TABU_LEN];
    __shared__ int s_tabu_ptr;
    __shared__ int s_done;
    __shared__ int s_n_add, s_n_rem;
    __shared__ int s_add_buf[512];
    __shared__ int s_rem_buf[512];
    __shared__ uint8_t s_old_row[MAX_K];

    if (tid == 0) {
        uint64_t seed = base_seed ^ ((uint64_t)(bid + 1) * 0x9e3779b97f4a7c15ULL);
        seed ^= seed >> 30; seed *= 0xbf58476d1ce4e5b9ULL;
        seed ^= seed >> 27; seed *= 0x94d049bb133111ebULL;
        seed ^= seed >> 31;
        s_rng = seed ? seed : 1ULL;
        s_tabu_ptr = 0;
        for (int i = 0; i < TABU_LEN; ++i) s_tabu[i] = -1;
        s_done = 0;

        for (int r = 0; r < H; ++r) {
            if (r < freeze_rows) {
                for (int c = 0; c < k; ++c) s_rows[r * MAX_K + c] = 0;
            } else {
                for (int c = 0; c < k; ++c) {
                    s_rows[r * MAX_K + c] = (uint8_t)(xorshift64(s_rng) % (uint64_t)v);
                }
            }
        }
    }
    __syncthreads();

    for (int i = tid; i < ntup; i += THREADS) {
        s_cnt[i] = 0;
        g_misspos[i] = -1;
    }
    __syncthreads();

    for (int c_idx = tid; c_idx < meta.num_comb; c_idx += THREADS) {
        const uint8_t* cols = d_comb_cols + c_idx * MAX_T;
        int base = c_idx * red_pow;
        for (int r = 0; r < H; ++r) {
            int code = extract_zv(&s_rows[r * MAX_K], cols, t, v);
            uint8_t prev = s_cnt[base + code];
            if (prev < 255) s_cnt[base + code] = prev + 1;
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
    const int n_free_rows = H - freeze_rows;

    for (int step = 0; step < max_steps; ++step) {
        if ((step & 2047) == 0) {
            if (tid == 0 && (*d_found_flag != 0)) s_done = 1;
            __syncthreads();
            if (s_done) break;
        }

        // Step 1: pick a random uncovered canonical tuple
        if (tid == 0) {
            int mi = (int)(xorshift64(s_rng) % (uint64_t)s_M);
            int tidx = g_miss[mi];
            int c_idx = tidx / red_pow;
            int code = tidx - c_idx * red_pow;
            const uint8_t* cols = d_comb_cols + c_idx * MAX_T;
            for (int p = 0; p < t; ++p) s_sel_cols[p] = cols[p];
            s_sel_target[0] = 0;
            int rem = code;
            for (int p = 1; p < t; ++p) {
                s_sel_target[p] = (uint8_t)(rem % v);
                rem /= v;
            }
        }
        __syncthreads();

        // Step 2: Each thread scans its assigned free rows using O(t) pigeonhole shift check
        int my_r = -1, my_c = -1, my_v = -1, my_d = 1000000;

        for (int r = freeze_rows + tid; r < H; r += THREADS) {
            const uint8_t* row = &s_rows[r * MAX_K];
            int shifts[MAX_T];
            for (int p = 0; p < t; ++p) {
                int sh = (int)row[s_sel_cols[p]] - (int)s_sel_target[p];
                if (sh < 0) sh += v;
                shifts[p] = sh;
            }

            // By pigeonhole principle, any shift with ham <= 1 must appear in {shifts[0], shifts[1]}
            // and any shift with ham == 2 (for t >= 3) appears in {shifts[0], shifts[1], shifts[2]}.
            int best_s = shifts[0], best_ham = t + 1, diff_p = -1;
            int n_check = min(t, 3);
            for (int ci = 0; ci < n_check; ++ci) {
                int s = shifts[ci];
                int ham = 0, last_p = -1;
                for (int p = 0; p < t; ++p) {
                    if (shifts[p] != s) {
                        ham++;
                        last_p = p;
                    }
                }
                if (ham < best_ham) {
                    best_ham = ham;
                    best_s = s;
                    diff_p = last_p;
                }
            }

            int eval_pen = -1;
            if (best_ham == 1 && diff_p >= 0) {
                eval_pen = 0;
            } else if (best_ham == 2 && diff_p >= 0 && my_d > 500 && ((r + step) & 3) == 0) {
                eval_pen = 1000;
            }

            if (eval_pen >= 0) {
                int col = s_sel_cols[diff_p];
                int new_val = (int)s_sel_target[diff_p] + best_s;
                if (new_val >= v) new_val -= v;
                uint8_t tmp_row[MAX_K];
                for (int j = 0; j < k; ++j) tmp_row[j] = row[j];
                tmp_row[col] = (uint8_t)new_val;

                int delta = 0;
                const int* my_combs = d_col_comb_idx + col * fw;
                for (int m = 0; m < fw; ++m) {
                    int ci = my_combs[m];
                    const uint8_t* cols = d_comb_cols + ci * MAX_T;
                    int oc = extract_zv(row, cols, t, v);
                    int nc = extract_zv(tmp_row, cols, t, v);
                    if (oc != nc) {
                        int base = ci * red_pow;
                        if (s_cnt[base + oc] == 1) delta++;
                        if (s_cnt[base + nc] == 0) delta--;
                    }
                }
                int score = delta + eval_pen;
                if (score < my_d) {
                    my_r = r; my_c = col; my_v = new_val; my_d = score;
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
                        s_pick_r = s_cand_r[ri]; s_pick_c = s_cand_c[ri]; s_pick_v = s_cand_v[ri]; s_pick_d = r_real;
                    }
                }
                if (s_pick_r < 0) {
                    bool accept = (real_d <= 0) || (u < expf(-(float)real_d / T));
                    if (accept) {
                        s_pick_r = s_cand_r[best_idx]; s_pick_c = s_cand_c[best_idx]; s_pick_v = s_cand_v[best_idx]; s_pick_d = real_d;
                    }
                }
            } else if (n_free_rows > 0) {
                int r = freeze_rows + (int)(xorshift64(s_rng) % (uint64_t)n_free_rows);
                int c = s_sel_cols[xorshift64(s_rng) % (uint64_t)t];
                int ov = s_rows[r * MAX_K + c];
                int nv = (ov + 1 + (int)(xorshift64(s_rng) % (uint64_t)(v - 1))) % v;
                s_pick_r = r; s_pick_c = c; s_pick_v = nv; s_pick_d = 999;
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

        // Step 4: Parallel count update across all 128 threads over fw affected subsets!
        if (s_pick_r >= 0) {
            int r = s_pick_r, col = s_pick_c;
            const uint8_t* new_row = &s_rows[r * MAX_K];
            const int* my_combs = d_col_comb_idx + col * fw;
            for (int m = tid; m < fw; m += THREADS) {
                int ci = my_combs[m];
                const uint8_t* cols = d_comb_cols + ci * MAX_T;
                int oc = extract_zv(s_old_row, cols, t, v);
                int nc = extract_zv(new_row, cols, t, v);
                if (oc != nc) {
                    int base = ci * red_pow;
                    int oidx = base + oc;
                    int nidx = base + nc;
                    // Distinct ci => distinct base => zero race on s_cnt[oidx] and s_cnt[nidx]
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
    if (argc < 10) {
        fprintf(stderr, "Usage: %s N(mult_v) t k v steps blocks T0 T1 out_file [p_walk=0.08] [freeze=1] [seed=42]\n", argv[0]);
        return 1;
    }
    int N = atoi(argv[1]);
    int t = atoi(argv[2]);
    int k = atoi(argv[3]);
    int v = atoi(argv[4]);
    int steps = atoi(argv[5]);
    int blocks = atoi(argv[6]);
    float T0 = atof(argv[7]);
    float T1 = atof(argv[8]);
    const char* out_file = argv[9];
    float p_walk = (argc > 10) ? atof(argv[10]) : 0.08f;
    int freeze = (argc > 11) ? atoi(argv[11]) : 1;
    uint64_t seed = (argc > 12) ? strtoull(argv[12], nullptr, 10) : 42ULL;

    if (v < 2 || v > MAX_V || t < 2 || t > MAX_T || k < t || k > MAX_K) {
        fprintf(stderr, "Unsupported dimensions (t=%d k=%d v=%d; limits t<=%d k<=%d v<=%d)\n", t, k, v, MAX_T, MAX_K, MAX_V);
        return 1;
    }
    if (N <= 0 || N % v != 0) {
        fprintf(stderr, "N=%d must be a positive multiple of v=%d for Z_v-cyclic CA\n", N, v);
        return 1;
    }
    int H = N / v;
    if (H > MAX_H || freeze < 0 || freeze >= H) {
        fprintf(stderr, "H=%d out of range [freeze+1..%d]\n", H, MAX_H);
        return 1;
    }

    std::vector<uint8_t> cur;
    std::vector<std::vector<uint8_t>> combs;
    gen_combs(k, t, 0, cur, combs);
    int num_comb = (int)combs.size();
    int red_pow = 1;
    for (int i = 0; i < t - 1; ++i) red_pow *= v;
    int ntup = num_comb * red_pow;

    std::vector<std::vector<int>> col_combs(k);
    std::vector<uint8_t> h_comb_cols(num_comb * MAX_T, 0);
    for (int ci = 0; ci < num_comb; ++ci) {
        for (int p = 0; p < t; ++p) {
            h_comb_cols[ci * MAX_T + p] = combs[ci][p];
            col_combs[combs[ci][p]].push_back(ci);
        }
    }
    int fw = (int)col_combs[0].size();
    if (fw > 512) {
        fprintf(stderr, "C(k-1, t-1)=%d exceeds change buffer capacity 512\n", fw);
        return 1;
    }
    std::vector<int> h_col_comb_idx(k * fw);
    for (int c = 0; c < k; ++c)
        for (int m = 0; m < fw; ++m)
            h_col_comb_idx[c * fw + m] = col_combs[c][m];

    ZvMeta meta{num_comb, fw, red_pow, ntup, t, k, v, H};

    // Request extended dynamic shared memory if ntup <= 80000 (A100 has 164KB, L4 has 100KB!)
    int dev = 0;
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);
    int max_dyn_smem = (int)prop.sharedMemPerBlockOptin - 20480; // leave room for static smem (~16.6KB)
    int use_shared_cnt = (ntup <= max_dyn_smem) ? 1 : 0;
    size_t smem_bytes = use_shared_cnt ? (size_t)ntup : 16;
    if (use_shared_cnt && smem_bytes > 30000) {
        cudaFuncSetAttribute(zv_ca_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
    }

    uint8_t *d_comb_cols, *d_cnt_all = nullptr, *d_best_rows;
    int *d_col_comb_idx, *d_found_flag;
    int32_t *d_miss_all, *d_misspos_all, *d_best_M;

    cudaMalloc(&d_comb_cols, h_comb_cols.size());
    cudaMalloc(&d_col_comb_idx, h_col_comb_idx.size() * sizeof(int));
    if (!use_shared_cnt) cudaMalloc(&d_cnt_all, (size_t)blocks * ntup);
    cudaMalloc(&d_miss_all, (size_t)blocks * ntup * sizeof(int32_t));
    cudaMalloc(&d_misspos_all, (size_t)blocks * ntup * sizeof(int32_t));
    cudaMalloc(&d_best_M, (size_t)blocks * sizeof(int32_t));
    cudaMalloc(&d_best_rows, (size_t)blocks * H * MAX_K);
    cudaMalloc(&d_found_flag, sizeof(int));

    cudaMemcpy(d_comb_cols, h_comb_cols.data(), h_comb_cols.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_comb_idx, h_col_comb_idx.data(), h_col_comb_idx.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_found_flag, 0, sizeof(int));

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    zv_ca_kernel<<<blocks, THREADS, smem_bytes>>>(
        meta, d_comb_cols, d_col_comb_idx,
        d_cnt_all, d_miss_all, d_misspos_all,
        d_best_M, d_best_rows, d_found_flag,
        steps, T0, T1, p_walk, freeze, seed, use_shared_cnt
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

    printf("ZvCA(%d=%d*%d; t=%d, k=%d, v=%d) red_ntup=%d fw=%d shmem=%d | blocks=%d steps=%d | time=%.2fs | best_M=%d (block=%d)\n",
           N, v, H, t, k, v, ntup, fw, use_shared_cnt, blocks, steps, ms / 1000.0f, min_M, best_bid);

    if (min_M == 0) {
        std::vector<uint8_t> h_R((size_t)H * MAX_K);
        cudaMemcpy(h_R.data(), d_best_rows + (size_t)best_bid * H * MAX_K, (size_t)H * MAX_K, cudaMemcpyDeviceToHost);
        FILE* f = fopen(out_file, "w");
        if (!f) { perror("fopen out_file"); return 3; }
        for (int r = 0; r < H; ++r) {
            for (int s = 0; s < v; ++s) {
                for (int c = 0; c < k; ++c) {
                    if (c > 0) fputc(' ', f);
                    fprintf(f, "%d", ((int)h_R[r * MAX_K + c] + s) % v);
                }
                fputc('\n', f);
            }
        }
        if (ferror(f) || fclose(f) != 0) { perror("write/close out_file"); return 3; }
        printf("SAVED PERFECT Z%d-CYCLIC CA(%d; %d, %d, %d) -> %s\n", v, N, t, k, v, out_file);
        return 0;
    }
    return 10;
}
