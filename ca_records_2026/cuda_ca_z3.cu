// cuda_ca_z3.cu
// Ultra-fast GPU Z3-Cyclic (Orbit-Reduced) Guided Missing-Tuple SA/Tabu solver for
// Ternary Covering Arrays CA(N = 3*H; t, k, v=3) for t in [3..7], k <= 32.
//
// Each base row r in [0..H-1] represents the 3-row Z3 orbit:
//   { row, (row + 1) mod 3, (row + 2) mod 3 }.
// Every t-tuple (x_0, ..., x_{t-1}) is reduced to its unique Z3 canonical representative
//   d_p = (x_p - x_0 + 3) % 3 for p = 1..t-1,
// indexed in [0 .. 3^(t-1) - 1]. This cuts both row count and tuple count by 3x!
// Freezing base row 0 as all-zeros yields 3 constant rows (0^k, 1^k, 2^k).

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>

#define MAX_T 8
#define MAX_K 32
#define THREADS 128
#define TABU_LEN 16

struct Z3Meta {
    int num_comb;
    int fw;         // C(k-1, t-1)
    int red_pow;    // 3^(t-1)
    int ntup;       // num_comb * 3^(t-1)
    int t, k, H;    // N = 3 * H
};

__device__ __forceinline__ uint64_t xorshift64(uint64_t &s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

__device__ __forceinline__ int extract_z3(const uint8_t* row, const uint8_t* cols, int t) {
    int a0 = row[cols[0]];
    int code = 0;
    int mult = 1;
    #pragma unroll
    for (int p = 1; p < MAX_T; ++p) {
        if (p < t) {
            int d = row[cols[p]] - a0;
            if (d < 0) d += 3;
            code += d * mult;
            mult *= 3;
        }
    }
    return code;
}

__global__ void z3_ca_kernel(
    Z3Meta meta,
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
    const int H = meta.H;
    const int ntup = meta.ntup;
    const int fw = meta.fw;
    const int red_pow = meta.red_pow;

    extern __shared__ uint8_t smem[];
    uint8_t* s_cnt = use_shared_cnt ? smem : (d_cnt_all + (size_t)bid * ntup);
    int32_t* g_miss = d_miss_all + (size_t)bid * ntup;
    int32_t* g_misspos = d_misspos_all + (size_t)bid * ntup;

    __shared__ uint8_t s_rows[256 * MAX_K];   // supports H <= 256 (N <= 768)
    __shared__ int s_M;
    __shared__ int s_best_M;
    __shared__ int s_cand_r[THREADS];
    __shared__ int s_cand_c[THREADS];
    __shared__ int s_cand_v[THREADS];
    __shared__ int s_cand_d[THREADS];
    __shared__ uint8_t s_sel_cols[MAX_T];
    __shared__ uint8_t s_sel_target[MAX_T]; // target relative diffs d_1..d_{t-1}
    __shared__ int s_pick_r, s_pick_c, s_pick_v, s_pick_d;
    __shared__ uint64_t s_rng;
    __shared__ int s_tabu[TABU_LEN];
    __shared__ int s_tabu_ptr;
    __shared__ int s_done;
    __shared__ int s_stagnant;

    if (tid == 0) {
        uint64_t seed = base_seed ^ ((uint64_t)(bid + 1) * 0x9e3779b97f4a7c15ULL);
        seed ^= seed >> 30; seed *= 0xbf58476d1ce4e5b9ULL;
        seed ^= seed >> 27; seed *= 0x94d049bb133111ebULL;
        seed ^= seed >> 31;
        s_rng = seed ? seed : 1ULL;
        s_tabu_ptr = 0;
        for (int i = 0; i < TABU_LEN; ++i) s_tabu[i] = -1;
        s_done = 0;
        s_stagnant = 0;

        // Initialize base rows: row 0 = all zeros (3 constant rows in expanded CA)
        for (int r = 0; r < H; ++r) {
            if (r < freeze_rows) {
                for (int c = 0; c < k; ++c) s_rows[r * MAX_K + c] = 0;
            } else {
                for (int c = 0; c < k; ++c) {
                    s_rows[r * MAX_K + c] = (uint8_t)(xorshift64(s_rng) % 3ULL);
                }
            }
        }
    }
    __syncthreads();

    // Zero counts and populate initial coverage
    for (int i = tid; i < ntup; i += THREADS) {
        s_cnt[i] = 0;
        g_misspos[i] = -1;
    }
    __syncthreads();

    for (int c_idx = tid; c_idx < meta.num_comb; c_idx += THREADS) {
        const uint8_t* cols = d_comb_cols + c_idx * MAX_T;
        int base = c_idx * red_pow;
        for (int r = 0; r < H; ++r) {
            int code = extract_z3(&s_rows[r * MAX_K], cols, t);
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
    const int num_cands = min(THREADS, n_free_rows * 2); // test up to 128 (row, col, new_val) candidates per step

    for (int step = 0; step < max_steps; ++step) {
        if ((step & 2047) == 0) {
            if (tid == 0 && (*d_found_flag != 0)) s_done = 1;
            __syncthreads();
            if (s_done) break;
        }

        // Step 1: pick a random missing canonical tuple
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
                s_sel_target[p] = (uint8_t)(rem % 3);
                rem /= 3;
            }
        }
        __syncthreads();

        // Step 2: Each thread evaluates a candidate single-cell change that covers the missing tuple
        // (or gets 1 step closer to covering it) in a row r >= freeze_rows!
        int my_r = -1, my_c = -1, my_v = -1, my_d = 1000000;
        if (tid < n_free_rows) {
            int r = freeze_rows + tid;
            const uint8_t* row = &s_rows[r * MAX_K];
            // Check which Z3 shift s in {0,1,2} minimizes Hamming distance between row[cols] and (target + s)%3
            int best_s = 0, best_ham = t + 1, diff_p = -1;
            for (int s = 0; s < 3; ++s) {
                int ham = 0, last_p = -1;
                for (int p = 0; p < t; ++p) {
                    int want = s_sel_target[p] + s;
                    if (want >= 3) want -= 3;
                    if (row[s_sel_cols[p]] != want) {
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
            if (best_ham == 1 && diff_p >= 0) {
                // Exact 1-cell flip covers the missing tuple!
                int col = s_sel_cols[diff_p];
                int new_val = s_sel_target[diff_p] + best_s;
                if (new_val >= 3) new_val -= 3;
                int old_val = row[col];

                // Compute exact delta M across all fw subsets containing `col`
                uint8_t tmp_row[MAX_K];
                for (int j = 0; j < k; ++j) tmp_row[j] = row[j];
                tmp_row[col] = (uint8_t)new_val;

                int delta = 0;
                const int* my_combs = d_col_comb_idx + col * fw;
                for (int m = 0; m < fw; ++m) {
                    int ci = my_combs[m];
                    const uint8_t* cols = d_comb_cols + ci * MAX_T;
                    int oc = extract_z3(row, cols, t);
                    int nc = extract_z3(tmp_row, cols, t);
                    if (oc != nc) {
                        int base = ci * red_pow;
                        if (s_cnt[base + oc] == 1) delta++;
                        if (s_cnt[base + nc] == 0) delta--;
                    }
                }
                my_r = r; my_c = col; my_v = new_val; my_d = delta;
            } else if (best_ham == 2 && (tid & 1) == ((step) & 1)) {
                // Fallback candidate: fix one mismatched coordinate (helps escape when no ham=1 row exists)
                int col = s_sel_cols[diff_p];
                int new_val = s_sel_target[diff_p] + best_s;
                if (new_val >= 3) new_val -= 3;
                uint8_t tmp_row[MAX_K];
                for (int j = 0; j < k; ++j) tmp_row[j] = row[j];
                tmp_row[col] = (uint8_t)new_val;
                int delta = 0;
                const int* my_combs = d_col_comb_idx + col * fw;
                for (int m = 0; m < fw; ++m) {
                    int ci = my_combs[m];
                    const uint8_t* cols = d_comb_cols + ci * MAX_T;
                    int oc = extract_z3(row, cols, t);
                    int nc = extract_z3(tmp_row, cols, t);
                    if (oc != nc) {
                        int base = ci * red_pow;
                        if (s_cnt[base + oc] == 1) delta++;
                        if (s_cnt[base + nc] == 0) delta--;
                    }
                }
                my_r = r; my_c = col; my_v = new_val; my_d = delta + 1000; // deprioritize behind ham=1
            }
        }

        // Also handle H > THREADS by checking second batch of rows for threads 0..(n_free_rows-THREADS-1)
        if (tid + THREADS < n_free_rows && my_r < 0) {
            int r = freeze_rows + tid + THREADS;
            const uint8_t* row = &s_rows[r * MAX_K];
            int best_s = 0, best_ham = t + 1, diff_p = -1;
            for (int s = 0; s < 3; ++s) {
                int ham = 0, last_p = -1;
                for (int p = 0; p < t; ++p) {
                    int want = s_sel_target[p] + s;
                    if (want >= 3) want -= 3;
                    if (row[s_sel_cols[p]] != want) { ham++; last_p = p; }
                }
                if (ham < best_ham) { best_ham = ham; best_s = s; diff_p = last_p; }
            }
            if (best_ham == 1 && diff_p >= 0) {
                int col = s_sel_cols[diff_p];
                int new_val = s_sel_target[diff_p] + best_s;
                if (new_val >= 3) new_val -= 3;
                uint8_t tmp_row[MAX_K];
                for (int j = 0; j < k; ++j) tmp_row[j] = row[j];
                tmp_row[col] = (uint8_t)new_val;
                int delta = 0;
                const int* my_combs = d_col_comb_idx + col * fw;
                for (int m = 0; m < fw; ++m) {
                    int ci = my_combs[m];
                    const uint8_t* cols = d_comb_cols + ci * MAX_T;
                    int oc = extract_z3(row, cols, t);
                    int nc = extract_z3(tmp_row, cols, t);
                    if (oc != nc) {
                        int base = ci * red_pow;
                        if (s_cnt[base + oc] == 1) delta++;
                        if (s_cnt[base + nc] == 0) delta--;
                    }
                }
                my_r = r; my_c = col; my_v = new_val; my_d = delta;
            }
        }

        s_cand_r[tid] = my_r;
        s_cand_c[tid] = my_c;
        s_cand_v[tid] = my_v;
        s_cand_d[tid] = my_d;
        __syncthreads();

        // Step 3: Lane 0 picks best move (with tabu + SA + walk)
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
                int move_key = (s_cand_r[i] << 8) | (s_cand_c[i] << 2) | s_cand_v[i];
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
            } else {
                // Random perturbation move if no ham=1/2 candidate found
                int r = freeze_rows + (int)(xorshift64(s_rng) % (uint64_t)n_free_rows);
                int c = s_sel_cols[xorshift64(s_rng) % (uint64_t)t];
                int ov = s_rows[r * MAX_K + c];
                int nv = (ov + 1 + (int)(xorshift64(s_rng) & 1)) % 3;
                s_pick_r = r; s_pick_c = c; s_pick_v = nv; s_pick_d = 999;
            }
        }
        __syncthreads();

        // Step 4: Apply chosen move (parallel update across fw subsets? Even simpler: tid 0 updates fw <= 56 cleanly!)
        if (s_pick_r >= 0 && tid == 0) {
            int r = s_pick_r, col = s_pick_c, nv = s_pick_v;
            int ov = s_rows[r * MAX_K + col];
            if (ov != nv) {
                uint8_t old_row[MAX_K];
                for (int j = 0; j < k; ++j) old_row[j] = s_rows[r * MAX_K + j];
                s_rows[r * MAX_K + col] = (uint8_t)nv;
                const uint8_t* new_row = &s_rows[r * MAX_K];

                // Record reverse move in tabu
                s_tabu[s_tabu_ptr] = (r << 8) | (col << 2) | ov;
                s_tabu_ptr = (s_tabu_ptr + 1) & (TABU_LEN - 1);

                const int* my_combs = d_col_comb_idx + col * fw;
                for (int m = 0; m < fw; ++m) {
                    int ci = my_combs[m];
                    const uint8_t* cols = d_comb_cols + ci * MAX_T;
                    int oc = extract_z3(old_row, cols, t);
                    int nc = extract_z3(new_row, cols, t);
                    if (oc != nc) {
                        int base = ci * red_pow;
                        int oidx = base + oc;
                        int nidx = base + nc;
                        if (s_cnt[oidx] > 0) s_cnt[oidx]--;
                        if (s_cnt[oidx] == 0) {
                            g_miss[s_M] = oidx;
                            g_misspos[oidx] = s_M;
                            s_M++;
                        }
                        if (s_cnt[nidx] == 0) {
                            int pos = g_misspos[nidx];
                            int last = g_miss[s_M - 1];
                            g_miss[pos] = last;
                            g_misspos[last] = pos;
                            g_misspos[nidx] = -1;
                            s_M--;
                        }
                        if (s_cnt[nidx] < 255) s_cnt[nidx]++;
                    }
                }

                if (s_M < s_best_M) {
                    s_best_M = s_M;
                    s_stagnant = 0;
                    uint8_t* out_best = d_best_rows + (size_t)bid * H * MAX_K;
                    for (int rr = 0; rr < H; ++rr)
                        for (int cc = 0; cc < k; ++cc)
                            out_best[rr * MAX_K + cc] = s_rows[rr * MAX_K + cc];
                    if (s_M == 0) {
                        s_done = 1;
                        atomicExch(d_found_flag, 1);
                    }
                } else {
                    s_stagnant++;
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
    if (argc < 9) {
        fprintf(stderr, "Usage: %s N(mult3) t k steps blocks T0 T1 out_file [p_walk=0.10] [freeze=1] [seed=42]\n", argv[0]);
        return 1;
    }
    int N = atoi(argv[1]);
    int t = atoi(argv[2]);
    int k = atoi(argv[3]);
    int steps = atoi(argv[4]);
    int blocks = atoi(argv[5]);
    float T0 = atof(argv[6]);
    float T1 = atof(argv[7]);
    const char* out_file = argv[8];
    float p_walk = (argc > 9) ? atof(argv[9]) : 0.10f;
    int freeze = (argc > 10) ? atoi(argv[10]) : 1;
    uint64_t seed = (argc > 11) ? strtoull(argv[11], nullptr, 10) : 42ULL;

    if (N % 3 != 0) { fprintf(stderr, "N must be a multiple of 3 for Z3-cyclic CA\n"); return 1; }
    int H = N / 3;
    if (H > 256 || k > MAX_K || t > MAX_T) { fprintf(stderr, "Limits exceeded (H<=256, k<=32, t<=8)\n"); return 1; }

    std::vector<uint8_t> cur;
    std::vector<std::vector<uint8_t>> combs;
    gen_combs(k, t, 0, cur, combs);
    int num_comb = (int)combs.size();
    int red_pow = 1;
    for (int i = 0; i < t - 1; ++i) red_pow *= 3;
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
    std::vector<int> h_col_comb_idx(k * fw);
    for (int c = 0; c < k; ++c)
        for (int m = 0; m < fw; ++m)
            h_col_comb_idx[c * fw + m] = col_combs[c][m];

    Z3Meta meta{num_comb, fw, red_pow, ntup, t, k, H};
    int use_shared_cnt = (ntup <= 36000) ? 1 : 0;
    size_t smem_bytes = use_shared_cnt ? (size_t)ntup : 16;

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

    z3_ca_kernel<<<blocks, THREADS, smem_bytes>>>(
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

    printf("Z3CA(%d=3*%d; t=%d, k=%d, v=3) red_ntup=%d fw=%d shmem=%d | blocks=%d steps=%d | time=%.2fs | best_M=%d (block=%d)\n",
           N, H, t, k, ntup, fw, use_shared_cnt, blocks, steps, ms / 1000.0f, min_M, best_bid);

    if (min_M == 0) {
        std::vector<uint8_t> h_R(H * MAX_K);
        cudaMemcpy(h_R.data(), d_best_rows + (size_t)best_bid * H * MAX_K, H * MAX_K, cudaMemcpyDeviceToHost);
        FILE* f = fopen(out_file, "w");
        if (!f) { perror("fopen"); return 3; }
        for (int r = 0; r < H; ++r) {
            for (int s = 0; s < 3; ++s) {
                for (int c = 0; c < k; ++c) {
                    if (c > 0) fputc(' ', f);
                    fprintf(f, "%d", ((int)h_R[r * MAX_K + c] + s) % 3);
                }
                fputc('\n', f);
            }
        }
        fclose(f);
        printf("SAVED PERFECT Z3-CYCLIC CA(%d; %d, %d, 3) -> %s\n", N, t, k, out_file);
        return 0;
    }
    return 10;
}
