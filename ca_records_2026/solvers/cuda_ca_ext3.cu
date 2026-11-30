// cuda_ca_ext3.cu
// High-throughput GPU Frozen-Core Guided Missing-Triple Tabu/SA Column-Extension Solver
// for Strength-3 Covering Arrays CA(N; 3, k, v).
//
// Starts from any verified base array A (N0 x k0) with k0 <= k, N0 <= N.
// Columns [0 .. k_f-1] (k_f = k0 - u_free) are frozen on rows [0 .. N0-1], guaranteeing
// all C(k_f, 3) frozen triples remain covered forever without tracking them.
// All cells in columns [k_f .. k-1] (all N rows) AND all cells in extra rows [N0 .. N-1]
// (all k columns) are mutable! Uses CSR per-column triple adjacency lists for O(deg(c)) updates.

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

#define THREADS 128
#define TABU_LEN 32
#define BUF_CAP 2048

struct Ext3Meta {
    int N, N0;
    int k, k0, k_f;
    int v, vv, vvv;
    int num_trip;
    int ntup;
};

__device__ __forceinline__ uint64_t xorshift64(uint64_t &s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

__global__ void ext3_kernel(
    Ext3Meta meta,
    const uint8_t* __restrict__ d_init,          // [N0 * k0]
    const int16_t* __restrict__ d_tc0,           // [num_trip]
    const int16_t* __restrict__ d_tc1,           // [num_trip]
    const int16_t* __restrict__ d_tc2,           // [num_trip]
    const int32_t* __restrict__ d_col_off,       // [k + 1]
    const int32_t* __restrict__ d_col_tidx,      // [total_adj]
    const uint8_t* __restrict__ d_col_tpos,      // [total_adj] (0, 1, or 2)
    uint8_t* __restrict__ d_arr_all,             // [gridDim.x * N * k]
    uint16_t* __restrict__ d_cnt_all,            // [gridDim.x * ntup]
    int32_t* __restrict__ d_miss_all,            // [gridDim.x * ntup]
    int32_t* __restrict__ d_misspos_all,         // [gridDim.x * ntup]
    int32_t* __restrict__ d_best_M,              // [gridDim.x]
    uint8_t* __restrict__ d_best_arr,            // [gridDim.x * N * k]
    int* __restrict__ d_found_flag,
    int max_steps,
    float T_start,
    float T_end,
    float p_walk,
    uint64_t base_seed
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int N = meta.N;
    const int N0 = meta.N0;
    const int k = meta.k;
    const int k0 = meta.k0;
    const int k_f = meta.k_f;
    const int v = meta.v;
    const int vv = meta.vv;
    const int vvv = meta.vvv;
    const int num_trip = meta.num_trip;
    const int ntup = meta.ntup;

    uint8_t* g_arr = d_arr_all + (size_t)bid * N * k;
    uint16_t* g_cnt = d_cnt_all + (size_t)bid * ntup;
    int32_t* g_miss = d_miss_all + (size_t)bid * ntup;
    int32_t* g_misspos = d_misspos_all + (size_t)bid * ntup;

    __shared__ int s_M;
    __shared__ int s_best_M;
    __shared__ int s_cols[3];
    __shared__ int s_vals[3];
    __shared__ int s_cand_r[THREADS];
    __shared__ int s_cand_c[THREADS];
    __shared__ int s_cand_v[THREADS];
    __shared__ int s_cand_d[THREADS];
    __shared__ int s_pick_r, s_pick_c, s_pick_v, s_pick_ov;
    __shared__ uint64_t s_rng;
    __shared__ int s_tabu[TABU_LEN];
    __shared__ int s_tabu_ptr;
    __shared__ int s_done;
    __shared__ int s_n_add, s_n_rem;
    __shared__ int s_add_buf[BUF_CAP];
    __shared__ int s_rem_buf[BUF_CAP];

    if (tid == 0) {
        uint64_t seed = base_seed ^ ((uint64_t)(bid + 1) * 0x9e3779b97f4a7c15ULL);
        seed ^= seed >> 30; seed *= 0xbf58476d1ce4e5b9ULL;
        seed ^= seed >> 27; seed *= 0x94d049bb133111ebULL;
        seed ^= seed >> 31;
        s_rng = seed ? seed : 1ULL;
        s_tabu_ptr = 0;
        for (int i = 0; i < TABU_LEN; ++i) s_tabu[i] = -1;
        s_done = 0;
    }
    __syncthreads();

    uint64_t lrng = base_seed ^ ((uint64_t)(bid + 1) * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(tid + 1) * 0x517cc1b727220a95ULL);
    xorshift64(lrng); xorshift64(lrng);
    for (int idx = tid; idx < N * k; idx += THREADS) {
        int r = idx / k;
        int c = idx - r * k;
        if (r < N0 && c < k0) g_arr[idx] = d_init[r * k0 + c];
        else g_arr[idx] = (uint8_t)(xorshift64(lrng) % (uint64_t)v);
    }
    __syncthreads();

    for (int i = tid; i < ntup; i += THREADS) {
        g_cnt[i] = 0;
        g_misspos[i] = -1;
    }
    __syncthreads();

    for (int ti = tid; ti < num_trip; ti += THREADS) {
        int c0 = d_tc0[ti], c1 = d_tc1[ti], c2 = d_tc2[ti];
        int base = ti * vvv;
        for (int r = 0; r < N; ++r) {
            const uint8_t* row = g_arr + r * k;
            int code = row[c0] * vv + row[c1] * v + row[c2];
            g_cnt[base + code]++;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int m = 0;
        for (int i = 0; i < ntup; ++i) {
            if (g_cnt[i] == 0) {
                g_miss[m] = i;
                g_misspos[i] = m;
                m++;
            }
        }
        s_M = m;
        s_best_M = m;
        if (m == 0) {
            uint8_t* out_b = d_best_arr + (size_t)bid * N * k;
            for (int i = 0; i < N * k; ++i) out_b[i] = g_arr[i];
            s_done = 1;
            atomicExch(d_found_flag, 1);
        }
    }
    __syncthreads();

    const int cycle_len = 150000;
    const float log_ratio = logf(T_end / T_start);

    for (int step = 0; step < max_steps; ++step) {
        if ((step & 1023) == 0) {
            if (tid == 0 && (*d_found_flag != 0)) s_done = 1;
            __syncthreads();
            if (s_done) break;
        }

        if (tid == 0) {
            int mi = (int)(xorshift64(s_rng) % (uint64_t)s_M);
            int tidx = g_miss[mi];
            int ti = tidx / vvv;
            int code = tidx - ti * vvv;
            s_cols[0] = d_tc0[ti];
            s_cols[1] = d_tc1[ti];
            s_cols[2] = d_tc2[ti];
            s_vals[0] = code / vv;
            int rem = code - s_vals[0] * vv;
            s_vals[1] = rem / v;
            s_vals[2] = rem - s_vals[1] * v;
        }
        __syncthreads();

        int my_r = -1, my_c = -1, my_v = -1, my_d = 1000000;
        const int c0 = s_cols[0], c1 = s_cols[1], c2 = s_cols[2];
        const int x0 = s_vals[0], x1 = s_vals[1], x2 = s_vals[2];

        for (int r = tid; r < N; r += THREADS) {
            const uint8_t* row = g_arr + r * k;
            int a0 = row[c0], a1 = row[c1], a2 = row[c2];
            int d0 = (a0 != x0), d1 = (a1 != x1), d2 = (a2 != x2);
            int ham = d0 + d1 + d2;
            int eval_pen = -1;
            int col = -1, nv = -1, ov = -1;

            if (ham == 1) {
                if (d0 && (c0 >= k_f || r >= N0)) { col = c0; nv = x0; ov = a0; eval_pen = 0; }
                else if (d1 && (c1 >= k_f || r >= N0)) { col = c1; nv = x1; ov = a1; eval_pen = 0; }
                else if (d2 && (c2 >= k_f || r >= N0)) { col = c2; nv = x2; ov = a2; eval_pen = 0; }
            } else if (ham == 2 && my_d > 500 && ((r + step) & 7) == 0) {
                if (d2 && (c2 >= k_f || r >= N0)) { col = c2; nv = x2; ov = a2; eval_pen = 1000; }
                else if (d1 && (c1 >= k_f || r >= N0)) { col = c1; nv = x1; ov = a1; eval_pen = 1000; }
                else if (d0 && (c0 >= k_f || r >= N0)) { col = c0; nv = x0; ov = a0; eval_pen = 1000; }
            }

            if (eval_pen >= 0) {
                int delta = 0;
                int start = d_col_off[col];
                int end = d_col_off[col + 1];
                for (int e = start; e < end; ++e) {
                    int ti = d_col_tidx[e];
                    int pos = d_col_tpos[e];
                    int tc0 = d_tc0[ti], tc1 = d_tc1[ti], tc2 = d_tc2[ti];
                    int v0 = row[tc0], v1 = row[tc1], v2 = row[tc2];
                    int oc = v0 * vv + v1 * v + v2;
                    int mult = (pos == 0) ? vv : ((pos == 1) ? v : 1);
                    int nc = oc + (nv - ov) * mult;
                    int base = ti * vvv;
                    if (g_cnt[base + oc] == 1) delta++;
                    if (g_cnt[base + nc] == 0) delta--;
                }
                int score = delta + eval_pen;
                if (score < my_d) {
                    my_r = r; my_c = col; my_v = nv; my_d = score;
                }
            }
        }

        s_cand_r[tid] = my_r;
        s_cand_c[tid] = my_c;
        s_cand_v[tid] = my_v;
        s_cand_d[tid] = my_d;
        __syncthreads();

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
                int move_key = (s_cand_r[i] << 14) | (s_cand_c[i] << 5) | s_cand_v[i];
                bool is_tabu = false;
                for (int j = 0; j < TABU_LEN; ++j) {
                    if (s_tabu[j] == move_key) { is_tabu = true; break; }
                }
                if (is_tabu && (s_M + real_d >= s_best_M)) continue;
                valid_idxs[valid_cnt++] = i;
                if (d < best_d || (d == best_d && (xorshift64(s_rng) & 1))) {
                    best_d = d; best_idx = i;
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
            } else {
                int r = (int)(xorshift64(s_rng) % (uint64_t)N);
                int col = c2, nv = x2;
                if (r >= N0) {
                    int p = (int)(xorshift64(s_rng) % 3ULL);
                    col = s_cols[p]; nv = s_vals[p];
                }
                if (g_arr[r * k + col] != nv) {
                    s_pick_r = r; s_pick_c = col; s_pick_v = nv;
                }
            }

            s_n_add = 0; s_n_rem = 0;
            if (s_pick_r >= 0) {
                int r = s_pick_r, col = s_pick_c, nv = s_pick_v;
                int ov = g_arr[r * k + col];
                if (ov == nv) {
                    s_pick_r = -1;
                } else {
                    s_pick_ov = ov;
                    g_arr[r * k + col] = (uint8_t)nv;
                    s_tabu[s_tabu_ptr] = (r << 14) | (col << 5) | ov;
                    s_tabu_ptr = (s_tabu_ptr + 1) & (TABU_LEN - 1);
                }
            }
        }
        __syncthreads();

        if (s_pick_r >= 0) {
            const int r = s_pick_r, col = s_pick_c, ov = s_pick_ov, nv = s_pick_v;
            const uint8_t* row = g_arr + r * k;
            const int start = d_col_off[col];
            const int end = d_col_off[col + 1];
            for (int e = start + tid; e < end; e += THREADS) {
                int ti = d_col_tidx[e];
                int pos = d_col_tpos[e];
                int tc0 = d_tc0[ti], tc1 = d_tc1[ti], tc2 = d_tc2[ti];
                int v0 = row[tc0], v1 = row[tc1], v2 = row[tc2];
                int nc = v0 * vv + v1 * v + v2;
                int mult = (pos == 0) ? vv : ((pos == 1) ? v : 1);
                int oc = nc + (ov - nv) * mult;
                int base = ti * vvv;
                int oidx = base + oc;
                int nidx = base + nc;
                uint16_t co = g_cnt[oidx];
                if (co > 0) {
                    co--;
                    g_cnt[oidx] = co;
                    if (co == 0) {
                        int pos_a = atomicAdd(&s_n_add, 1);
                        if (pos_a < BUF_CAP) s_add_buf[pos_a] = oidx;
                    }
                }
                uint16_t cn = g_cnt[nidx];
                if (cn == 0) {
                    int pos_r = atomicAdd(&s_n_rem, 1);
                    if (pos_r < BUF_CAP) s_rem_buf[pos_r] = nidx;
                }
                g_cnt[nidx] = cn + 1;
            }
            __syncthreads();

            if (tid == 0) {
                int M = s_M;
                int nr = min(s_n_rem, BUF_CAP);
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
                int na = min(s_n_add, BUF_CAP);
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
                    if (M == 0) {
                        uint8_t* out_b = d_best_arr + (size_t)bid * N * k;
                        for (int i = 0; i < N * k; ++i) out_b[i] = g_arr[i];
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

int main(int argc, char** argv) {
    if (argc < 11) {
        fprintf(stderr, "Usage: %s init_file N k v u_free steps blocks T0 T1 out_file [p_walk=0.06] [seed=42]\n", argv[0]);
        return 1;
    }
    const char* init_file = argv[1];
    int N = atoi(argv[2]);
    int k = atoi(argv[3]);
    int v = atoi(argv[4]);
    int u_free = atoi(argv[5]);
    int steps = atoi(argv[6]);
    int blocks = atoi(argv[7]);
    float T0 = atof(argv[8]);
    float T1 = atof(argv[9]);
    const char* out_file = argv[10];
    float p_walk = (argc > 11) ? atof(argv[11]) : 0.06f;
    uint64_t seed = (argc > 12) ? strtoull(argv[12], nullptr, 10) : 42ULL;

    FILE* inf = fopen(init_file, "r");
    if (!inf) { perror("fopen init_file"); return 1; }
    std::vector<uint8_t> h_init;
    int N0 = 0, k0 = 0;
    std::vector<char> linebuf(32768);
    while (fgets(linebuf.data(), (int)linebuf.size(), inf)) {
        std::vector<uint8_t> row;
        char* p = linebuf.data();
        while (*p) {
            while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
            if (!*p) break;
            char* end = nullptr;
            long val = strtol(p, &end, 10);
            if (end == p) break;
            row.push_back((uint8_t)val);
            p = end;
        }
        if (!row.empty()) {
            if (k0 == 0) k0 = (int)row.size();
            if ((int)row.size() != k0) { fprintf(stderr, "Ragged row at %d\n", N0); fclose(inf); return 1; }
            h_init.insert(h_init.end(), row.begin(), row.end());
            N0++;
        }
    }
    fclose(inf);
    if (N0 == 0 || k0 == 0 || N < N0 || k < k0) {
        fprintf(stderr, "Bad dims: N0=%d k0=%d -> N=%d k=%d\n", N0, k0, N, k);
        return 1;
    }
    if (u_free > k0) u_free = k0;
    if (u_free < 0) u_free = 0;
    int k_f = k0 - u_free;

    std::vector<int16_t> h_tc0, h_tc1, h_tc2;
    std::vector<std::vector<int32_t>> col_tidx(k);
    std::vector<std::vector<uint8_t>> col_tpos(k);
    for (int c2 = std::max(2, k_f); c2 < k; ++c2) {
        for (int c1 = 1; c1 < c2; ++c1) {
            for (int c0 = 0; c0 < c1; ++c0) {
                int ti = (int)h_tc0.size();
                h_tc0.push_back((int16_t)c0);
                h_tc1.push_back((int16_t)c1);
                h_tc2.push_back((int16_t)c2);
                col_tidx[c0].push_back(ti); col_tpos[c0].push_back(0);
                col_tidx[c1].push_back(ti); col_tpos[c1].push_back(1);
                col_tidx[c2].push_back(ti); col_tpos[c2].push_back(2);
            }
        }
    }
    int num_trip = (int)h_tc0.size();
    int vv = v * v, vvv = v * v * v;
    int ntup = num_trip * vvv;

    int max_deg = 0;
    std::vector<int32_t> h_col_off(k + 1, 0), h_col_tidx;
    std::vector<uint8_t> h_col_tpos;
    for (int c = 0; c < k; ++c) {
        if ((int)col_tidx[c].size() > max_deg) max_deg = (int)col_tidx[c].size();
        h_col_off[c + 1] = h_col_off[c] + (int)col_tidx[c].size();
        h_col_tidx.insert(h_col_tidx.end(), col_tidx[c].begin(), col_tidx[c].end());
        h_col_tpos.insert(h_col_tpos.end(), col_tpos[c].begin(), col_tpos[c].end());
    }
    if (max_deg > BUF_CAP) {
        fprintf(stderr, "max column degree %d exceeds BUF_CAP=%d\n", max_deg, BUF_CAP);
        return 1;
    }

    size_t bytes_per_block = (size_t)N * k * 2 + (size_t)ntup * (2 + 4 + 4);
    int max_blk = (int)((10ULL * 1024 * 1024 * 1024) / std::max<size_t>(1, bytes_per_block));
    if (max_blk < 1) { fprintf(stderr, "Single block needs %.1f GB\n", bytes_per_block / 1e9); return 1; }
    if (blocks > max_blk) blocks = max_blk;

    Ext3Meta meta{N, N0, k, k0, k_f, v, vv, vvv, num_trip, ntup};

    uint8_t *d_init, *d_col_tpos, *d_arr_all, *d_best_arr;
    int16_t *d_tc0, *d_tc1, *d_tc2;
    uint16_t *d_cnt_all;
    int32_t *d_col_off, *d_col_tidx, *d_miss_all, *d_misspos_all, *d_best_M;
    int *d_found_flag;

    cudaMalloc(&d_init, h_init.size());
    cudaMalloc(&d_tc0, num_trip * sizeof(int16_t));
    cudaMalloc(&d_tc1, num_trip * sizeof(int16_t));
    cudaMalloc(&d_tc2, num_trip * sizeof(int16_t));
    cudaMalloc(&d_col_off, (k + 1) * sizeof(int32_t));
    cudaMalloc(&d_col_tidx, h_col_tidx.size() * sizeof(int32_t));
    cudaMalloc(&d_col_tpos, h_col_tpos.size());
    cudaMalloc(&d_arr_all, (size_t)blocks * N * k);
    cudaMalloc(&d_best_arr, (size_t)blocks * N * k);
    cudaMalloc(&d_cnt_all, (size_t)blocks * ntup * sizeof(uint16_t));
    cudaMalloc(&d_miss_all, (size_t)blocks * ntup * sizeof(int32_t));
    cudaMalloc(&d_misspos_all, (size_t)blocks * ntup * sizeof(int32_t));
    cudaMalloc(&d_best_M, (size_t)blocks * sizeof(int32_t));
    cudaMalloc(&d_found_flag, sizeof(int));

    cudaMemcpy(d_init, h_init.data(), h_init.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tc0, h_tc0.data(), num_trip * sizeof(int16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tc1, h_tc1.data(), num_trip * sizeof(int16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tc2, h_tc2.data(), num_trip * sizeof(int16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_off, h_col_off.data(), (k + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_tidx, h_col_tidx.data(), h_col_tidx.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_tpos, h_col_tpos.data(), h_col_tpos.size(), cudaMemcpyHostToDevice);
    cudaMemset(d_found_flag, 0, sizeof(int));

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    ext3_kernel<<<blocks, THREADS>>>(
        meta, d_init, d_tc0, d_tc1, d_tc2, d_col_off, d_col_tidx, d_col_tpos,
        d_arr_all, d_cnt_all, d_miss_all, d_misspos_all,
        d_best_M, d_best_arr, d_found_flag,
        steps, T0, T1, p_walk, seed
    );
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err)); return 2; }
    float ms = 0;
    cudaEventElapsedTime(&ms, ev0, ev1);

    std::vector<int32_t> h_best_M(blocks);
    cudaMemcpy(h_best_M.data(), d_best_M, blocks * sizeof(int32_t), cudaMemcpyDeviceToHost);
    int best_bid = 0;
    for (int b = 1; b < blocks; ++b) if (h_best_M[b] < h_best_M[best_bid]) best_bid = b;
    int min_M = h_best_M[best_bid];

    printf("EXT3(N=%d<-%d, k=%d<-%d, v=%d, u_free=%d) trips=%d ntup=%d | blocks=%d steps=%d | time=%.2fs | best_M=%d (block=%d)\n",
           N, N0, k, k0, v, u_free, num_trip, ntup, blocks, steps, ms / 1000.0f, min_M, best_bid);

    if (min_M == 0) {
        std::vector<uint8_t> h_out((size_t)N * k);
        cudaMemcpy(h_out.data(), d_best_arr + (size_t)best_bid * N * k, (size_t)N * k, cudaMemcpyDeviceToHost);
        FILE* f = fopen(out_file, "w");
        if (!f) { perror("fopen out_file"); return 3; }
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < k; ++c) {
                if (c > 0) fputc(' ', f);
                fprintf(f, "%d", (int)h_out[(size_t)r * k + c]);
            }
            fputc('\n', f);
        }
        if (ferror(f) || fclose(f) != 0) { perror("write/close out_file"); return 3; }
        printf("SAVED PERFECT EXT3 CA(%d; 3, %d, %d) -> %s\n", N, k, v, out_file);
        return 0;
    }
    return 10;
}
