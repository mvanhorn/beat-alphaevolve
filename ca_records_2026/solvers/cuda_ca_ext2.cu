// cuda_ca_ext2.cu
// High-throughput GPU Frozen-Core Guided Missing-Pair Tabu/SA Column-Extension Solver
// for Strength-2 Covering Arrays CA(N; 2, k, v).
//
// Starts from any verified base array A of size (N0 x k0) with k0 <= k, N0 <= N.
// Columns [0 .. k_f-1] (k_f = k0 - u_free) are frozen on rows [0 .. N0-1], guaranteeing
// all C(k_f, 2) frozen-frozen pairs remain covered forever without tracking them.
// All cells in columns [k_f .. k-1] (all N rows) AND all cells in extra rows [N0 .. N-1]
// (all k columns) are mutable!
//
// Each GPU block runs an independent Nurmela-style guided missing-pair Tabu/SA chain
// with 128 threads scanning candidate rows and updating pair counts in parallel.

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

#define MAX_K 1100
#define THREADS 128
#define TABU_LEN 32
#define BUF_CAP 2048

struct Ext2Meta {
    int N, N0;
    int k, k0, k_f, K_mut;
    int v, vv;       // v, v*v
    int num_pairs;   // K_mut * k_f + K_mut * (K_mut - 1) / 2
    int ntup;        // num_pairs * v * v
};

__device__ __forceinline__ uint64_t xorshift64(uint64_t &s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

// Map an unordered column pair (a, b) with a != b and max(a,b) >= k_f to a unique index in [0..num_pairs-1].
// Convention: canonical order (c1 < c2) with c2 >= k_f.
//   If c1 < k_f:  idx = (c2 - k_f) * k_f + c1
//   If c1 >= k_f: let u1 = c1 - k_f, u2 = c2 - k_f (0 <= u1 < u2 < K_mut):
//                 idx = K_mut * k_f + (u2 * (u2 - 1)) / 2 + u1
__device__ __host__ __forceinline__ int pair_index(int a, int b, int k_f, int K_mut) {
    int c1 = (a < b) ? a : b;
    int c2 = (a < b) ? b : a;
    if (c1 < k_f) {
        return (c2 - k_f) * k_f + c1;
    } else {
        int u1 = c1 - k_f;
        int u2 = c2 - k_f;
        return K_mut * k_f + (u2 * (u2 - 1)) / 2 + u1;
    }
}

__global__ void ext2_kernel(
    Ext2Meta meta,
    const uint8_t* __restrict__ d_init,        // [N0 * k0]
    const int16_t* __restrict__ d_pair_c1,     // [num_pairs]
    const int16_t* __restrict__ d_pair_c2,     // [num_pairs]
    uint8_t* __restrict__ d_arr_all,           // [gridDim.x * N * k]
    uint16_t* __restrict__ d_cnt_all,          // [gridDim.x * ntup]
    int32_t* __restrict__ d_miss_all,          // [gridDim.x * ntup]
    int32_t* __restrict__ d_misspos_all,       // [gridDim.x * ntup]
    int32_t* __restrict__ d_best_M,            // [gridDim.x]
    uint8_t* __restrict__ d_best_arr,          // [gridDim.x * N * k]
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
    const int K_mut = meta.K_mut;
    const int v = meta.v;
    const int vv = meta.vv;
    const int num_pairs = meta.num_pairs;
    const int ntup = meta.ntup;

    uint8_t* g_arr = d_arr_all + (size_t)bid * N * k;
    uint16_t* g_cnt = d_cnt_all + (size_t)bid * ntup;
    int32_t* g_miss = d_miss_all + (size_t)bid * ntup;
    int32_t* g_misspos = d_misspos_all + (size_t)bid * ntup;

    __shared__ int s_M;
    __shared__ int s_best_M;
    __shared__ int s_c1, s_c2, s_x1, s_x2;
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

    // Initialize RNG and array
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

    // Parallel array init: copy [0..N0-1, 0..k0-1] from d_init, randomize new cols and extra rows
    uint64_t lrng = base_seed ^ ((uint64_t)(bid + 1) * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(tid + 1) * 0x517cc1b727220a95ULL);
    xorshift64(lrng); xorshift64(lrng);
    for (int idx = tid; idx < N * k; idx += THREADS) {
        int r = idx / k;
        int c = idx - r * k;
        if (r < N0 && c < k0) {
            g_arr[idx] = d_init[r * k0 + c];
        } else {
            g_arr[idx] = (uint8_t)(xorshift64(lrng) % (uint64_t)v);
        }
    }
    __syncthreads();

    // Zero counts and misspos
    for (int i = tid; i < ntup; i += THREADS) {
        g_cnt[i] = 0;
        g_misspos[i] = -1;
    }
    __syncthreads();

    // Count all tracked pairs
    for (int pidx = tid; pidx < num_pairs; pidx += THREADS) {
        int c1 = d_pair_c1[pidx];
        int c2 = d_pair_c2[pidx];
        int base = pidx * vv;
        for (int r = 0; r < N; ++r) {
            int x1 = g_arr[r * k + c1];
            int x2 = g_arr[r * k + c2];
            g_cnt[base + x1 * v + x2]++;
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

        // Step 1: pick random uncovered (c1, c2, x1, x2)
        if (tid == 0) {
            int mi = (int)(xorshift64(s_rng) % (uint64_t)s_M);
            int tidx = g_miss[mi];
            int pidx = tidx / vv;
            int code = tidx - pidx * vv;
            s_c1 = d_pair_c1[pidx];
            s_c2 = d_pair_c2[pidx];
            s_x1 = code / v;
            s_x2 = code - s_x1 * v;
        }
        __syncthreads();

        // Step 2: Parallel scan over rows r to find best 1-cell move covering (c1, c2, x1, x2)
        int my_r = -1, my_c = -1, my_v = -1, my_d = 1000000;
        const int c1 = s_c1, c2 = s_c2, x1 = s_x1, x2 = s_x2;

        for (int r = tid; r < N; r += THREADS) {
            const uint8_t* row = g_arr + r * k;
            int a1 = row[c1];
            int a2 = row[c2];

            // Option A: row[c1] == x1 -> flip c2 (always >= k_f, always mutable!) to x2
            if (a1 == x1 && a2 != x2) {
                int delta = 0;
                for (int c = 0; c < k; ++c) {
                    if (c == c2) continue;
                    int pidx = pair_index(c, c2, k_f, K_mut);
                    int xc = row[c];
                    int o_code = (c < c2) ? (xc * v + a2) : (a2 * v + xc);
                    int n_code = (c < c2) ? (xc * v + x2) : (x2 * v + xc);
                    int base = pidx * vv;
                    if (g_cnt[base + o_code] == 1) delta++;
                    if (g_cnt[base + n_code] == 0) delta--;
                }
                if (delta < my_d) {
                    my_r = r; my_c = c2; my_v = x2; my_d = delta;
                }
            }

            // Option B: row[c2] == x2 -> flip c1 to x1 if mutable (c1 >= k_f OR r >= N0!)
            if (a2 == x2 && a1 != x1 && (c1 >= k_f || r >= N0)) {
                int delta = 0;
                int c_start = (c1 < k_f) ? k_f : 0;
                for (int c = c_start; c < k; ++c) {
                    if (c == c1) continue;
                    int pidx = pair_index(c, c1, k_f, K_mut);
                    int xc = row[c];
                    int o_code = (c < c1) ? (xc * v + a1) : (a1 * v + xc);
                    int n_code = (c < c1) ? (xc * v + x1) : (x1 * v + xc);
                    int base = pidx * vv;
                    if (g_cnt[base + o_code] == 1) delta++;
                    if (g_cnt[base + n_code] == 0) delta--;
                }
                if (delta < my_d) {
                    my_r = r; my_c = c1; my_v = x1; my_d = delta;
                }
            }
        }

        s_cand_r[tid] = my_r;
        s_cand_c[tid] = my_c;
        s_cand_v[tid] = my_v;
        s_cand_d[tid] = my_d;
        __syncthreads();

        // Step 3: Lane 0 picks move with Tabu + SA + walk
        if (tid == 0) {
            float cyc = (float)(step % cycle_len) / (float)cycle_len;
            float T = T_start * expf(log_ratio * cyc);
            int best_idx = -1, best_d = 1000000;
            int valid_cnt = 0;
            int valid_idxs[THREADS];

            for (int i = 0; i < THREADS; ++i) {
                if (s_cand_r[i] < 0) continue;
                int d = s_cand_d[i];
                int move_key = (s_cand_r[i] << 16) | (s_cand_c[i] << 5) | s_cand_v[i];
                bool is_tabu = false;
                for (int j = 0; j < TABU_LEN; ++j) {
                    if (s_tabu[j] == move_key) { is_tabu = true; break; }
                }
                if (is_tabu && (s_M + d >= s_best_M)) continue;
                valid_idxs[valid_cnt++] = i;
                if (d < best_d || (d == best_d && (xorshift64(s_rng) & 1))) {
                    best_d = d; best_idx = i;
                }
            }

            s_pick_r = -1;
            if (best_idx >= 0) {
                float u = (float)(xorshift64(s_rng) >> 40) * (1.0f / 16777216.0f);
                if (u < p_walk && valid_cnt > 1) {
                    int ri = valid_idxs[xorshift64(s_rng) % (uint64_t)valid_cnt];
                    if (s_cand_d[ri] <= 3) {
                        s_pick_r = s_cand_r[ri]; s_pick_c = s_cand_c[ri]; s_pick_v = s_cand_v[ri];
                    }
                }
                if (s_pick_r < 0) {
                    bool accept = (best_d <= 0) || (u < expf(-(float)best_d / T));
                    if (accept) {
                        s_pick_r = s_cand_r[best_idx]; s_pick_c = s_cand_c[best_idx]; s_pick_v = s_cand_v[best_idx];
                    }
                }
            } else {
                // Fallback: random mutable cell on (c1 or c2)
                int r = (int)(xorshift64(s_rng) % (uint64_t)N);
                int col = c2;
                int nv = x2;
                if ((c1 >= k_f || r >= N0) && (xorshift64(s_rng) & 1)) { col = c1; nv = x1; }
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
                    s_tabu[s_tabu_ptr] = (r << 16) | (col << 5) | ov;
                    s_tabu_ptr = (s_tabu_ptr + 1) & (TABU_LEN - 1);
                }
            }
        }
        __syncthreads();

        // Step 4: Parallel count update over all affected partner columns c
        if (s_pick_r >= 0) {
            const int r = s_pick_r, col = s_pick_c, ov = s_pick_ov, nv = s_pick_v;
            const uint8_t* row = g_arr + r * k;
            const int c_start = (col < k_f) ? k_f : 0;
            for (int c = c_start + tid; c < k; c += THREADS) {
                if (c == col) continue;
                int pidx = pair_index(c, col, k_f, K_mut);
                int xc = row[c];
                int o_code = (c < col) ? (xc * v + ov) : (ov * v + xc);
                int n_code = (c < col) ? (xc * v + nv) : (nv * v + xc);
                int base = pidx * vv;
                int oidx = base + o_code;
                int nidx = base + n_code;
                uint16_t co = g_cnt[oidx];
                if (co > 0) {
                    co--;
                    g_cnt[oidx] = co;
                    if (co == 0) {
                        int pos = atomicAdd(&s_n_add, 1);
                        if (pos < BUF_CAP) s_add_buf[pos] = oidx;
                    }
                }
                uint16_t cn = g_cnt[nidx];
                if (cn == 0) {
                    int pos = atomicAdd(&s_n_rem, 1);
                    if (pos < BUF_CAP) s_rem_buf[pos] = nidx;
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

    if (k > MAX_K || v < 2 || v > 31) {
        fprintf(stderr, "Unsupported k=%d (max %d) or v=%d (max 31)\n", k, MAX_K, v);
        return 1;
    }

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
        fprintf(stderr, "Bad dimensions: N0=%d k0=%d -> N=%d k=%d\n", N0, k0, N, k);
        return 1;
    }
    if (u_free > k0) u_free = k0;
    if (u_free < 0) u_free = 0;
    int k_f = k0 - u_free;
    int K_mut = k - k_f;
    int num_pairs = K_mut * k_f + (K_mut * (K_mut - 1)) / 2;
    int vv = v * v;
    int ntup = num_pairs * vv;

    // Auto-cap blocks so VRAM stays well under 10 GB
    size_t bytes_per_block = (size_t)N * k * 2 + (size_t)ntup * (2 + 4 + 4);
    int max_blk = (int)((10ULL * 1024 * 1024 * 1024) / std::max<size_t>(1, bytes_per_block));
    if (max_blk < 1) { fprintf(stderr, "Single block needs %.1f GB\n", bytes_per_block / 1e9); return 1; }
    if (blocks > max_blk) blocks = max_blk;

    std::vector<int16_t> h_pair_c1(num_pairs), h_pair_c2(num_pairs);
    for (int c2 = k_f; c2 < k; ++c2) {
        for (int c1 = 0; c1 < c2; ++c1) {
            int idx = pair_index(c1, c2, k_f, K_mut);
            h_pair_c1[idx] = (int16_t)c1;
            h_pair_c2[idx] = (int16_t)c2;
        }
    }

    Ext2Meta meta{N, N0, k, k0, k_f, K_mut, v, vv, num_pairs, ntup};

    uint8_t *d_init, *d_arr_all, *d_best_arr;
    int16_t *d_pair_c1, *d_pair_c2;
    uint16_t *d_cnt_all;
    int32_t *d_miss_all, *d_misspos_all, *d_best_M;
    int *d_found_flag;

    cudaMalloc(&d_init, h_init.size());
    cudaMalloc(&d_pair_c1, num_pairs * sizeof(int16_t));
    cudaMalloc(&d_pair_c2, num_pairs * sizeof(int16_t));
    cudaMalloc(&d_arr_all, (size_t)blocks * N * k);
    cudaMalloc(&d_best_arr, (size_t)blocks * N * k);
    cudaMalloc(&d_cnt_all, (size_t)blocks * ntup * sizeof(uint16_t));
    cudaMalloc(&d_miss_all, (size_t)blocks * ntup * sizeof(int32_t));
    cudaMalloc(&d_misspos_all, (size_t)blocks * ntup * sizeof(int32_t));
    cudaMalloc(&d_best_M, (size_t)blocks * sizeof(int32_t));
    cudaMalloc(&d_found_flag, sizeof(int));

    cudaMemcpy(d_init, h_init.data(), h_init.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pair_c1, h_pair_c1.data(), num_pairs * sizeof(int16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pair_c2, h_pair_c2.data(), num_pairs * sizeof(int16_t), cudaMemcpyHostToDevice);
    cudaMemset(d_found_flag, 0, sizeof(int));

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    ext2_kernel<<<blocks, THREADS>>>(
        meta, d_init, d_pair_c1, d_pair_c2,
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

    printf("EXT2(N=%d<-%d, k=%d<-%d, v=%d, u_free=%d) pairs=%d ntup=%d | blocks=%d steps=%d | time=%.2fs | best_M=%d (block=%d)\n",
           N, N0, k, k0, v, u_free, num_pairs, ntup, blocks, steps, ms / 1000.0f, min_M, best_bid);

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
        printf("SAVED PERFECT EXT2 CA(%d; 2, %d, %d) -> %s\n", N, k, v, out_file);
        return 0;
    }
    return 10;
}
