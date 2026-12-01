/*
 * Zero-dependency C99 Exact Integer Verifier for C_1a (Nonnegative Sidon Autocorrelation Constant)
 * via 3-Prime 60-bit Number-Theoretic Transform (NTT) + Exact Garner CRT + Direct O(N) Knot Check.
 *
 * Primes (all 60-bit, divisible by 2^25 -> supports L up to 2^25 = 33,554,432, N up to 16,777,216):
 *   P1 = 1152921504204193793 = 34359738356 * 2^25 + 1  (g = 3)
 *   P2 = 1152921503432441857 = 34359738333 * 2^25 + 1  (g = 5)
 *   P3 = 1152921501620502529 = 34359738279 * 2^25 + 1  (g = 7)
 * Product P1 * P2 * P3 > 2^179 (covers |c_m| up to 2^178; for |v_i| <= 2^56, N <= 16M, |c_m| < 2^137).
 *
 * Compile: cc -O3 -std=c99 verify_c1d_ntt.c -o verify_c1d_ntt
 * Usage:   ./verify_c1d_ntt <raw_int64_le_file>
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef unsigned __int128 u128;
typedef __int128 i128;

static const uint64_t PRIMES[3] = {
    1152921504204193793ULL,
    1152921503432441857ULL,
    1152921501620502529ULL,
};
static const uint64_t ROOTS[3] = {3ULL, 5ULL, 7ULL};

static inline uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t p) {
    return (uint64_t)(((u128)a * (u128)b) % p);
}

static uint64_t pow_mod(uint64_t a, uint64_t e, uint64_t p) {
    uint64_t r = 1;
    a %= p;
    while (e > 0) {
        if (e & 1ULL) r = mul_mod(r, a, p);
        a = mul_mod(a, a, p);
        e >>= 1;
    }
    return r;
}

static void ntt(uint64_t *a, size_t n, uint64_t p, uint64_t g, int invert) {
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            uint64_t tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
        }
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        uint64_t wlen = pow_mod(g, (p - 1) / len, p);
        if (invert) wlen = pow_mod(wlen, p - 2, p);
        size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            uint64_t w = 1;
            for (size_t j = 0; j < half; ++j) {
                uint64_t u = a[i + j];
                uint64_t v = mul_mod(a[i + j + half], w, p);
                uint64_t s = u + v;
                if (s >= p) s -= p;
                uint64_t d = (u >= v) ? (u - v) : (u + p - v);
                a[i + j] = s;
                a[i + j + half] = d;
                w = mul_mod(w, wlen, p);
            }
        }
    }
    if (invert) {
        uint64_t inv_n = pow_mod((uint64_t)n, p - 2, p);
        for (size_t i = 0; i < n; ++i) a[i] = mul_mod(a[i], inv_n, p);
    }
}

/* 192-bit unsigned integer (3 x 64-bit limbs, little-endian) for exact CRT */
typedef struct { uint64_t w[3]; } u192;

static inline u192 u192_from_u64(uint64_t x) { u192 r = {{x, 0, 0}}; return r; }

static inline int u192_cmp(u192 a, u192 b) {
    for (int i = 2; i >= 0; --i) {
        if (a.w[i] != b.w[i]) return (a.w[i] > b.w[i]) ? 1 : -1;
    }
    return 0;
}

static inline u192 u192_add(u192 a, u192 b) {
    u192 r;
    u128 s = (u128)a.w[0] + b.w[0];
    r.w[0] = (uint64_t)s;
    s = (s >> 64) + a.w[1] + b.w[1];
    r.w[1] = (uint64_t)s;
    s = (s >> 64) + a.w[2] + b.w[2];
    r.w[2] = (uint64_t)s;
    return r;
}

static inline u192 u192_sub(u192 a, u192 b) {
    u192 r;
    u128 borrow = 0;
    for (int i = 0; i < 3; ++i) {
        u128 ai = a.w[i];
        u128 bi = (u128)b.w[i] + borrow;
        if (ai >= bi) {
            r.w[i] = (uint64_t)(ai - bi);
            borrow = 0;
        } else {
            r.w[i] = (uint64_t)((((u128)1) << 64) + ai - bi);
            borrow = 1;
        }
    }
    return r;
}

static inline u192 u192_mul_u64(u192 a, uint64_t b) {
    u192 r;
    u128 p = (u128)a.w[0] * b;
    r.w[0] = (uint64_t)p;
    p = (p >> 64) + (u128)a.w[1] * b;
    r.w[1] = (uint64_t)p;
    p = (p >> 64) + (u128)a.w[2] * b;
    r.w[2] = (uint64_t)p;
    return r;
}

static void u192_to_dec(u192 x, char *buf) {
    char tmp[80];
    int n = 0;
    while (x.w[0] || x.w[1] || x.w[2]) {
        u128 rem = 0;
        for (int i = 2; i >= 0; --i) {
            u128 cur = (rem << 64) | x.w[i];
            x.w[i] = (uint64_t)(cur / 10);
            rem = cur % 10;
        }
        tmp[n++] = (char)('0' + (int)rem);
    }
    if (n == 0) tmp[n++] = '0';
    for (int i = 0; i < n; ++i) buf[i] = tmp[n - 1 - i];
    buf[n] = '\0';
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <raw_int64_le_file>\n", argv[0]);
        return 1;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return 1; }
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz <= 0 || (fsz % 8) != 0) {
        fprintf(stderr, "Invalid int64 binary file size: %ld\n", fsz);
        fclose(f);
        return 1;
    }
    size_t N = (size_t)(fsz / 8);
    int64_t *v = (int64_t *)malloc(N * sizeof(int64_t));
    if (!v || fread(v, sizeof(int64_t), N, f) != N) {
        fprintf(stderr, "Read failed\n");
        fclose(f);
        return 1;
    }
    fclose(f);

    size_t M = 2 * N - 1;
    size_t L = 1;
    while (L < M) L <<= 1;
    if (L > (1ULL << 25)) {
        fprintf(stderr, "L=%zu exceeds 2^25 NTT limit\n", L);
        return 1;
    }

    i128 S = 0;
    uint64_t max_abs_v = 0;
    size_t n_zero = 0;
    for (size_t i = 0; i < N; ++i) {
        if (v[i] < 0) {
            fprintf(stderr, "FATAL: negative weight v[%zu]=%lld violates C_1a nonnegativity!\n", i, (long long)v[i]);
            free(v);
            return 3;
        }
        if (v[i] == 0) n_zero++;
        S += (i128)v[i];
        uint64_t av = (v[i] < 0) ? (uint64_t)(-(i128)v[i]) : (uint64_t)v[i];
        if (av > max_abs_v) max_abs_v = av;
    }
    if (S == 0) { fprintf(stderr, "Zero sum S=0 rejected\n"); return 1; }

    uint64_t *res[3];
    for (int k = 0; k < 3; ++k) {
        uint64_t p = PRIMES[k];
        uint64_t *a = (uint64_t *)calloc(L, sizeof(uint64_t));
        if (!a) { fprintf(stderr, "OOM\n"); return 1; }
        for (size_t i = 0; i < N; ++i) {
            int64_t xi = v[i];
            int64_t r = xi % (int64_t)p;
            a[i] = (r < 0) ? (uint64_t)(r + (int64_t)p) : (uint64_t)r;
        }
        ntt(a, L, p, ROOTS[k], 0);
        for (size_t i = 0; i < L; ++i) a[i] = mul_mod(a[i], a[i], p);
        ntt(a, L, p, ROOTS[k], 1);
        res[k] = a;
    }

    /* Precompute Garner CRT constants */
    uint64_t p1 = PRIMES[0], p2 = PRIMES[1], p3 = PRIMES[2];
    uint64_t inv_p1_p2 = pow_mod(p1 % p2, p2 - 2, p2);
    uint64_t p1p2_mod_p3 = mul_mod(p1 % p3, p2 % p3, p3);
    uint64_t inv_p1p2_p3 = pow_mod(p1p2_mod_p3, p3 - 2, p3);

    u192 u_p1 = u192_from_u64(p1);
    u192 u_p1p2 = u192_mul_u64(u_p1, p2);
    u192 u_P = u192_mul_u64(u_p1p2, p3);
    /* half_P = u_P / 2 */
    u192 half_P = u_P;
    half_P.w[0] = (half_P.w[0] >> 1) | (half_P.w[1] << 63);
    half_P.w[1] = (half_P.w[1] >> 1) | (half_P.w[2] << 63);
    half_P.w[2] >>= 1;

    u192 best_abs = {{0, 0, 0}};
    size_t best_m = 0;
    int best_sign = 1;

    for (size_t m = 0; m < M; ++m) {
        uint64_t r1 = res[0][m];
        uint64_t r2 = res[1][m];
        uint64_t r3 = res[2][m];

        uint64_t r1_m2 = r1 % p2;
        uint64_t d2 = (r2 >= r1_m2) ? (r2 - r1_m2) : (r2 + p2 - r1_m2);
        uint64_t k2 = mul_mod(d2, inv_p1_p2, p2);

        uint64_t cur_m3 = (r1 % p3 + mul_mod(k2 % p3, p1 % p3, p3)) % p3;
        uint64_t d3 = (r3 >= cur_m3) ? (r3 - cur_m3) : (r3 + p3 - cur_m3);
        uint64_t k3 = mul_mod(d3, inv_p1p2_p3, p3);

        u192 x = u192_add(u192_from_u64(r1), u192_mul_u64(u_p1, k2));
        x = u192_add(x, u192_mul_u64(u_p1p2, k3));

        int sign = 1;
        u192 ax = x;
        if (u192_cmp(x, half_P) > 0) {
            ax = u192_sub(u_P, x);
            sign = -1;
        }
        if (u192_cmp(ax, best_abs) > 0) {
            best_abs = ax;
            best_m = m;
            best_sign = sign;
        }
    }

    /* Direct O(N) integer check at winning knot best_m */
    size_t i_lo = (best_m >= N) ? (best_m - N + 1) : 0;
    size_t i_hi = (best_m < N) ? best_m : (N - 1);
    u192 pos_sum = {{0, 0, 0}}, neg_sum = {{0, 0, 0}};
    for (size_t i = i_lo; i <= i_hi; ++i) {
        i128 prod = (i128)v[i] * (i128)v[best_m - i];
        if (prod >= 0) {
            u128 ap = (u128)prod;
            u192 t = {{(uint64_t)ap, (uint64_t)(ap >> 64), 0}};
            pos_sum = u192_add(pos_sum, t);
        } else {
            u128 ap = (u128)(-prod);
            u192 t = {{(uint64_t)ap, (uint64_t)(ap >> 64), 0}};
            neg_sum = u192_add(neg_sum, t);
        }
    }
    int dir_sign = (u192_cmp(pos_sum, neg_sum) >= 0) ? 1 : -1;
    u192 dir_abs = (dir_sign >= 0) ? u192_sub(pos_sum, neg_sum) : u192_sub(neg_sum, pos_sum);
    if (u192_cmp(dir_abs, best_abs) != 0 || dir_sign != best_sign) {
        fprintf(stderr, "FATAL MISMATCH between NTT/CRT and direct O(N) sum at m=%zu!\n", best_m);
        return 2;
    }

    /* Print exact values for Python exact Fraction reduction */
    char buf_c[80], buf_s[80];
    u192_to_dec(best_abs, buf_c);
    u128 abs_S = (S < 0) ? (u128)(-S) : (u128)S;
    u192 uS = {{(uint64_t)abs_S, (uint64_t)(abs_S >> 64), 0}};
    u192_to_dec(uS, buf_s);

    printf("N=%zu\n", N);
    printf("max_abs_v=%llu\n", (unsigned long long)max_abs_v);
    printf("n_zero=%zu\n", n_zero);
    printf("nonnegative=PASS\n");
    printf("S=%s%s\n", (S < 0 ? "-" : ""), buf_s);
    printf("best_m=%zu\n", best_m);
    printf("best_sign=%d\n", best_sign);
    printf("best_abs_c=%s\n", buf_c);
    printf("direct_check=PASS\n");

    for (int k = 0; k < 3; ++k) free(res[k]);
    free(v);
    return 0;
}
