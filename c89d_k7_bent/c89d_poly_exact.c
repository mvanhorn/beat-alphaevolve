/*
 * Exact Zero-Float C99 3-Variable Polynomial Counter for C_89d (K_7 Ramsey Multiplicity)
 * on F_2^10 (1024 blocks) with fractional densities (p_F, p_W, p_G) on:
 *   F (32 offsets, Q=1): (b8==1 && n1==0 && n2%2==0) || (b8==0 && b9==1 && n1==4)
 *   W ( 7 offsets, Q=0): (z!=0 && b8==0 && b9==0 && n1==0 && n2%2==0)
 *   G (32 offsets, Q=0): (b8==1 && n1==0 && n2%2==1) || (b8==0 && b9==0 && n1==4)
 *
 * All other Q=0 offsets (including z=0) have q(z)=1; all other Q=1 offsets have q(z)=0.
 *
 * Uses the exact 384-element automorphism group (S_4 x Z_2^4 permuting the 4 pairs of bits
 * (z_{2i}, z_{2i+1})) which preserves Q, F, W, G identically and partitions F_2^10 into 60 orbits.
 *
 * Counts exact homomorphism K_7 tuples (v0=0, v1, v2, v3, v4, v5, v6) in the support of RED
 * (weights in {1, p_F, p_W, p_G}) and BLUE (weights in {1, 1-p_F, 1-p_W, 1-p_G}).
 *
 * IMPORTANT: In a graphon step-function homomorphism sum:
 *   t(K_7, w) = (1 / 1024^6) * sum_{v1..v6 in F_2^10} prod_{0<=i<j<=6} w(v_i ^ v_j)
 * Vertices v_i CAN repeat (self-loops w(0)=1 for RED, w(0)=0 for BLUE)!
 * To handle repeated vertices cleanly AND fast:
 *   - For BLUE: w(0) = 0, so all 7 vertices MUST be strictly distinct! We simply enumerate
 *     unordered 6-subsets {v1 < v2 < v3 < v4 < v5 < v6} in N_blue(0), multiply by 6! = 720
 *     (or fix v1 by orbit, enumerate v2 < v3 < v4 < v5 < v6 in N(0) & N(v1), multiply by 5! = 120 * |orbit|)!
 *   - For RED: w(0) = 1, so vertices CAN repeat! Every ordered 7-tuple (0, v1..v6) has a unique
 *     set of distinct vertices S = {0} U {u1 < u2 < ... < u_{r-1}} of size r in {1..7}, with
 *     Stirling/multinomial multiplicity M(r) = number of surjections {0..6} -> {0..r-1} with f(0)=0!
 *     Wait: even simpler! In a tuple (v0=0, v1..v6) with repeated vertices, the exponent of p_F, p_W, p_G
 *     depends on the MULTIPLICITIES m_0 >= 1, m_1 >= 1, ..., m_{r-1} >= 1 (sum m_i = 7):
 *     Each edge {u_i, u_j} appears m_i * m_j times in K_7!
 *     And the number of ordered (v1..v6) realizing a given labeled multiset (0^m0, u1^m1, ..., u_{r-1}^m_{r-1})
 *     is exact multinomial 6! / ((m_0 - 1)! m_1! ... m_{r-1}!)!
 *     So we enumerate ALL simple cliques of size r = 1..7 containing 0 (r=1..6 is instant; r=7 uses
 *     60-orbit bitset recursion!), and for each simple clique of size r, loop over all compositions
 *     (m_0, ..., m_{r-1}) summing to 7 (there are only C(6, r-1) <= 20 compositions!)!
 *
 * Compile: cc -O3 -pthread c89d_poly_exact.c -o c89d_poly_exact
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#define N 1024
#define WORDS 16
#define MAXD 22

/* Edge types: 0=const(1), 1=F, 2=W, 3=G */
static uint8_t red_type[N];   /* 255 if 0, else 0..3 */
static uint8_t blue_type[N];  /* 255 if 0, else 0..3 */

static uint64_t red_adj[N][WORDS];
static uint64_t blue_adj[N][WORDS];

typedef struct {
    int rep;
    int size;
} Orbit;

static Orbit orbits[64];
static int n_orbits = 0;

static void init_graph(void) {
    int seen_key[64];
    int n_seen = 0;
    int orb_sz[64] = {0};
    int orb_rep[64] = {0};

    memset(red_type, 255, sizeof(red_type));
    memset(blue_type, 255, sizeof(blue_type));
    memset(red_adj, 0, sizeof(red_adj));
    memset(blue_adj, 0, sizeof(blue_adj));

    for (int z = 0; z < N; ++z) {
        int n1 = 0, n2 = 0;
        for (int i = 0; i < 4; ++i) {
            int a = (z >> (2 * i)) & 1;
            int b = (z >> (2 * i + 1)) & 1;
            if (a + b == 1) n1++;
            else if (a == 1 && b == 1) n2++;
        }
        int b8 = (z >> 8) & 1;
        int b9 = (z >> 9) & 1;
        int qz = (n2 + (b8 | b9)) & 1;
        int in_F = (b8 == 1 && n1 == 0 && (n2 % 2 == 0)) || (b8 == 0 && b9 == 1 && n1 == 4);
        int in_W = (z != 0 && b8 == 0 && b9 == 0 && n1 == 0 && (n2 % 2 == 0));
        int in_G = (b8 == 1 && n1 == 0 && (n2 % 2 == 1)) || (b8 == 0 && b9 == 0 && n1 == 4);

        if (in_F) {
            red_type[z] = 1;
            blue_type[z] = 1;
        } else if (in_W) {
            red_type[z] = 2;
            blue_type[z] = 2;
        } else if (in_G) {
            red_type[z] = 3;
            blue_type[z] = 3;
        } else if (qz == 0) {
            red_type[z] = 0; /* red = 1, blue = 0 */
        } else {
            blue_type[z] = 0; /* red = 0, blue = 1 */
        }

        if (z != 0) {
            int key = ((n1 * 5 + n2) << 2) | (b8 << 1) | b9;
            int idx = -1;
            for (int k = 0; k < n_seen; ++k) if (seen_key[k] == key) { idx = k; break; }
            if (idx < 0) {
                idx = n_seen++;
                seen_key[idx] = key;
                orb_rep[idx] = z;
                orb_sz[idx] = 0;
            }
            orb_sz[idx]++;
        }
    }
    n_orbits = n_seen;
    for (int i = 0; i < n_orbits; ++i) {
        orbits[i].rep = orb_rep[i];
        orbits[i].size = orb_sz[i];
    }

    for (int x = 0; x < N; ++x) {
        for (int y = 0; y < N; ++y) {
            if (x == y) continue;
            int z = x ^ y;
            if (red_type[z] != 255) red_adj[x][y >> 6] |= (1ULL << (y & 63));
            if (blue_type[z] != 255) blue_adj[x][y >> 6] |= (1ULL << (y & 63));
        }
    }
}

/* Factorial table */
static const int FACT[8] = {1, 1, 2, 6, 24, 120, 720, 5040};

/* Precomputed compositions of 7 into r positive parts (r=1..7) */
typedef struct {
    int m[7];
    int mult; /* 6! / ((m[0]-1)! * m[1]! * ... * m[r-1]!) */
} Comp;

static Comp comps[8][32];
static int n_comps[8] = {0};

static void gen_comps_rec(int r, int pos, int rem, int cur[7]) {
    if (pos == r - 1) {
        cur[pos] = rem;
        Comp c;
        int denom = FACT[cur[0] - 1];
        for (int i = 0; i < r; ++i) {
            c.m[i] = cur[i];
            if (i > 0) denom *= FACT[cur[i]];
        }
        c.mult = FACT[6] / denom;
        comps[r][n_comps[r]++] = c;
        return;
    }
    int max_v = rem - (r - 1 - pos);
    for (int v = 1; v <= max_v; ++v) {
        cur[pos] = v;
        gen_comps_rec(r, pos + 1, rem - v, cur);
    }
}

static void init_comps(void) {
    for (int r = 1; r <= 7; ++r) {
        int cur[7];
        gen_comps_rec(r, 0, 7, cur);
    }
}

/* Record a simple clique of size r (v[0]=0, v[1..r-1] distinct, with v[1] fixed from an orbit of size orb_sz,
 * and v[2] < v[3] < ... < v[r-1] strictly increasing so multiplicity for ordering v[2..r-1] is (r-2)!).
 * WAIT: careful! When v[1] is fixed by orbit, and v[2..r-1] are ANY distinct vertices != v[1],
 * ordering v[2] < v[3] < ... < v[r-1] counts each UNORDERED set {v[2],...,v[r-1]} once!
 * Wait: for r=7 with distinct vertices (all m_i = 1), the number of ordered (v2..v6) is 5! = 120,
 * and for each orbit rep v1, multiplying by orb_sz * 120 counts EVERY ordered (v1..v6) EXACTLY ONCE!
 * What about r < 7 (RED with repeated vertices)?
 * Fix the FIRST distinct nonzero vertex u_1 (which can be chosen in orb_sz ways by orbit symmetry),
 * wait: if u_1 is chosen as an arbitrary element of {u_1, ..., u_{r-1}}, then each unordered (r-1)-set
 * {u_1, ..., u_{r-1}} is hit (r-1) times when u_1 varies over all N-1 vertices!
 * Even cleaner: for a given simple clique {0, u_1, ..., u_{r-1}} with u_1 fixed from orbit (weight orb_sz)
 * and u_2 < u_3 < ... < u_{r-1} (excluding u_1):
 *   Every UNORDERED (r-1)-set S = {u_1, ..., u_{r-1}} has (r-1) choices for which element is picked as u_1!
 *   And for a given unordered set S of size r-1, how many ORDERED 6-tuples (v1..v6) have support {0} U S?
 *   Sum over ALL compositions (m_0, m_1, ..., m_{r-1}) with sum=7 of:
 *     (6! / ((m_0 - 1)! m_1! ... m_{r-1}!))  applied to each of the (r-1)! permutations of (u_1..u_{r-1})
 *     DIVIDED by (r-1)!? Wait: NO! If we assign m_1 to u_1, m_2 to u_2, ..., m_{r-1} to u_{r-1} directly,
 *     then summing over ALL compositions (m_0, m_1, ..., m_{r-1}) ALREADY sums over all permutations of the
 *     multiset of exponents on (u_1, ..., u_{r-1})!!
 *     WAIT: let's double check with r = 3 (S = {u_1, u_2})!
 *     Suppose u_1 = A, u_2 = B.
 *     Compositions of 7 into 3 parts assign (m_0, m_1, m_2) to (0, A, B):
 *       e.g., (m_0=1, m_1=2, m_2=4) gives 6!/(0!2!4!) = 15 tuples with two A's and four B's,
 *       AND (m_0=1, m_1=4, m_2=2) gives 15 tuples with four A's and two B's!
 *     So summing over ALL compositions counts EVERY ordered 6-tuple with support {0, A, B} EXACTLY ONCE
 *     for the UNORDERED pair {A, B}!
 *     And since picking u_1 in orbit (size orb_sz) and u_2 < ... < u_{r-1} (excluding u_1) hits each
 *     unordered (r-1)-set S EXACTLY (r-1) times (once for each choice of u_1 in S),
 *     Wait: we want exact integer arithmetic with NO division by (r-1)!
 *     EASY!! Simply scale the final r-clique contribution by 1/(r-1) — wait: for r=2..7,
 *     divide orb_sz? No, just accumulate per-r table `cnt_r[r][a][b][c]`, then verify `cnt_r[r][a][b][c] % (r-1) == 0`
 *     and divide by (r-1) EXACTLY at the end!!
 *     AND for r = 1 (all 7 vertices equal to 0): 1 tuple (0,0,0,0,0,0,0) with (a=0,b=0,c=0)!
 *
 * LET'S DOUBLE CHECK THIS FORMULA!
 *   For r = 7: every unordered 6-set S is hit 6 times (once per choice of u_1 in S).
 *   For r = 7, the only composition is (1,1,1,1,1,1,1), whose mult is 6! = 720.
 *   Multiplying by 720 and dividing by (r-1) = 6 gives 720 / 6 = 120 = 5! — EXACTLY 5! * orb_sz!!
 *   For r = 2: S = {u_1} is hit 1 time (r-1 = 1), compositions (m0, m1) with m0+m1=7 give sum C(6, m1) = 2^6 - 1 = 63
 *   tuples with at least one u_1! Exact!!
 *   AND checking `total % (r-1) == 0` for every (r, a, b, c) is a built-in algebraic consistency check!
 */

typedef struct {
    int color; /* 0 = RED (allow repeats r=1..7), 1 = BLUE (distinct r=7 only) */
    int orb_start;
    int orb_end;
    /* cnt[r][a][b][c] where r in 1..7, a+b+c <= 21 */
    uint64_t cnt[8][MAXD][MAXD][MAXD];
} ThreadArg;

static inline void add_clique_red(uint64_t cnt[8][MAXD][MAXD][MAXD], int r, const int v[7], int weight_orb) {
    /* Compute edge types e[i][j] for 0 <= i < j < r */
    uint8_t et[7][7];
    for (int i = 0; i < r; ++i) {
        for (int j = i + 1; j < r; ++j) {
            et[i][j] = red_type[v[i] ^ v[j]];
        }
    }
    int nc = n_comps[r];
    for (int ci = 0; ci < nc; ++ci) {
        const Comp *cp = &comps[r][ci];
        int deg[4] = {0, 0, 0, 0};
        for (int i = 0; i < r; ++i) {
            int mi = cp->m[i];
            for (int j = i + 1; j < r; ++j) {
                deg[et[i][j]] += mi * cp->m[j];
            }
        }
        cnt[r][deg[1]][deg[2]][deg[3]] += (uint64_t)weight_orb * (uint64_t)cp->mult;
    }
}

/* Fast bitset extraction */
static inline int extract_bits(const uint64_t bs[WORDS], int out[N]) {
    int n = 0;
    for (int w = 0; w < WORDS; ++w) {
        uint64_t x = bs[w];
        while (x) {
            int b = __builtin_ctzll(x);
            out[n++] = (w << 6) | b;
            x &= x - 1;
        }
    }
    return n;
}

static inline void intersect_after(const uint64_t a[WORDS], const uint64_t b[WORDS], int min_v, uint64_t out[WORDS]) {
    int w0 = min_v >> 6;
    for (int w = 0; w < w0; ++w) out[w] = 0;
    if (w0 < WORDS) {
        uint64_t mask = (~0ULL) << (min_v & 63);
        out[w0] = a[w0] & b[w0] & mask;
        for (int w = w0 + 1; w < WORDS; ++w) out[w] = a[w] & b[w];
    }
}

static void *worker(void *arg) {
    ThreadArg *ta = (ThreadArg *)arg;
    memset(ta->cnt, 0, sizeof(ta->cnt));
    const uint8_t *etype = (ta->color == 0) ? red_type : blue_type;
    uint64_t (*adj)[WORDS] = (ta->color == 0) ? red_adj : blue_adj;
    int is_red = (ta->color == 0);

    for (int oi = ta->orb_start; oi < ta->orb_end; ++oi) {
        int v1 = orbits[oi].rep;
        int osz = orbits[oi].size;
        if (etype[v1] == 255) continue;

        int v[7];
        v[0] = 0;
        v[1] = v1;
        if (is_red) add_clique_red(ta->cnt, 2, v, osz);

        /* Common neighbors of 0 and v1 (all vertices > 0, != v1) */
        uint64_t c2[WORDS];
        for (int w = 0; w < WORDS; ++w) c2[w] = adj[0][w] & adj[v1][w];
        c2[0] &= ~1ULL;
        c2[v1 >> 6] &= ~(1ULL << (v1 & 63));

        int list2[N];
        int n2 = extract_bits(c2, list2);

        for (int i2 = 0; i2 < n2; ++i2) {
            int v2 = list2[i2];
            v[2] = v2;
            if (is_red) add_clique_red(ta->cnt, 3, v, osz);

            uint64_t c3[WORDS];
            intersect_after(c2, adj[v2], v2 + 1, c3);
            int list3[N];
            int n3 = extract_bits(c3, list3);

            for (int i3 = 0; i3 < n3; ++i3) {
                int v3 = list3[i3];
                v[3] = v3;
                if (is_red) add_clique_red(ta->cnt, 4, v, osz);

                uint64_t c4[WORDS];
                intersect_after(c3, adj[v3], v3 + 1, c4);
                int list4[N];
                int n4 = extract_bits(c4, list4);

                for (int i4 = 0; i4 < n4; ++i4) {
                    int v4 = list4[i4];
                    v[4] = v4;
                    if (is_red) add_clique_red(ta->cnt, 5, v, osz);

                    uint64_t c5[WORDS];
                    intersect_after(c4, adj[v4], v4 + 1, c5);
                    int list5[N];
                    int n5 = extract_bits(c5, list5);

                    /* Precompute edge type counts for the 5-clique (v0..v4) for fast r=7! */
                    int base_d[4] = {0, 0, 0, 0};
                    for (int p = 0; p < 5; ++p)
                        for (int q = p + 1; q < 5; ++q)
                            base_d[etype[v[p] ^ v[q]]]++;

                    for (int i5 = 0; i5 < n5; ++i5) {
                        int v5 = list5[i5];
                        v[5] = v5;
                        if (is_red) add_clique_red(ta->cnt, 6, v, osz);

                        int d5[4] = {base_d[0], base_d[1], base_d[2], base_d[3]};
                        d5[etype[v5]]++;
                        d5[etype[v1 ^ v5]]++;
                        d5[etype[v2 ^ v5]]++;
                        d5[etype[v3 ^ v5]]++;
                        d5[etype[v4 ^ v5]]++;

                        uint64_t c6[WORDS];
                        intersect_after(c5, adj[v5], v5 + 1, c6);
                        int w0 = (v5 + 1) >> 6;
                        for (int w = w0; w < WORDS; ++w) {
                            uint64_t x = c6[w];
                            while (x) {
                                int b = __builtin_ctzll(x);
                                int v6 = (w << 6) | b;
                                x &= x - 1;
                                int d6[4] = {d5[0], d5[1], d5[2], d5[3]};
                                d6[etype[v6]]++;
                                d6[etype[v1 ^ v6]]++;
                                d6[etype[v2 ^ v6]]++;
                                d6[etype[v3 ^ v6]]++;
                                d6[etype[v4 ^ v6]]++;
                                d6[etype[v5 ^ v6]]++;
                                /* For r=7, mult=720; divide by (r-1)=6 -> 120! */
                                ta->cnt[7][d6[1]][d6[2]][d6[3]] += (uint64_t)osz * 720ULL;
                            }
                        }
                    }
                }
            }
        }
    }
    return NULL;
}

static void run_color(int color, uint64_t out_poly[MAXD][MAXD][MAXD], int nthreads) {
    pthread_t th[16];
    static ThreadArg args[16];
    static uint64_t tot[8][MAXD][MAXD][MAXD];
    if (nthreads > 16) nthreads = 16;
    for (int t = 0; t < nthreads; ++t) {
        args[t].color = color;
        args[t].orb_start = (n_orbits * t) / nthreads;
        args[t].orb_end = (n_orbits * (t + 1)) / nthreads;
        pthread_create(&th[t], NULL, worker, &args[t]);
    }
    memset(tot, 0, sizeof(tot));
    for (int t = 0; t < nthreads; ++t) {
        pthread_join(th[t], NULL);
        for (int r = 1; r <= 7; ++r)
            for (int a = 0; a < MAXD; ++a)
                for (int b = 0; b < MAXD; ++b)
                    for (int c = 0; c < MAXD; ++c)
                        tot[r][a][b][c] += args[t].cnt[r][a][b][c];
    }
    memset(out_poly, 0, sizeof(uint64_t) * MAXD * MAXD * MAXD);
    if (color == 0) out_poly[0][0][0] += 1ULL; /* r=1: (0,0,0,0,0,0,0) */
    for (int r = 2; r <= 7; ++r) {
        for (int a = 0; a < MAXD; ++a) {
            for (int b = 0; b < MAXD; ++b) {
                for (int c = 0; c < MAXD; ++c) {
                    uint64_t val = tot[r][a][b][c];
                    if (val == 0) continue;
                    if (val % (uint64_t)(r - 1) != 0) {
                        fprintf(stderr, "FATAL DIVISIBILITY BUG color=%d r=%d (%d,%d,%d) val=%llu\n",
                                color, r, a, b, c, (unsigned long long)val);
                        exit(2);
                    }
                    out_poly[a][b][c] += val / (uint64_t)(r - 1);
                }
            }
        }
    }
}

int main(int argc, char **argv) {
    int nthreads = (argc > 1) ? atoi(argv[1]) : 8;
    init_graph();
    init_comps();
    fprintf(stderr, "Orbits: %d | Running exact K_7 polynomial extraction with %d threads...\n", n_orbits, nthreads);

    uint64_t red_poly[MAXD][MAXD][MAXD];
    uint64_t blue_poly[MAXD][MAXD][MAXD];
    run_color(0, red_poly, nthreads);
    fprintf(stderr, "RED done!\n");
    run_color(1, blue_poly, nthreads);
    fprintf(stderr, "BLUE done!\n");

    /* Print exact integer polynomial coefficients: COLOR a b c coeff */
    printf("# EXACT K_7 POLYNOMIAL ON F_2^10 (divided by 1024^6 = 2^60)\n");
    printf("# RED:  sum coeff * p_F^a * p_W^b * p_G^c\n");
    printf("# BLUE: sum coeff * (1-p_F)^a * (1-p_W)^b * (1-p_G)^c\n");
    int n_red = 0, n_blue = 0;
    for (int a = 0; a < MAXD; ++a)
        for (int b = 0; b < MAXD; ++b)
            for (int c = 0; c < MAXD; ++c)
                if (red_poly[a][b][c]) {
                    printf("RED %d %d %d %llu\n", a, b, c, (unsigned long long)red_poly[a][b][c]);
                    n_red++;
                }
    for (int a = 0; a < MAXD; ++a)
        for (int b = 0; b < MAXD; ++b)
            for (int c = 0; c < MAXD; ++c)
                if (blue_poly[a][b][c]) {
                    printf("BLUE %d %d %d %llu\n", a, b, c, (unsigned long long)blue_poly[a][b][c]);
                    n_blue++;
                }
    fprintf(stderr, "Total nonzero terms: RED=%d BLUE=%d\n", n_red, n_blue);
    return 0;
}
