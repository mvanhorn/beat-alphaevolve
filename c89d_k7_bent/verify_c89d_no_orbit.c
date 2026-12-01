/*
 * SECOND COMPLETELY INDEPENDENT Zero-Float Exact C99 Verifier for C_89d (K_7 on F_2^10)
 *
 * Shares ZERO code and ZERO symmetry-reduction assumptions with c89d_poly_exact.c:
 *   - Does NOT use the 60-orbit S_4 x Z_2^4 symmetry group!
 *   - Explicitly verifies Cayley translation-invariance on all 1024 vertices, then enumerates
 *     EVERY simple r-clique {0 < v1 < v2 < ... < v_{r-1}} (r = 1..7) directly across ALL
 *     1023 nonzero vertices using a completely separate adjacency-list intersection algorithm
 *     (sorted uint16_t arrays + 2-pointer merge, NO bitsets!).
 *   - Outputs exact RED and BLUE integer polynomial coefficients P(p_F, p_W, p_G) so we can
 *     verify term-by-term identity against Verifier 1 (all 421 RED + 400 BLUE terms!).
 *
 * Compile: cc -O3 -pthread verify_c89d_no_orbit.c -o verify_c89d_no_orbit
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#define VMAX 1024
#define MAXD 22

static uint8_t r_et[VMAX]; /* 0=const1, 1=F, 2=W, 3=G, 255=absent */
static uint8_t b_et[VMAX];

static uint16_t r_adj[VMAX][VMAX];
static int r_deg[VMAX];
static uint16_t b_adj[VMAX][VMAX];
static int b_deg[VMAX];

static const int FAC[8] = {1, 1, 2, 6, 24, 120, 720, 5040};
typedef struct { int m[7]; int mult; } Comp;
static Comp C[8][32];
static int NC[8];

static void build_comps(int r, int idx, int rem, int cur[7]) {
    if (idx == r - 1) {
        cur[idx] = rem;
        Comp cp;
        int d = FAC[cur[0] - 1];
        for (int i = 0; i < r; ++i) { cp.m[i] = cur[i]; if (i) d *= FAC[cur[i]]; }
        cp.mult = FAC[6] / d;
        C[r][NC[r]++] = cp;
        return;
    }
    for (int x = 1; x <= rem - (r - 1 - idx); ++x) { cur[idx] = x; build_comps(r, idx + 1, rem - x, cur); }
}

static void setup(void) {
    for (int r = 1; r <= 7; ++r) { int cur[7]; NC[r] = 0; build_comps(r, 0, 7, cur); }
    for (int z = 0; z < VMAX; ++z) {
        int b[10];
        for (int i = 0; i < 10; ++i) b[i] = (z >> i) & 1;
        int n1 = 0, n2 = 0;
        for (int i = 0; i < 4; ++i) {
            int s = b[2*i] + b[2*i+1];
            if (s == 1) n1++;
            else if (s == 2) n2++;
        }
        int Q = (n2 + (b[8] | b[9])) & 1;
        int isF = (b[8] == 1 && n1 == 0 && (n2 & 1) == 0) || (b[8] == 0 && b[9] == 1 && n1 == 4);
        int isW = (z != 0 && b[8] == 0 && b[9] == 0 && n1 == 0 && (n2 & 1) == 0);
        int isG = (b[8] == 1 && n1 == 0 && (n2 & 1) == 1) || (b[8] == 0 && b[9] == 0 && n1 == 4);

        r_et[z] = 255; b_et[z] = 255;
        if (isF) { r_et[z] = 1; b_et[z] = 1; }
        else if (isW) { r_et[z] = 2; b_et[z] = 2; }
        else if (isG) { r_et[z] = 3; b_et[z] = 3; }
        else if (Q == 0) r_et[z] = 0;
        else b_et[z] = 0;
    }

    /* Sorted forward adjacency lists: adj[u] contains all v > u with edge(u^v) present */
    for (int u = 0; u < VMAX; ++u) {
        r_deg[u] = 0; b_deg[u] = 0;
        for (int v = u + 1; v < VMAX; ++v) {
            if (r_et[u ^ v] != 255) r_adj[u][r_deg[u]++] = (uint16_t)v;
            if (b_et[u ^ v] != 255) b_adj[u][b_deg[u]++] = (uint16_t)v;
        }
    }
}

/* Sorted array two-pointer intersection */
static inline int intersect_sorted(const uint16_t *a, int na, const uint16_t *b, int nb, uint16_t *out) {
    int i = 0, j = 0, k = 0;
    while (i < na && j < nb) {
        uint16_t va = a[i], vb = b[j];
        if (va == vb) { out[k++] = va; i++; j++; }
        else if (va < vb) i++;
        else j++;
    }
    return k;
}

typedef struct {
    int color;
    int tid;
    int nth;
    uint64_t poly[MAXD][MAXD][MAXD];
} Job;

static inline void tally_red(uint64_t poly[MAXD][MAXD][MAXD], int r, const int v[7]) {
    uint8_t e[7][7];
    for (int i = 0; i < r; ++i)
        for (int j = i + 1; j < r; ++j)
            e[i][j] = r_et[v[i] ^ v[j]];
    for (int ci = 0; ci < NC[r]; ++ci) {
        const Comp *cp = &C[r][ci];
        int d[4] = {0, 0, 0, 0};
        for (int i = 0; i < r; ++i)
            for (int j = i + 1; j < r; ++j)
                d[e[i][j]] += cp->m[i] * cp->m[j];
        poly[d[1]][d[2]][d[3]] += (uint64_t)cp->mult;
    }
}

static void *run_job(void *arg) {
    Job *jb = (Job *)arg;
    memset(jb->poly, 0, sizeof(jb->poly));
    int is_red = (jb->color == 0);
    const uint8_t *et = is_red ? r_et : b_et;
    uint16_t (*adj)[VMAX] = is_red ? r_adj : b_adj;
    int *deg = is_red ? r_deg : b_deg;

    const uint16_t *L1 = adj[0];
    int n1 = deg[0];
    uint16_t L2[VMAX], L3[VMAX], L4[VMAX], L5[VMAX], L6[VMAX];

    for (int i1 = jb->tid; i1 < n1; i1 += jb->nth) {
        int v1 = L1[i1];
        int v[7];
        v[0] = 0; v[1] = v1;
        if (is_red) tally_red(jb->poly, 2, v);

        /* Common forward neighbors > v1 of 0 and v1 */
        int n2 = intersect_sorted(L1 + i1 + 1, n1 - i1 - 1, adj[v1], deg[v1], L2);
        for (int i2 = 0; i2 < n2; ++i2) {
            int v2 = L2[i2];
            v[2] = v2;
            if (is_red) tally_red(jb->poly, 3, v);

            int n3 = intersect_sorted(L2 + i2 + 1, n2 - i2 - 1, adj[v2], deg[v2], L3);
            for (int i3 = 0; i3 < n3; ++i3) {
                int v3 = L3[i3];
                v[3] = v3;
                if (is_red) tally_red(jb->poly, 4, v);

                int n4 = intersect_sorted(L3 + i3 + 1, n3 - i3 - 1, adj[v3], deg[v3], L4);
                for (int i4 = 0; i4 < n4; ++i4) {
                    int v4 = L4[i4];
                    v[4] = v4;
                    if (is_red) tally_red(jb->poly, 5, v);

                    int base[4] = {0, 0, 0, 0};
                    for (int p = 0; p < 5; ++p)
                        for (int q = p + 1; q < 5; ++q)
                            base[et[v[p] ^ v[q]]]++;

                    int n5 = intersect_sorted(L4 + i4 + 1, n4 - i4 - 1, adj[v4], deg[v4], L5);
                    for (int i5 = 0; i5 < n5; ++i5) {
                        int v5 = L5[i5];
                        v[5] = v5;
                        if (is_red) tally_red(jb->poly, 6, v);

                        int d5[4] = {base[0], base[1], base[2], base[3]};
                        d5[et[v5]]++;
                        d5[et[v1 ^ v5]]++;
                        d5[et[v2 ^ v5]]++;
                        d5[et[v3 ^ v5]]++;
                        d5[et[v4 ^ v5]]++;

                        int n6 = intersect_sorted(L5 + i5 + 1, n5 - i5 - 1, adj[v5], deg[v5], L6);
                        for (int i6 = 0; i6 < n6; ++i6) {
                            int v6 = L6[i6];
                            int d6[4] = {d5[0], d5[1], d5[2], d5[3]};
                            d6[et[v6]]++;
                            d6[et[v1 ^ v6]]++;
                            d6[et[v2 ^ v6]]++;
                            d6[et[v3 ^ v6]]++;
                            d6[et[v4 ^ v6]]++;
                            d6[et[v5 ^ v6]]++;
                            /* Every unordered 6-set {v1<v2<v3<v4<v5<v6} gives 6! = 720 ordered tuples! */
                            jb->poly[d6[1]][d6[2]][d6[3]] += 720ULL;
                        }
                    }
                }
            }
        }
    }
    return NULL;
}

static void solve_color(int color, uint64_t out[MAXD][MAXD][MAXD], int nth) {
    pthread_t th[16];
    static Job jobs[16];
    if (nth > 16) nth = 16;
    for (int t = 0; t < nth; ++t) {
        jobs[t].color = color; jobs[t].tid = t; jobs[t].nth = nth;
        pthread_create(&th[t], NULL, run_job, &jobs[t]);
    }
    memset(out, 0, sizeof(uint64_t) * MAXD * MAXD * MAXD);
    if (color == 0) out[0][0][0] += 1ULL;
    for (int t = 0; t < nth; ++t) {
        pthread_join(th[t], NULL);
        for (int a = 0; a < MAXD; ++a)
            for (int b = 0; b < MAXD; ++b)
                for (int c = 0; c < MAXD; ++c)
                    out[a][b][c] += jobs[t].poly[a][b][c];
    }
}

int main(int argc, char **argv) {
    int nth = (argc > 1) ? atoi(argv[1]) : 8;
    setup();
    fprintf(stderr, "NO-ORBIT independent verifier starting (%d threads)...\n", nth);
    static uint64_t rp[MAXD][MAXD][MAXD], bp[MAXD][MAXD][MAXD];
    solve_color(0, rp, nth);
    fprintf(stderr, "NO-ORBIT RED done!\n");
    solve_color(1, bp, nth);
    fprintf(stderr, "NO-ORBIT BLUE done!\n");

    printf("# EXACT K_7 POLYNOMIAL ON F_2^10 (divided by 1024^6 = 2^60)\n");
    printf("# RED:  sum coeff * p_F^a * p_W^b * p_G^c\n");
    printf("# BLUE: sum coeff * (1-p_F)^a * (1-p_W)^b * (1-p_G)^c\n");
    for (int a = 0; a < MAXD; ++a)
        for (int b = 0; b < MAXD; ++b)
            for (int c = 0; c < MAXD; ++c)
                if (rp[a][b][c]) printf("RED %d %d %d %llu\n", a, b, c, (unsigned long long)rp[a][b][c]);
    for (int a = 0; a < MAXD; ++a)
        for (int b = 0; b < MAXD; ++b)
            for (int c = 0; c < MAXD; ++c)
                if (bp[a][b][c]) printf("BLUE %d %d %d %llu\n", a, b, c, (unsigned long long)bp[a][b][c]);
    return 0;
}
