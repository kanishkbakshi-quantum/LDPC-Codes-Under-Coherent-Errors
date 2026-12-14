/* B2: fast exact enumeration of the rotated-surface sector sums.
 *
 *   gamma_d    = 2^-(d+1) sum_s |W_w(s)|^2
 *   gamma_tw,d = 2^-(d+1) sum_s |W_w(s)|
 *
 * with W_w(s) = { S = L \ T : L a weight-d same-axis logical, T subset L,
 *                 |T| = w-1, syndrome(T) = s },  w = (d+1)/2.
 *
 * Two structural facts are used (both verified against the Python reference
 * for d = 3,5,7,9 in dev_scratch):
 *   (1) the weight-d X logicals of the rotated surface code are exactly the
 *       paths with one cell per row and |dc| <= 1 between consecutive rows
 *       whose syndrome is trivial;
 *   (2) syndrome(S) = syndrome(T) because L has trivial syndrome, so the
 *       sector label is determined by S alone.
 *
 * S has w cells in w distinct rows, so it is encoded as w bytes (cell index
 * r*D+c < 225 for d <= 15), i.e. one uint64 key.  Distinct S are deduped in
 * an open-addressing hash set; the per-sector counts live in a second map.
 *
 * Usage: b2_fast <d>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

static int D, N, W, NCHK, NWQ, NWS;
static uint64_t *xchk;   /* NCHK * NWQ : Z-type generators as qubit masks */
static uint64_t *flip;   /* N * NWS    : syndrome bits flipped by each qubit */
static uint64_t *suf;    /* (D+1) * NWS: OR of rowflip over rows >= r */
static int *Lcells;      /* NL * D     : cell indices of each logical */
static long NL = 0, LCAP = 0;

static uint64_t *Sset;
static size_t SsetMask;
static long nS = 0;

static uint64_t *Csyn;
static uint32_t *Ccnt;
static size_t Cmask;
static long nsec = 0;
static int Cgrow = 0;

static inline uint64_t splitmix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n);
    if (!p) { fprintf(stderr, "out of memory (%zu bytes)\n", n); exit(2); }
    return p;
}

static void *xcalloc(size_t n, size_t s)
{
    void *p = calloc(n, s);
    if (!p) { fprintf(stderr, "out of memory (%zu x %zu)\n", n, s); exit(2); }
    return p;
}

/* ---------------------------------------------------------------- the code */
static void build_code(void)
{
    N = D * D;
    NWQ = (N + 63) / 64;
    NCHK = (N - 1) / 2;
    NWS = (NCHK + 63) / 64;

    xchk = xcalloc((size_t)NCHK * NWQ, sizeof(uint64_t));
    int k = 0;
#define Q(r, c) ((r) * D + (c))
#define SET(m, j) ((m)[(j) >> 6] |= (uint64_t)1 << ((j) & 63))
    for (int r = 0; r < D - 1; r++)
        for (int c = 0; c < D - 1; c++) {
            if ((r + c) % 2 == 0) continue;          /* X check, not ours */
            uint64_t *m = xchk + (size_t)k * NWQ;
            SET(m, Q(r, c)); SET(m, Q(r + 1, c));
            SET(m, Q(r, c + 1)); SET(m, Q(r + 1, c + 1));
            k++;
        }
    for (int r = 0; r < D - 1; r++) {
        uint64_t *m = xchk + (size_t)k * NWQ;
        if (r % 2 == 0) { SET(m, Q(r, 0)); SET(m, Q(r + 1, 0)); }
        else            { SET(m, Q(r, D - 1)); SET(m, Q(r + 1, D - 1)); }
        k++;
    }
#undef Q
#undef SET
    if (k != NCHK) { fprintf(stderr, "check count %d != %d\n", k, NCHK); exit(2); }

    /* flip[j] = syndrome bits flipped by qubit j */
    flip = xcalloc((size_t)N * NWS, sizeof(uint64_t));
    for (int j = 0; j < N; j++)
        for (int i = 0; i < NCHK; i++)
            if ((xchk[(size_t)i * NWQ + (j >> 6)] >> (j & 63)) & 1)
                flip[(size_t)j * NWS + (i >> 6)] |= (uint64_t)1 << (i & 63);

    /* suf[r] = OR over rows >= r of the syndrome bits flippable in that row */
    suf = xcalloc((size_t)(D + 1) * NWS, sizeof(uint64_t));
    for (int r = D - 1; r >= 0; r--)
        for (int wd = 0; wd < NWS; wd++) {
            uint64_t acc = suf[(size_t)(r + 1) * NWS + wd];
            for (int c = 0; c < D; c++)
                acc |= flip[(size_t)(r * D + c) * NWS + wd];
            suf[(size_t)r * NWS + wd] = acc;
        }
}

/* ------------------------------------------------- logicals = paths, syn 0 */
static void push_logical(const int *cells)
{
    if (NL == LCAP) {
        LCAP = LCAP ? 2 * LCAP : 1024;
        Lcells = realloc(Lcells, (size_t)LCAP * D * sizeof(int));
        if (!Lcells) { fprintf(stderr, "oom\n"); exit(2); }
    }
    memcpy(Lcells + (size_t)NL * D, cells, (size_t)D * sizeof(int));
    NL++;
}

static void dfs_path(int r, int prev_c, int *cells, uint64_t *syn)
{
    if (r == D) {
        for (int wd = 0; wd < NWS; wd++)
            if (syn[wd]) return;
        push_logical(cells);
        return;
    }
    /* prune: every set syndrome bit must be flippable in some row >= r */
    for (int wd = 0; wd < NWS; wd++)
        if (syn[wd] & ~suf[(size_t)r * NWS + wd]) return;

    int lo = 0, hi = D - 1;
    if (prev_c >= 0) { lo = prev_c - 1; hi = prev_c + 1; }
    if (lo < 0) lo = 0;
    if (hi > D - 1) hi = D - 1;
    for (int c = lo; c <= hi; c++) {
        int j = r * D + c;
        cells[r] = j;
        uint64_t *f = flip + (size_t)j * NWS;
        for (int wd = 0; wd < NWS; wd++) syn[wd] ^= f[wd];
        dfs_path(r + 1, c, cells, syn);
        for (int wd = 0; wd < NWS; wd++) syn[wd] ^= f[wd];
    }
}

/* ------------------------------------------------------------- hash tables */
static int sset_insert(uint64_t key)
{
    size_t i = (size_t)splitmix64(key) & SsetMask;
    for (;;) {
        uint64_t v = Sset[i];
        if (v == 0) { Sset[i] = key; nS++; return 1; }
        if (v == key) return 0;
        i = (i + 1) & SsetMask;
    }
}

/* Rehash the S set into twice as many slots. */
static void sset_grow(void)
{
    size_t old = SsetMask + 1, nslots = old * 2;
    uint64_t *oset = Sset;
    Sset = xcalloc(nslots, sizeof(uint64_t));
    SsetMask = nslots - 1;
    nS = 0;
    for (size_t i = 0; i < old; i++)
        if (oset[i]) sset_insert(oset[i]);
    free(oset);
}

static void count_add(const uint64_t *s)
{
    uint64_t h = splitmix64(s[0] ^ (s[1] * 0x9E3779B97F4A7C15ULL));
    size_t i = (size_t)h & Cmask;
    for (;;) {
        if (Ccnt[i] == 0) {
            Csyn[2 * i] = s[0];
            Csyn[2 * i + 1] = s[1];
            Ccnt[i] = 1;
            nsec++;
            return;
        }
        if (Csyn[2 * i] == s[0] && Csyn[2 * i + 1] == s[1]) { Ccnt[i]++; return; }
        i = (i + 1) & Cmask;
    }
}

/* Rehash the count table into twice as many slots. */
static void count_grow(void)
{
    size_t old = Cmask + 1, nslots = old * 2;
    uint64_t *osyn = Csyn;
    uint32_t *ocnt = Ccnt;
    Csyn = xcalloc(2 * nslots, sizeof(uint64_t));
    Ccnt = xcalloc(nslots, sizeof(uint32_t));
    Cmask = nslots - 1;
    nsec = 0;
    for (size_t i = 0; i < old; i++)
        if (ocnt[i]) {
            uint64_t s[2] = {osyn[2 * i], osyn[2 * i + 1]};
            uint64_t h = splitmix64(s[0] ^ (s[1] * 0x9E3779B97F4A7C15ULL));
            size_t j = (size_t)h & Cmask;
            while (Ccnt[j]) j = (j + 1) & Cmask;
            Csyn[2 * j] = s[0];
            Csyn[2 * j + 1] = s[1];
            Ccnt[j] = ocnt[i];
            nsec++;
        }
    free(osyn);
    free(ocnt);
}

/* ------------------------------------------- enumerate w-subsets of a logical */
static int *sub;   /* current subset of cell indices, length W */

static void emit_subset(void)
{
    uint64_t key = 0;
    for (int i = 0; i < W; i++) key |= (uint64_t)(unsigned char)sub[i] << (8 * i);
    if (!sset_insert(key)) return;
    uint64_t syn[2] = {0, 0};
    for (int i = 0; i < W; i++) {
        const uint64_t *f = flip + (size_t)sub[i] * NWS;
        for (int wd = 0; wd < NWS; wd++) syn[wd] ^= f[wd];
    }
    count_add(syn);
}

static void choose(int start, int depth, const int *cells)
{
    if (depth == W) { emit_subset(); return; }
    for (int i = start; i <= D - (W - depth); i++) {
        sub[depth] = cells[i];
        choose(i + 1, depth + 1, cells);
    }
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s <d>\n", argv[0]); return 2; }
    D = atoi(argv[1]);
    if (D < 3 || D % 2 == 0) { fprintf(stderr, "d must be odd >= 3\n"); return 2; }
    W = (D + 1) / 2;
    if (W > 8) { fprintf(stderr, "d > 15 needs a wider key\n"); return 2; }

    clock_t t0 = clock();
    build_code();
    printf("d=%d n=%d nchk=%d w=%d\n", D, N, NCHK, W);

    int *cells = xmalloc((size_t)D * sizeof(int));
    uint64_t *syn = xcalloc(NWS, sizeof(uint64_t));
    dfs_path(0, -1, cells, syn);
    printf("|L| = %ld   (%.1f s)\n", NL, (double)(clock() - t0) / CLOCKS_PER_SEC);
    fflush(stdout);

    /* Size the tables from the observed dedupe ratio
     * NL*C(d,w)/|S| = 2.25, 2.77, 3.36, 4.05 at d = 7,9,11,13 (growing by
     * about 0.30 per unit d) and from nsec = 7, 86, 1111, 14366, 184254,
     * 2341228 at d = 3..13 (a factor 12.7 per step of 2 in d). */
    double comb = 1.0;
    for (int i = 0; i < W; i++) comb *= (double)(D - i) / (double)(i + 1);
    double dedupe = 2.25 + 0.30 * (double)(D - 7);
    if (dedupe < 2.25) dedupe = 2.25;
    double estS = (double)NL * comb / dedupe;
    double estN = 2341228.0;
    for (int dd = 13; dd < D; dd += 2) estN *= 12.7;
    for (int dd = 13; dd > D; dd -= 2) estN /= 12.7;
    size_t slots = 1;
    while ((double)slots < estS / 0.72) slots <<= 1;
    size_t cslots = 1;
    while ((double)cslots < estN / 0.70) cslots <<= 1;
    if (cslots < 4096) cslots = 4096;
    printf("estimate: |S| ~ %.3e, nsec ~ %.3e\n", estS, estN);
    printf("tables: S %zu slots (%.2f GB), counts %zu slots (%.2f GB)\n",
           slots, (double)slots * 8 / 1e9,
           cslots, (double)cslots * 20 / 1e9);
    fflush(stdout);
    Sset = xcalloc(slots, sizeof(uint64_t));
    SsetMask = slots - 1;
    Csyn = xcalloc(2 * cslots, sizeof(uint64_t));
    Ccnt = xcalloc(cslots, sizeof(uint32_t));
    Cmask = cslots - 1;
    /* the count table must never fill up: grow it if it does */
    Cgrow = 1;

    sub = xmalloc((size_t)W * sizeof(int));
    for (long i = 0; i < NL; i++) {
        choose(0, 0, Lcells + (size_t)i * D);
        if (Cgrow && (double)nS > 0.72 * (double)(SsetMask + 1)) {
            sset_grow();
            printf("  [S table grown to %zu slots]\n", SsetMask + 1);
            fflush(stdout);
        }
        if (Cgrow && (double)nsec > 0.70 * (double)(Cmask + 1)) {
            count_grow();
            printf("  [count table grown to %zu slots]\n", Cmask + 1);
            fflush(stdout);
        }
        if ((i & 0x3FFF) == 0) {
            printf("  %ld/%ld  |S|=%ld nsec=%ld  %.1f s\n", i, NL, nS, nsec,
                   (double)(clock() - t0) / CLOCKS_PER_SEC);
            fflush(stdout);
        }
    }

    unsigned long long sumW = 0, sumW2 = 0;
    long nslots_used = 0;
    uint32_t maxn = 0;
    for (size_t i = 0; i < cslots; i++)
        if (Ccnt[i]) {
            sumW += Ccnt[i];
            sumW2 += (unsigned long long)Ccnt[i] * Ccnt[i];
            if (Ccnt[i] > maxn) maxn = Ccnt[i];
            nslots_used++;
        }

    /* Internal consistency: every distinct S was counted exactly once, and the
     * number of (L,T) pairs enumerated is NL * C(d,w). */
    unsigned long long npairs = (unsigned long long)NL;
    for (int i = 0; i < W; i++) npairs = npairs * (unsigned long long)(D - i)
                                              / (unsigned long long)(i + 1);
    printf("\n|S|      = %llu\n", sumW);
    printf("nsec     = %ld (slots used %ld)\n", nsec, nslots_used);
    printf("(L,T)    = %llu\n", npairs);
    printf("sum|W|^2 = %llu\n", sumW2);
    printf("gamma    = %.9f\n", (double)sumW2 / (double)(1ULL << (D + 1)));
    printf("gamma_tw = %.9f\n", (double)sumW / (double)(1ULL << (D + 1)));
    printf("rho      = %.6f\n", (double)sumW2 / (double)sumW);
    printf("total    = %.1f s\n", (double)(clock() - t0) / CLOCKS_PER_SEC);

    /* ---- P3 anatomy block: sector-multiplicity decomposition of rho ---- */
    {
        double Nact = (double)nslots_used;
        double sumn = (double)sumW;
        double sumn2 = (double)sumW2;
        double mean = sumn / Nact;
        double var = sumn2 / Nact - mean * mean;
        double rho = sumn2 / sumn;
        printf("\nANATOMY d=%d\n", D);
        printf("N_act    = %.0f\n", Nact);
        printf("sum_n    = %.0f\n", sumn);
        printf("sum_n2   = %.0f\n", sumn2);
        printf("mean_n   = %.12f\n", mean);
        printf("var_n    = %.12f\n", var);
        printf("max_n    = %u\n", maxn);
        printf("rho_d    = %.12f\n", rho);
        printf("mean_frac= %.12f\n", mean / rho);
        printf("var_frac = %.12f\n", (var / mean) / rho);
    }

    int bad = 0;
    if ((unsigned long long)nS != sumW) {
        printf("ASSERT FAIL: |S| set %ld != sum of counts %llu\n", nS, sumW);
        bad = 1;
    }
    if (nsec != nslots_used) {
        printf("ASSERT FAIL: nsec %ld != slots used %ld\n", nsec, nslots_used);
        bad = 1;
    }
    if (sumW > npairs) {
        printf("ASSERT FAIL: |S| %llu > (L,T) pairs %llu\n", sumW, npairs);
        bad = 1;
    }
    if (!bad) printf("assertions: OK\n");
    return bad;
}
