/*
 * tbgen -- native retrograde endgame-table generator for QChess (Phase 2).
 *
 *   tbgen <material> <outdir>        e.g.  tbgen KQvKR tables/
 *
 * Builds (or loads from <outdir>) every sub-table reachable by captures and
 * promotions, then the requested table.  Output per material:
 *   <outdir>/<name>.tbv   raw little-endian int16 value per index
 *   <outdir>/<name>.json  metadata + statistics
 *
 * Value encoding (side to move's perspective), identical to the Python
 * reference implementation (qchess/solve/tablebase.py):
 *   win in k plies  -> 10000 - k      draw -> 0
 *   loss in k plies -> -(10000 - k)   not a canonical legal position -> -32768
 *
 * Indexing (mirrored exactly by qchess/solve/native.py):
 *   pieces sorted by signed code descending (+6 white king first);
 *   index = ((reg(wk) * 64 + s1) * 64 + s2 ...) * 2 + (black to move)
 *   reg = 10-square a1-d1-d4 triangle (pawnless) or files a-d (with pawns).
 *   A position's canonical index is the minimum over the symmetry group
 *   (8 dihedral maps pawnless, 2 file mirrors with pawns), squares of
 *   identical pieces sorted ascending.  Only canonical indices are valid.
 *
 * Rules model: no castling, no e.p. (tables with pawns on BOTH sides are
 * refused, because e.p. would then matter), no 50-move rule (DTM).
 *
 * Algorithm: level-synchronous retrograde analysis with move counters and
 * un-move generation.  Because nodes are symmetry classes, a class P with
 * orbit size |O(P)| receives |O(P)| decrements per internal move; we
 * generate un-moves from every distinct image of a resolved class and
 * initialise counter = internal_moves * |O(P)| (proof in docs/proposal.md
 * Appendix A).  Captures and promotions leave the table and are resolved by
 * probing the already-built sub-tables.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAXP 6
#define VS 10000
#define INVALID INT16_MIN
#define MAXLEVEL 4096
#define F_RES 1
#define F_NONLOSE 2
#define F_INVALID 4

static const char PCH[] = ".PNBRQK";

/* ------------------------------------------------------------ geometry */
static int T[8][64];
static int REG_PL[64], REG_P[64], LIST_PL[10], LIST_P[32];
static int KN[64][8], KNn[64], KG[64][8], KGn[64];
static int RAY[64][8][7], RAYn[64][8];

static void init_geometry(void) {
    for (int s = 0; s < 64; s++) {
        int f = s & 7, r = s >> 3;
        T[0][s] = r * 8 + f;
        T[1][s] = r * 8 + (7 - f);
        T[2][s] = (7 - r) * 8 + f;
        T[3][s] = (7 - r) * 8 + (7 - f);
        T[4][s] = f * 8 + r;
        T[5][s] = f * 8 + (7 - r);
        T[6][s] = (7 - f) * 8 + r;
        T[7][s] = (7 - f) * 8 + (7 - r);
        REG_PL[s] = REG_P[s] = -1;
    }
    const int tri[10] = {0, 1, 2, 3, 9, 10, 11, 18, 19, 27};
    for (int i = 0; i < 10; i++) { LIST_PL[i] = tri[i]; REG_PL[tri[i]] = i; }
    int k = 0;
    for (int s = 0; s < 64; s++)
        if ((s & 7) < 4) { LIST_P[k] = s; REG_P[s] = k++; }
    const int kd[8][2] = {{1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2}};
    const int dd[8][2] = {{0,1},{0,-1},{1,0},{-1,0},{1,1},{1,-1},{-1,1},{-1,-1}};
    for (int s = 0; s < 64; s++) {
        int f = s & 7, r = s >> 3;
        KNn[s] = KGn[s] = 0;
        for (int i = 0; i < 8; i++) {
            int nf = f + kd[i][0], nr = r + kd[i][1];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) KN[s][KNn[s]++] = nr * 8 + nf;
            nf = f + dd[i][0]; nr = r + dd[i][1];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) KG[s][KGn[s]++] = nr * 8 + nf;
            RAYn[s][i] = 0;
            nf = f; nr = r;
            for (;;) {
                nf += dd[i][0]; nr += dd[i][1];
                if (nf < 0 || nf > 7 || nr < 0 || nr > 7) break;
                RAY[s][i][RAYn[s][i]++] = nr * 8 + nf;
            }
        }
    }
}

/* ------------------------------------------------------------- tables */
typedef struct {
    int n, code[MAXP], pawns;
    char name[32];
    uint64_t size;
    int16_t *val;
} Table;

static Table *TABLES[256];
static int NTABLES = 0;
static const char *OUTDIR;

static int cmp_desc(const void *a, const void *b) { return *(const int *)b - *(const int *)a; }

static void material_name(const int *code, int n, char *out) {
    int k = 0;
    for (int i = 0; i < n; i++) if (code[i] > 0) out[k++] = PCH[code[i]];
    out[k++] = 'v';
    for (int i = n - 1; i >= 0; i--) if (code[i] < 0) {
        /* black pieces appear ascending in desc order (-1 .. -6): print K first */
    }
    int bl[MAXP], nb = 0;
    for (int i = 0; i < n; i++) if (code[i] < 0) bl[nb++] = -code[i];
    qsort(bl, nb, sizeof(int), cmp_desc);
    for (int i = 0; i < nb; i++) out[k++] = PCH[bl[i]];
    out[k] = 0;
}

static int parse_material(const char *s, int *code) {
    int n = 0, sign = 1;
    for (; *s; s++) {
        if (*s == 'v' || *s == 'V') { sign = -1; continue; }
        const char *p = strchr(PCH + 1, *s >= 'a' ? *s - 32 : *s);
        if (!p || n >= MAXP) return -1;
        code[n++] = sign * (int)(p - PCH);
    }
    qsort(code, n, sizeof(int), cmp_desc);
    return n;
}

static inline const int *reg_of(const Table *t) { return t->pawns ? REG_P : REG_PL; }

/* sort squares within runs of identical codes (runs are contiguous) */
static inline void sort_groups(const int *code, int n, int *s) {
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && code[j] == code[j - 1] && s[j] < s[j - 1]; j--) {
            int tmp = s[j]; s[j] = s[j - 1]; s[j - 1] = tmp;
        }
}

static uint64_t canon_index(const Table *t, const int *sq, int side) {
    const int *reg = reg_of(t);
    int ntr = t->pawns ? 2 : 8;
    uint64_t best = UINT64_MAX;
    int s2[MAXP];
    for (int tr = 0; tr < ntr; tr++) {
        for (int i = 0; i < t->n; i++) s2[i] = T[tr][sq[i]];
        int rk = reg[s2[0]];
        if (rk < 0) continue;
        sort_groups(t->code, t->n, s2);
        uint64_t idx = (uint64_t)rk;
        for (int i = 1; i < t->n; i++) idx = idx * 64 + (uint64_t)s2[i];
        idx = idx * 2 + (uint64_t)side;
        if (idx < best) best = idx;
    }
    return best;
}

static void decode(const Table *t, uint64_t idx, int *sq, int *side) {
    *side = (int)(idx & 1);
    idx >>= 1;
    for (int i = t->n - 1; i >= 1; i--) { sq[i] = (int)(idx & 63); idx >>= 6; }
    sq[0] = t->pawns ? LIST_P[idx] : LIST_PL[idx];
}

/* distinct images of a position under the table's symmetry group */
static int orbit(const Table *t, const int *sq, int img[8][MAXP]) {
    int ntr = t->pawns ? 2 : 8, k = 0;
    for (int tr = 0; tr < ntr; tr++) {
        int s2[MAXP];
        for (int i = 0; i < t->n; i++) s2[i] = T[tr][sq[i]];
        sort_groups(t->code, t->n, s2);
        int dup = 0;
        for (int j = 0; j < k && !dup; j++) dup = memcmp(img[j], s2, sizeof(int) * t->n) == 0;
        if (!dup) { memcpy(img[k], s2, sizeof(int) * t->n); k++; }
    }
    return k;
}

/* ----------------------------------------------------------- move rules */
static int attacked(const int8_t *b, int sq, int by) {
    int f = sq & 7, r = sq >> 3;
    if (by > 0) {
        if (r > 0 && f > 0 && b[sq - 9] == 1) return 1;
        if (r > 0 && f < 7 && b[sq - 7] == 1) return 1;
    } else {
        if (r < 7 && f > 0 && b[sq + 7] == -1) return 1;
        if (r < 7 && f < 7 && b[sq + 9] == -1) return 1;
    }
    for (int i = 0; i < KNn[sq]; i++) if (b[KN[sq][i]] == 2 * by) return 1;
    for (int i = 0; i < KGn[sq]; i++) if (b[KG[sq][i]] == 6 * by) return 1;
    for (int d = 0; d < 8; d++) {
        for (int i = 0; i < RAYn[sq][d]; i++) {
            int p = b[RAY[sq][d][i]];
            if (!p) continue;
            if (p * by > 0) {
                int a = p * by;
                if (a == 5 || (d < 4 && a == 4) || (d >= 4 && a == 3)) return 1;
            }
            break;
        }
    }
    return 0;
}

typedef struct { int8_t pi, to, promo, cap; } Move;

static void build_board(int n, const int *code, const int *sq, int8_t *b, int8_t *bi) {
    memset(b, 0, 64);
    memset(bi, -1, 64);
    for (int i = 0; i < n; i++) { b[sq[i]] = (int8_t)code[i]; bi[sq[i]] = (int8_t)i; }
}

static int king_sq(int n, const int *code, const int *sq, int color) {
    for (int i = 0; i < n; i++) if (code[i] == 6 * color) return sq[i];
    return -1;
}

/* legal moves of `color` (+1/-1) */
static int gen_legal(int n, const int *code, const int *sq, int color, Move *out) {
    int8_t b[64], bi[64];
    build_board(n, code, sq, b, bi);
    Move cand[256];
    int nc = 0;
    for (int i = 0; i < n; i++) {
        int c = code[i];
        if (c * color <= 0) continue;
        int a = c * color, s = sq[i], f = s & 7, r = s >> 3;
        if (a == 1) {
            int dir = 8 * color, to = s + dir, last = color > 0 ? 7 : 0, start = color > 0 ? 1 : 6;
            if (!b[to]) {
                if ((to >> 3) == last)
                    for (int pr = 5; pr >= 2; pr--) cand[nc++] = (Move){i, to, pr, -1};
                else {
                    cand[nc++] = (Move){i, to, 0, -1};
                    if (r == start && !b[to + dir]) cand[nc++] = (Move){i, to + dir, 0, -1};
                }
            }
            for (int df = -1; df <= 1; df += 2) {
                if (f + df < 0 || f + df > 7) continue;
                int t2 = s + dir + df;
                if (b[t2] * color < 0) {
                    if ((t2 >> 3) == last)
                        for (int pr = 5; pr >= 2; pr--) cand[nc++] = (Move){i, t2, pr, bi[t2]};
                    else cand[nc++] = (Move){i, t2, 0, bi[t2]};
                }
            }
        } else if (a == 2 || a == 6) {
            int cnt = a == 2 ? KNn[s] : KGn[s];
            for (int k = 0; k < cnt; k++) {
                int to = a == 2 ? KN[s][k] : KG[s][k];
                if (b[to] * color <= 0) cand[nc++] = (Move){i, to, 0, b[to] ? bi[to] : -1};
            }
        } else {
            int d0 = a == 3 ? 4 : 0, d1 = a == 4 ? 4 : 8;
            for (int d = d0; d < d1; d++)
                for (int k = 0; k < RAYn[s][d]; k++) {
                    int to = RAY[s][d][k];
                    if (!b[to]) { cand[nc++] = (Move){i, to, 0, -1}; continue; }
                    if (b[to] * color < 0) cand[nc++] = (Move){i, to, 0, bi[to]};
                    break;
                }
        }
    }
    int no = 0;
    for (int k = 0; k < nc; k++) {
        Move m = cand[k];
        int8_t b2[64];
        memcpy(b2, b, 64);
        int from = sq[m.pi];
        b2[from] = 0;
        b2[m.to] = (int8_t)(m.promo ? m.promo * color : code[m.pi]);
        int ks = code[m.pi] == 6 * color ? m.to : king_sq(n, code, sq, color);
        if (!attacked(b2, ks, -color)) out[no++] = m;
    }
    return no;
}

/* ---------------------------------------------------------- table I/O */
static Table *ensure(const int *code, int n);

static Table *new_table(const int *code, int n) {
    Table *t = calloc(1, sizeof(Table));
    t->n = n;
    memcpy(t->code, code, sizeof(int) * n);
    int wp = 0, bp = 0;
    for (int i = 0; i < n; i++) { wp |= code[i] == 1; bp |= code[i] == -1; }
    t->pawns = wp || bp;
    if (wp && bp) {
        fprintf(stderr, "tbgen: pawns on both sides need e.p. support (not implemented yet)\n");
        exit(2);
    }
    material_name(code, n, t->name);
    t->size = (uint64_t)(t->pawns ? 32 : 10) * 2;
    for (int i = 1; i < n; i++) t->size *= 64;
    return t;
}

static int16_t probe_sub(int n, const int *code, const int *sq, int side) {
    int c2[MAXP], s2[MAXP], ord[MAXP];
    for (int i = 0; i < n; i++) ord[i] = i;
    for (int i = 1; i < n; i++)  /* sort by code desc, then square asc */
        for (int j = i; j > 0 && (code[ord[j]] > code[ord[j - 1]] ||
             (code[ord[j]] == code[ord[j - 1]] && sq[ord[j]] < sq[ord[j - 1]])); j--) {
            int tmp = ord[j]; ord[j] = ord[j - 1]; ord[j - 1] = tmp;
        }
    for (int i = 0; i < n; i++) { c2[i] = code[ord[i]]; s2[i] = sq[ord[i]]; }
    Table *t = ensure(c2, n);
    return t->val[canon_index(t, s2, side)];
}

typedef struct { uint32_t *a; size_t n, cap; } Vec;
static inline void vpush(Vec *v, uint32_t x) {
    if (v->n == v->cap) {
        v->cap = v->cap ? v->cap * 2 : 1024;
        v->a = realloc(v->a, v->cap * sizeof(uint32_t));
        if (!v->a) { fprintf(stderr, "out of memory\n"); exit(3); }
    }
    v->a[v->n++] = x;
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void build(Table *t) {
    const uint64_t N = t->size;
    const int n = t->n;
    double t0 = now();
    t->val = malloc(N * sizeof(int16_t));
    uint16_t *cnt = calloc(N, sizeof(uint16_t));
    uint8_t *flg = calloc(N, 1);
    if (!t->val || !cnt || !flg) { fprintf(stderr, "out of memory for %s\n", t->name); exit(3); }
    Vec *front = calloc(MAXLEVEL, sizeof(Vec)), *exitwin = calloc(MAXLEVEL, sizeof(Vec));
    uint64_t nvalid = 0, edges = 0;
    int maxexit = 0;
    Move mv[256];

    /* ---- pass 1: validity, terminal positions, exits, counters */
    for (uint64_t idx = 0; idx < N; idx++) {
        int sq[MAXP], side, ok = 1;
        decode(t, idx, sq, &side);
        uint64_t occ = 0;
        for (int i = 0; i < n && ok; i++) {
            if (occ >> sq[i] & 1) ok = 0;
            occ |= 1ULL << sq[i];
            if ((t->code[i] == 1 || t->code[i] == -1) && (sq[i] < 8 || sq[i] >= 56)) ok = 0;
        }
        if (ok && canon_index(t, sq, side) != idx) ok = 0;
        int color = side ? -1 : 1;
        if (ok) {
            int8_t b[64], bi[64];
            build_board(n, t->code, sq, b, bi);
            if (attacked(b, king_sq(n, t->code, sq, -color), color)) ok = 0;
        }
        if (!ok) { flg[idx] = F_INVALID; t->val[idx] = INVALID; continue; }
        nvalid++;
        int nm = gen_legal(n, t->code, sq, color, mv);
        if (nm == 0) {
            int8_t b[64], bi[64];
            build_board(n, t->code, sq, b, bi);
            if (attacked(b, king_sq(n, t->code, sq, color), -color)) {
                t->val[idx] = -VS; flg[idx] = F_RES; vpush(&front[0], (uint32_t)idx);
            } else { t->val[idx] = 0; flg[idx] = F_RES; }
            continue;
        }
        int internal = 0, nonlose = 0, winmin = MAXLEVEL, losemax = -1;
        for (int k = 0; k < nm; k++) {
            edges++;
            Move m = mv[k];
            if (m.cap < 0 && !m.promo) { internal++; continue; }
            int c2[MAXP], s2[MAXP], n2 = 0;
            for (int i = 0; i < n; i++) {
                if (i == m.cap) continue;
                c2[n2] = (i == m.pi && m.promo) ? m.promo * color : t->code[i];
                s2[n2] = i == m.pi ? m.to : sq[i];
                n2++;
            }
            int16_t v = probe_sub(n2, c2, s2, 1 - side);
            if (v == INVALID) { fprintf(stderr, "tbgen: invalid sub-probe from %s\n", t->name); exit(4); }
            if (v == 0) nonlose = 1;
            else if (v < 0) { int k2 = VS + v + 1; if (k2 < winmin) winmin = k2; nonlose = 1; }
            else { int k2 = VS - v; if (k2 > losemax) losemax = k2; }
        }
        if (internal) {
            int img[8][MAXP];
            cnt[idx] = (uint16_t)(internal * orbit(t, sq, img));
        }
        flg[idx] = nonlose ? F_NONLOSE : 0;
        t->val[idx] = (int16_t)losemax;  /* scratch while unresolved */
        if (winmin < MAXLEVEL) { vpush(&exitwin[winmin], (uint32_t)idx); if (winmin > maxexit) maxexit = winmin; }
        if (!internal && !nonlose) {
            int lv = losemax + 1;
            flg[idx] |= F_RES; t->val[idx] = (int16_t)-(VS - lv); vpush(&front[lv], (uint32_t)idx);
            if (lv > maxexit) maxexit = lv;
        }
    }
    double t1 = now();

    /* ---- pass 2: level-synchronous propagation */
    int maxlevel_seen = 0;
    for (int L = 0; L < MAXLEVEL - 2; L++) {
        for (size_t e = 0; e < exitwin[L].n; e++) {
            uint32_t p = exitwin[L].a[e];
            if (!(flg[p] & F_RES)) { flg[p] |= F_RES; t->val[p] = (int16_t)(VS - L); vpush(&front[L], p); }
        }
        free(exitwin[L].a);
        if (front[L].n) maxlevel_seen = L;
        for (size_t e = 0; e < front[L].n; e++) {
            int sq[MAXP], side;
            decode(t, front[L].a[e], sq, &side);
            int mover = side ? 1 : -1;  /* colour that made the last move */
            int img[8][MAXP];
            int no = orbit(t, sq, img);
            for (int o = 0; o < no; o++) {
                int8_t b[64], bi[64];
                int *x = img[o];
                build_board(n, t->code, x, b, bi);
                for (int i = 0; i < n; i++) {
                    int c = t->code[i];
                    if (c * mover <= 0) continue;
                    int a = c * mover, to = x[i], origins[32], no2 = 0;
                    if (a == 1) {
                        int r = to >> 3;
                        if (mover > 0) {
                            if (r >= 2 && !b[to - 8]) origins[no2++] = to - 8;
                            if (r == 3 && !b[to - 8] && !b[to - 16]) origins[no2++] = to - 16;
                        } else {
                            if (r <= 5 && !b[to + 8]) origins[no2++] = to + 8;
                            if (r == 4 && !b[to + 8] && !b[to + 16]) origins[no2++] = to + 16;
                        }
                    } else if (a == 2 || a == 6) {
                        int cntm = a == 2 ? KNn[to] : KGn[to];
                        for (int k = 0; k < cntm; k++) {
                            int fr = a == 2 ? KN[to][k] : KG[to][k];
                            if (!b[fr]) origins[no2++] = fr;
                        }
                    } else {
                        int d0 = a == 3 ? 4 : 0, d1 = a == 4 ? 4 : 8;
                        for (int d = d0; d < d1; d++)
                            for (int k = 0; k < RAYn[to][d]; k++) {
                                int fr = RAY[to][d][k];
                                if (b[fr]) break;
                                origins[no2++] = fr;
                            }
                    }
                    for (int k = 0; k < no2; k++) {
                        int y[MAXP];
                        memcpy(y, x, sizeof(int) * n);
                        y[i] = origins[k];
                        int8_t yb[64], ybi[64];
                        build_board(n, t->code, y, yb, ybi);
                        /* in the predecessor, -mover (side to move now) must not be in check */
                        if (attacked(yb, king_sq(n, t->code, y, -mover), mover)) continue;
                        uint64_t p = canon_index(t, y, mover > 0 ? 0 : 1);
                        if (flg[p] & (F_RES | F_INVALID)) continue;
                        if ((L & 1) == 0) {
                            flg[p] |= F_RES; t->val[p] = (int16_t)(VS - (L + 1));
                            vpush(&front[L + 1], (uint32_t)p);
                        } else if (--cnt[p] == 0 && !(flg[p] & F_NONLOSE)) {
                            int lv = (t->val[p] > L ? t->val[p] : L) + 1;
                            flg[p] |= F_RES; t->val[p] = (int16_t)-(VS - lv);
                            vpush(&front[lv], (uint32_t)p);
                        }
                    }
                }
            }
        }
        free(front[L].a);
        int more = L < maxexit;
        for (int j = L + 1; j < MAXLEVEL && !more; j++) more = front[j].n > 0;
        if (!more) break;
    }
    uint64_t wins = 0, losses = 0, draws = 0;
    int maxdtm = 0;
    for (uint64_t idx = 0; idx < N; idx++) {
        if (flg[idx] & F_INVALID) continue;
        if (!(flg[idx] & F_RES)) { t->val[idx] = 0; draws++; continue; }
        int16_t v = t->val[idx];
        if (v == 0) draws++;
        else {
            int k = VS - (v > 0 ? v : -v);
            if (k > maxdtm) maxdtm = k;
            if (v > 0) wins++; else losses++;
        }
    }
    double t2 = now();
    free(cnt); free(flg); free(front); free(exitwin);

    char path[1024];
    snprintf(path, sizeof path, "%s/%s.tbv", OUTDIR, t->name);
    FILE *fp = fopen(path, "wb");
    if (!fp) { perror(path); exit(5); }
    fwrite(t->val, sizeof(int16_t), N, fp);
    fclose(fp);
    snprintf(path, sizeof path, "%s/%s.json", OUTDIR, t->name);
    fp = fopen(path, "w");
    fprintf(fp, "{\"material\": \"%s\", \"n\": %d, \"codes\": [", t->name, n);
    for (int i = 0; i < n; i++) fprintf(fp, "%s%d", i ? ", " : "", t->code[i]);
    fprintf(fp, "], \"pawns\": %s, \"index_size\": %llu, \"positions\": %llu, \"edges\": %llu, "
                "\"wins\": %llu, \"losses\": %llu, \"draws\": %llu, \"max_dtm_plies\": %d, "
                "\"max_level\": %d, \"t_init\": %.3f, \"t_propagate\": %.3f, \"generator\": \"tbgen.c v1\"}\n",
            t->pawns ? "true" : "false", (unsigned long long)N, (unsigned long long)nvalid,
            (unsigned long long)edges, (unsigned long long)wins, (unsigned long long)losses,
            (unsigned long long)draws, maxdtm, maxlevel_seen, t1 - t0, t2 - t1);
    fclose(fp);
    fprintf(stderr, "  %-8s positions=%llu wins=%llu losses=%llu draws=%llu max_dtm=%d plies  (%.1fs + %.1fs)\n",
            t->name, (unsigned long long)nvalid, (unsigned long long)wins, (unsigned long long)losses,
            (unsigned long long)draws, maxdtm, t1 - t0, t2 - t1);
}

static Table *ensure(const int *code, int n) {
    for (int i = 0; i < NTABLES; i++)
        if (TABLES[i]->n == n && !memcmp(TABLES[i]->code, code, sizeof(int) * n)) return TABLES[i];
    Table *t = new_table(code, n);
    char path[1024];
    snprintf(path, sizeof path, "%s/%s.tbv", OUTDIR, t->name);
    FILE *fp = fopen(path, "rb");
    if (fp) {
        t->val = malloc(t->size * sizeof(int16_t));
        if (fread(t->val, sizeof(int16_t), t->size, fp) != t->size) {
            fprintf(stderr, "tbgen: truncated %s\n", path); exit(5);
        }
        fclose(fp);
    } else {
        /* build every sub-table first: captures (remove a non-king) and promotions */
        for (int i = 0; i < n; i++) {
            int c[MAXP], m = 0;
            if (t->code[i] == 6 || t->code[i] == -6) continue;
            for (int j = 0; j < n; j++) if (j != i) c[m++] = t->code[j];
            qsort(c, m, sizeof(int), cmp_desc);
            ensure(c, m);
        }
        for (int i = 0; i < n; i++) {
            if (t->code[i] != 1 && t->code[i] != -1) continue;
            for (int pr = 2; pr <= 5; pr++) {
                int c[MAXP];
                memcpy(c, t->code, sizeof(int) * n);
                c[i] = pr * t->code[i];
                qsort(c, n, sizeof(int), cmp_desc);
                ensure(c, n);
            }
        }
        fprintf(stderr, "building %s (index size %llu)\n", t->name, (unsigned long long)t->size);
        build(t);
    }
    TABLES[NTABLES++] = t;
    return t;
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: tbgen <material e.g. KQvKR> <outdir>\n"); return 1; }
    init_geometry();
    OUTDIR = argv[2];
    int code[MAXP];
    int n = parse_material(argv[1], code);
    int wk = 0, bk = 0;
    for (int i = 0; i < n; i++) { wk += code[i] == 6; bk += code[i] == -6; }
    if (n < 2 || n > 5 || wk != 1 || bk != 1) {
        fprintf(stderr, "tbgen: need one king per side and 2..5 pieces\n");
        return 1;
    }
    ensure(code, n);
    return 0;
}
