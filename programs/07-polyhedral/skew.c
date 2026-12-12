/* When may a compiler reorder a loop nest? A stencil with two dependences:

       for i in 1..N-1:  for j in 1..N-2:
         A[i][j] = (A[i-1][j+1] + A[i][j-1]) * 0.5

   Iteration (i, j) reads A[i-1][j+1], written by iteration (i-1, j+1): distance vector (1, -1);
   and A[i][j-1], written by (i, j-1): distance (0, 1). A new order is legal when every
   distance vector stays lexicographically positive in it.

     original          i outer, j inner                         (1,-1), (0,1): legal
     interchanged      j outer, i inner                         (-1,1), (1,0): ILLEGAL
     skewed            (i, t) with t = i + j, the same order    (1, 0), (0, 1): legal
     skewed_interch    t outer, i inner: wavefronts of t        (0, 1), (1, 0) in (t, i): legal
     skewed_tiled_B    the skewed space tiled B × B             legal: no distance has a
                                                                negative component
   An illegal order still runs; it computes something else, which max_abs_diff shows.
   Output: a TSV record (see programs/README.md). */
#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N 2048
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
#define S(A, i, j) A[(i) * N + (j)] = (A[((i) - 1) * N + (j) + 1] + A[(i) * N + (j) - 1]) * 0.5f
static inline int max(int a, int b) { return a > b ? a : b; }
static inline int min(int a, int b) { return a < b ? a : b; }

static void original(float *A) {
  for (int i = 1; i < N; i++)
    for (int j = 1; j < N - 1; j++) S(A, i, j);
}
static void interchanged(float *A) {
  for (int j = 1; j < N - 1; j++)
    for (int i = 1; i < N; i++) S(A, i, j);
}
/* skewed: t = i + j; for fixed i, t runs over i+1 .. i+N-2 in the same order as j */
static void skewed(float *A) {
  for (int i = 1; i < N; i++)
    for (int t = i + 1; t < i + N - 1; t++) S(A, i, t - i);
}
/* skewed and interchanged: t outer; for fixed t, i runs over the points of the wavefront */
static void skewed_interch(float *A) {
  for (int t = 2; t < 2 * N - 2; t++)
    for (int i = max(1, t - (N - 2)); i <= min(N - 1, t - 1); i++) S(A, i, t - i);
}
/* tiles of B × B in (i, t); tiles in lexicographic order, the original order inside a tile */
static void skewed_tiled(float *A, int B) {
  for (int i0 = 1; i0 < N; i0 += B)
    for (int t0 = 2; t0 < 2 * N - 2; t0 += B)
      for (int i = i0; i < min(i0 + B, N); i++)
        for (int t = max(t0, i + 1); t < min(t0 + B, i + N - 1); t++) S(A, i, t - i);
}

static void init(float *A) {
  unsigned s = 1;
  for (long k = 0; k < (long)N * N; k++) { s = s * 1664525u + 1013904223u; A[k] = (float)(s / 2147483648.0 - 1.0); }
}

static void run(const char *name, const char *param, const char *dist, const char *legal, void (*f)(float *), void (*g)(float *, int), int B,
                float *A, const float *ref) {
  double t[5];
  for (int r = 0; r < 5; r++) {
    init(A);
    double t0 = now();
    if (f) f(A); else g(A, B);
    t[r] = now() - t0;
  }
  qsort(t, 5, sizeof(double), cmpd);
  double err = 0;
  long same = 0;
  for (long k = 0; k < (long)N * N; k++) {
    double e = fabs((double)A[k] - ref[k]);
    if (!(e <= err)) err = e;
    same += A[k] == ref[k];
  }
  double it = (double)(N - 1) * (N - 2);
  printf("%s\t%s\t%s\t%s\t%.3f\t%.3f\t%.2e\t%.6f\n", name, param, dist, legal, t[2] * 1e3, it / t[2] / 1e9, err, (double)same / ((double)N * N));
  fflush(stdout);
}

int main(void) {
  float *A = malloc(sizeof(float) * N * N), *ref = malloc(sizeof(float) * N * N);
  init(ref);
  original(ref);
  printf("# array\t%d x %d float32\n# compiler\t%s\n", N, N, __VERSION__);
  printf("# timing\tmedian of 5 runs (initialisation not timed); giter_per_s counts (N-1)(N-2) updates\n");
  printf("# check\tagainst the original order: max |difference| and the fraction of bit-identical elements\n");
  printf("table\tdependences\n");
  printf("dependence\tsource\tdistance_original\tdistance_skewed\n");
  printf("read A[i-1][j+1]\twritten by (i-1, j+1)\t(1,-1)\t(1,0)\n");
  printf("read A[i][j-1]\twritten by (i, j-1)\t(0,1)\t(0,1)\n");
  printf("table\torders\n");
  printf("order\tparam\tdistances_in_order\tlegal\tms\tgiter_per_s\tmax_abs_diff\tbit_identical\n");
  run("original", "-", "(1,-1) (0,1)", "yes", original, NULL, 0, A, ref);
  run("interchanged", "-", "(-1,1) (1,0)", "no", interchanged, NULL, 0, A, ref);
  run("skewed", "-", "(1,0) (0,1)", "yes", skewed, NULL, 0, A, ref);
  run("skewed_interch", "-", "(0,1) (1,0)", "yes", skewed_interch, NULL, 0, A, ref);
  int Bs[] = {16, 64, 256};
  char p[16];
  for (int k = 0; k < 3; k++) { snprintf(p, sizeof p, "B=%d", Bs[k]); run("skewed_tiled", p, "(1,0) (0,1), all components >= 0", "yes", NULL, skewed_tiled, Bs[k], A, ref); }
  return 0;
}
