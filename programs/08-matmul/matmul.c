/* C = A·B for float32 n×n matrices, from three loops to a packed micro-kernel on several cores.

   Versions, each a step of the chapter:
     naive         i, j, k: the k loop walks a column of B (stride n)
     ikj           i, k, j: the inner loop streams a row of B and a row of C
     blocked       ikj on tiles that fit the cache (BI × BK × BJ)
     packed        blocked, with each B tile copied into a contiguous buffer first
     ukr_c         BLIS loop order, packed A and B, a 6×16 register-blocked micro-kernel
                   in plain C that the compiler vectorises
     ukr_avx2      the same micro-kernel written with AVX2/FMA intrinsics (scalar fallback
                   when the compiler does not target AVX2 and FMA)
     ukr_avx2_omp  ukr_avx2 with OpenMP over the micro-tiles, on a fixed thread count

   Output: a TSV record (see programs/README.md). Timing: median of several runs after one
   warm-up; error: largest |C - C_ref| over CHECK_ROWS rows, against a float64 reference.
   Build: clang -O3 -march=native -fopenmp. Run pinned (taskset, OMP_PLACES, OMP_PROC_BIND). */
#define _GNU_SOURCE
#include <math.h>
#include <omp.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define HAVE_AVX2 1
#else
#define HAVE_AVX2 0
#endif

#define MR 6
#define NR 16
#define KC 256
#define MC 96
#define NC 1024
#define CHECK_ROWS 8
#define BUDGET_S 8.0   /* a version is skipped at the next n when it would take longer */

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}
static int cmpd(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static void *amalloc(size_t bytes) {
  void *p = NULL;
  if (posix_memalign(&p, 64, bytes ? bytes : 64)) abort();
  return p;
}

/* ---- 1. naive: i, j, k ---- */
static void mm_naive(int n, const float *A, const float *B, float *C) {
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) {
      float acc = 0;
      for (int k = 0; k < n; k++) acc += A[i * n + k] * B[k * n + j];
      C[i * n + j] = acc;
    }
}

/* ---- 2. loop order i, k, j ---- */
static void mm_ikj(int n, const float *A, const float *B, float *C) {
  memset(C, 0, sizeof(float) * n * n);
  for (int i = 0; i < n; i++)
    for (int k = 0; k < n; k++) {
      float a = A[i * n + k];
      for (int j = 0; j < n; j++) C[i * n + j] += a * B[k * n + j];
    }
}

/* ---- 3. blocked: ikj on BI × BK × BJ tiles ---- */
#define BI 64
#define BK 128
#define BJ 256
static inline int min(int a, int b) { return a < b ? a : b; }
static void mm_blocked(int n, const float *A, const float *B, float *C) {
  memset(C, 0, sizeof(float) * n * n);
  for (int i0 = 0; i0 < n; i0 += BI)
    for (int k0 = 0; k0 < n; k0 += BK)
      for (int j0 = 0; j0 < n; j0 += BJ)
        for (int i = i0; i < min(i0 + BI, n); i++)
          for (int k = k0; k < min(k0 + BK, n); k++) {
            float a = A[i * n + k];
            for (int j = j0; j < min(j0 + BJ, n); j++) C[i * n + j] += a * B[k * n + j];
          }
}

/* ---- 4. blocked with B packed: the BK × BJ tile of B is copied to a contiguous buffer ---- */
static void mm_packed(int n, const float *A, const float *B, float *C) {
  float *Bp = amalloc(sizeof(float) * BK * BJ);
  memset(C, 0, sizeof(float) * n * n);
  for (int j0 = 0; j0 < n; j0 += BJ)
    for (int k0 = 0; k0 < n; k0 += BK) {
      int bj = min(BJ, n - j0), bk = min(BK, n - k0);
      for (int k = 0; k < bk; k++) memcpy(Bp + k * bj, B + (k0 + k) * n + j0, sizeof(float) * bj);
      for (int i = 0; i < n; i++) {
        float *c = C + i * n + j0;
        for (int k = 0; k < bk; k++) {
          float a = A[i * n + k0 + k];
          const float *b = Bp + k * bj;
          for (int j = 0; j < bj; j++) c[j] += a * b[j];
        }
      }
    }
  free(Bp);
}

/* ---- packing for the micro-kernel versions (BLIS layout) ----
   Ap: MR-row panels, each kc × MR, element (i, p) at p*MR + i; rows past m are zero.
   Bp: NR-column panels, each kc × NR, element (p, j) at p*NR + j; columns past nc are zero. */
static void pack_a(int n, int mc, int kc, const float *A, float *Ap) {
  for (int ir = 0; ir < mc; ir += MR)
    for (int p = 0; p < kc; p++)
      for (int i = 0; i < MR; i++) Ap[ir * kc + p * MR + i] = ir + i < mc ? A[(ir + i) * n + p] : 0.0f;
  (void)n;
}
static void pack_b(int n, int nc, int kc, const float *B, float *Bp) {
  for (int jr = 0; jr < nc; jr += NR)
    for (int p = 0; p < kc; p++)
      for (int j = 0; j < NR; j++) Bp[jr * kc + p * NR + j] = jr + j < nc ? B[p * n + jr + j] : 0.0f;
}

/* ---- 5. the micro-kernel in plain C: a 6×16 block of C held in acc while k runs ---- */
static void ukr_c(int kc, const float *restrict a, const float *restrict b, float *restrict c, int ldc, int mr, int nr) {
  float acc[MR][NR] = {{0}};
  for (int p = 0; p < kc; p++)
    for (int i = 0; i < MR; i++) {
      float ai = a[p * MR + i];
      for (int j = 0; j < NR; j++) acc[i][j] += ai * b[p * NR + j];
    }
  for (int i = 0; i < mr; i++)
    for (int j = 0; j < nr; j++) c[i * ldc + j] += acc[i][j];
}

/* ---- 6. the micro-kernel with AVX2/FMA intrinsics: 12 accumulators of 8 floats ---- */
static void ukr_avx2(int kc, const float *restrict a, const float *restrict b, float *restrict c, int ldc, int mr, int nr) {
#if HAVE_AVX2
  __m256 c00 = _mm256_setzero_ps(), c01 = c00, c10 = c00, c11 = c00, c20 = c00, c21 = c00;
  __m256 c30 = c00, c31 = c00, c40 = c00, c41 = c00, c50 = c00, c51 = c00;
  for (int p = 0; p < kc; p++) {
    __m256 b0 = _mm256_load_ps(b + p * NR), b1 = _mm256_load_ps(b + p * NR + 8);
    __m256 x;
    x = _mm256_broadcast_ss(a + p * MR + 0); c00 = _mm256_fmadd_ps(x, b0, c00); c01 = _mm256_fmadd_ps(x, b1, c01);
    x = _mm256_broadcast_ss(a + p * MR + 1); c10 = _mm256_fmadd_ps(x, b0, c10); c11 = _mm256_fmadd_ps(x, b1, c11);
    x = _mm256_broadcast_ss(a + p * MR + 2); c20 = _mm256_fmadd_ps(x, b0, c20); c21 = _mm256_fmadd_ps(x, b1, c21);
    x = _mm256_broadcast_ss(a + p * MR + 3); c30 = _mm256_fmadd_ps(x, b0, c30); c31 = _mm256_fmadd_ps(x, b1, c31);
    x = _mm256_broadcast_ss(a + p * MR + 4); c40 = _mm256_fmadd_ps(x, b0, c40); c41 = _mm256_fmadd_ps(x, b1, c41);
    x = _mm256_broadcast_ss(a + p * MR + 5); c50 = _mm256_fmadd_ps(x, b0, c50); c51 = _mm256_fmadd_ps(x, b1, c51);
  }
  float acc[MR][NR] __attribute__((aligned(32)));
  _mm256_store_ps(acc[0], c00); _mm256_store_ps(acc[0] + 8, c01);
  _mm256_store_ps(acc[1], c10); _mm256_store_ps(acc[1] + 8, c11);
  _mm256_store_ps(acc[2], c20); _mm256_store_ps(acc[2] + 8, c21);
  _mm256_store_ps(acc[3], c30); _mm256_store_ps(acc[3] + 8, c31);
  _mm256_store_ps(acc[4], c40); _mm256_store_ps(acc[4] + 8, c41);
  _mm256_store_ps(acc[5], c50); _mm256_store_ps(acc[5] + 8, c51);
  for (int i = 0; i < mr; i++)
    for (int j = 0; j < nr; j++) c[i * ldc + j] += acc[i][j];
#else
  ukr_c(kc, a, b, c, ldc, mr, nr);
#endif
}

typedef void (*ukr_t)(int, const float *restrict, const float *restrict, float *restrict, int, int, int);

/* the five loops around the micro-kernel: jc (NC), pc (KC), ic (MC), jr (NR), ir (MR) */
static void mm_blis(int n, const float *A, const float *B, float *C, ukr_t ukr) {
  float *Ap = amalloc(sizeof(float) * (MC + MR) * KC), *Bp = amalloc(sizeof(float) * (NC + NR) * KC);
  memset(C, 0, sizeof(float) * n * n);
  for (int jc = 0; jc < n; jc += NC) {
    int nc = min(NC, n - jc);
    for (int pc = 0; pc < n; pc += KC) {
      int kc = min(KC, n - pc);
      pack_b(n, nc, kc, B + pc * n + jc, Bp);
      for (int ic = 0; ic < n; ic += MC) {
        int mc = min(MC, n - ic);
        pack_a(n, mc, kc, A + ic * n + pc, Ap);
        for (int jr = 0; jr < nc; jr += NR)
          for (int ir = 0; ir < mc; ir += MR)
            ukr(kc, Ap + ir * kc, Bp + jr * kc, C + (ic + ir) * n + jc + jr, n, min(MR, mc - ir), min(NR, nc - jr));
      }
    }
  }
  free(Ap);
  free(Bp);
}
static void mm_ukr_c(int n, const float *A, const float *B, float *C) { mm_blis(n, A, B, C, ukr_c); }
static void mm_ukr_avx2(int n, const float *A, const float *B, float *C) { mm_blis(n, A, B, C, ukr_avx2); }

/* ---- 7. OpenMP: per (jc, pc) the whole A slice and the B panel are packed by all threads,
   then the micro-tiles (ir, jr) are split statically between the threads ---- */
static void mm_ukr_avx2_omp(int n, const float *A, const float *B, float *C) {
  int mpad = (n + MR - 1) / MR * MR;
  float *Ap = amalloc(sizeof(float) * mpad * KC), *Bp = amalloc(sizeof(float) * (NC + NR) * KC);
  memset(C, 0, sizeof(float) * n * n);
#pragma omp parallel
  for (int jc = 0; jc < n; jc += NC) {
    int nc = min(NC, n - jc);
    for (int pc = 0; pc < n; pc += KC) {
      int kc = min(KC, n - pc);
#pragma omp for schedule(static)
      for (int jr = 0; jr < nc; jr += NR)
        for (int p = 0; p < kc; p++)
          for (int j = 0; j < NR; j++) Bp[jr * kc + p * NR + j] = jr + j < nc ? B[(pc + p) * n + jc + jr + j] : 0.0f;
#pragma omp for schedule(static)
      for (int ir = 0; ir < n; ir += MR)
        for (int p = 0; p < kc; p++)
          for (int i = 0; i < MR; i++) Ap[ir * kc + p * MR + i] = ir + i < n ? A[(ir + i) * n + pc + p] : 0.0f;
      int tr = (n + MR - 1) / MR, tc = (nc + NR - 1) / NR;
#pragma omp for schedule(static)
      for (int t = 0; t < tr * tc; t++) {
        int ir = t / tc * MR, jr = t % tc * NR;
        ukr_avx2(kc, Ap + ir * kc, Bp + jr * kc, C + ir * n + jc + jr, n, min(MR, n - ir), min(NR, nc - jr));
      }
    }
  }
  free(Ap);
  free(Bp);
}

/* ---- test data, reference and timing ---- */
static uint32_t lcg = 1;
static float rnd(void) { lcg = lcg * 1664525u + 1013904223u; return (float)(lcg / 2147483648.0 - 1.0); }

static double check(int n, const float *A, const float *B, const float *C) {
  double err = 0;
  for (int r = 0; r < CHECK_ROWS; r++) {
    int i = (int)((long)r * (n - 1) / (CHECK_ROWS - 1));
    for (int j = 0; j < n; j++) {
      double s = 0;
      for (int k = 0; k < n; k++) s += (double)A[i * n + k] * (double)B[k * n + j];
      double e = fabs(s - (double)C[i * n + j]);
      if (!(e <= err)) err = e; /* NaN propagates */
    }
  }
  return err;
}

typedef void (*mm_t)(int, const float *, const float *, float *);
static const struct { const char *name; mm_t f; int threads; } V[] = {
  {"naive", mm_naive, 1}, {"ikj", mm_ikj, 1}, {"blocked", mm_blocked, 1}, {"packed", mm_packed, 1},
  {"ukr_c", mm_ukr_c, 1}, {"ukr_avx2", mm_ukr_avx2, 1}, {"ukr_avx2_omp", mm_ukr_avx2_omp, 0},
};
#define NV (int)(sizeof V / sizeof V[0])

static void lscpu_meta(void) {
  FILE *p = popen("LC_ALL=C lscpu", "r");
  char line[4096];
  const char *keys[] = {"Model name", "CPU max MHz", "CPU min MHz", "L1d cache", "L2 cache", "L3 cache", "Thread(s) per core", "Core(s) per socket"};
  int avx2 = 0, avx512f = 0, fma = 0;
  while (p && fgets(line, sizeof line, p)) {
    line[strcspn(line, "\n")] = 0;
    char *colon = strchr(line, ':');
    if (!colon) continue;
    *colon = 0;
    char *v = colon + 1;
    while (*v == ' ') v++;
    for (size_t k = 0; k < sizeof keys / sizeof keys[0]; k++)
      if (!strcmp(line, keys[k])) printf("# %s\t%s\n", keys[k], v);
    if (!strcmp(line, "Flags")) {
      avx2 = strstr(v, " avx2 ") != NULL;
      avx512f = strstr(v, " avx512f ") != NULL;
      fma = strstr(v, " fma ") != NULL;
    }
  }
  if (p) pclose(p);
  printf("# cpu_avx2\t%d\n# cpu_fma\t%d\n# cpu_avx512f\t%d\n", avx2, fma, avx512f);
}

int main(int argc, char **argv) {
  int sizes[] = {256, 512, 1024, 2048}, ns = 4;
  if (argc > 1) { sizes[0] = atoi(argv[1]); ns = 1; }
  int threads = omp_get_max_threads();
  lscpu_meta();
  printf("# compiler\t%s\n", __VERSION__);
  printf("# compiled_avx2_fma\t%d\n", HAVE_AVX2);
#ifdef __AVX512F__
  printf("# compiled_avx512f\t1\n");
#else
  printf("# compiled_avx512f\t0\n");
#endif
  printf("# omp_threads\t%d\n", threads);
  const char *pl = getenv("OMP_PLACES"), *pb = getenv("OMP_PROC_BIND");
  printf("# omp_places\t%s\n# omp_proc_bind\t%s\n", pl ? pl : "unset", pb ? pb : "unset");
  printf("# blocking\tMR=%d NR=%d KC=%d MC=%d NC=%d; blocked/packed tiles BI=%d BK=%d BJ=%d\n", MR, NR, KC, MC, NC, BI, BK, BJ);
  printf("# check\tmax |C - C_ref| over %d evenly spaced rows, C_ref in float64\n", CHECK_ROWS);
  printf("# timing\tmedian of up to 7 runs after a warm-up run; a version is skipped at the next n when 8x its time would exceed %.0f s\n", BUDGET_S);

  /* the peak, as a model: cores × clock × lanes × 2 flops per FMA × FMA units per core */
  double ghz = 4.8;
  char path[128];
  int cpu = sched_getcpu();
  snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu < 0 ? 0 : cpu);
  FILE *f = fopen(path, "r");
  long khz = 0;
  if (f && fscanf(f, "%ld", &khz) == 1 && khz > 0) ghz = khz / 1e6;
  if (f) fclose(f);
  printf("# max_clock_ghz\t%.2f (cpufreq cpuinfo_max_freq of CPU %d, where the program started)\n", ghz, cpu);
  printf("table\tpeak_model\n");
  printf("isa\tcores\tghz\tlanes\tfma_units\tgflops\tformula\n");
  const struct { const char *isa; int lanes; } I[] = {{"avx2_fma", 8}, {"avx512_fma", 16}};
  int cores[] = {1, threads};
  for (int c = 0; c < 2; c++)
    for (int k = 0; k < 2; k++)
      printf("%s\t%d\t%.2f\t%d\t2\t%.1f\tcores x GHz x lanes x 2 (FMA) x 2 units, at the maximum clock\n", I[k].isa, cores[c], ghz, I[k].lanes,
             cores[c] * ghz * I[k].lanes * 2 * 2);

  printf("table\tmatmul\n");
  printf("version\tthreads\tn\tms\tgflops\tmax_abs_err\truns\tstatus\n");
  double last[NV];
  for (int v = 0; v < NV; v++) last[v] = 0;
  for (int s = 0; s < ns; s++) {
    int n = sizes[s];
    float *A = amalloc(sizeof(float) * n * n), *B = amalloc(sizeof(float) * n * n), *C = amalloc(sizeof(float) * n * n);
    lcg = 1;
    for (long i = 0; i < (long)n * n; i++) A[i] = rnd();
    for (long i = 0; i < (long)n * n; i++) B[i] = rnd();
    double flop = 2.0 * n * n * n;
    for (int v = 0; v < NV; v++) {
      int th = V[v].threads ? V[v].threads : threads;
      if (last[v] * 8 > BUDGET_S) {
        printf("%s\t%d\t%d\t\t\t\t0\tskipped: about %.0f s expected\n", V[v].name, th, n, last[v] * 8);
        fflush(stdout);
        continue;
      }
      double t0 = now();
      V[v].f(n, A, B, C); /* warm-up, and the result that is checked */
      double first = now() - t0;
      double err = check(n, A, B, C);
      double t[7];
      int runs = first > 1.0 ? 0 : first > 0.2 ? 3 : 7;
      for (int r = 0; r < runs; r++) {
        t0 = now();
        V[v].f(n, A, B, C);
        t[r] = now() - t0;
      }
      if (!runs) { t[0] = first; runs = 1; }
      qsort(t, runs, sizeof(double), cmpd);
      double med = t[runs / 2];
      last[v] = med;
      printf("%s\t%d\t%d\t%.3f\t%.2f\t%.2e\t%d\t%s\n", V[v].name, th, n, med * 1e3, flop / med / 1e9, err, runs, err < 1e-2 ? "ok" : "WRONG");
      fflush(stdout);
    }
    free(A);
    free(B);
    free(C);
  }
  return 0;
}
