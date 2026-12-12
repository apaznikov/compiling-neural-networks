/* Time the loops of loops.c, compiled separately with the same flags (no inlining across
   the two files). Prints a TSV record; BUILD names the flag set. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

void saxpy(int n, float a, const float *restrict x, float *restrict y);
float dot(int n, const float *x, const float *y);
void ukr4x4(int K, const float *restrict a, const float *restrict b, float *restrict c);
void recurrence(int n, float a, float *restrict x, const float *restrict y);

#ifndef BUILD
#define BUILD "unknown"
#endif
#ifndef FLAGS
#define FLAGS ""
#endif
#define N 4096   /* two arrays of 16 KiB: they stay in the L1 data cache */
#define K 256

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static float x[N], y[N], A[K * 4], B[K * 4], C[16];
static volatile float sink;

/* median over 7 batches of the time per call; a batch is long enough to be measurable */
#define TIME(call, reps, out) do { double t_[7]; \
    for (int r_ = 0; r_ < 7; r_++) { double t0_ = now(); for (long i_ = 0; i_ < (reps); i_++) { call; } t_[r_] = (now() - t0_) / (reps); } \
    qsort(t_, 7, sizeof(double), cmpd); out = t_[3]; } while (0)

int main(void) {
  for (int i = 0; i < N; i++) { x[i] = (i % 7) * 0.001f; y[i] = (i % 5) * 0.001f; }
  for (int i = 0; i < K * 4; i++) { A[i] = (i % 3) * 0.01f; B[i] = (i % 11) * 0.01f; }
  printf("# build\t%s\n# flags\t%s\n# compiler\t%s\n", BUILD, FLAGS, __VERSION__);
  printf("# n\t%d (saxpy, dot, recurrence); K = %d for ukr4x4\n", N, K);
  printf("# timing\tmedian of 7 batches, time per call\n");
  printf("table\tkernels\n");
  printf("kernel\tbuild\tn\tns_per_call\tns_per_element\tgflops\tflops_per_call\n");
  double t;
  TIME(saxpy(N, 1.0001f, x, y), 20000, t);
  printf("saxpy\t%s\t%d\t%.1f\t%.4f\t%.2f\t%d\n", BUILD, N, t * 1e9, t * 1e9 / N, 2.0 * N / t / 1e9, 2 * N);
  float s = 0;
  TIME(s += dot(N, x, y), 20000, t);
  sink = s;
  printf("dot\t%s\t%d\t%.1f\t%.4f\t%.2f\t%d\n", BUILD, N, t * 1e9, t * 1e9 / N, 2.0 * N / t / 1e9, 2 * N);
  TIME(ukr4x4(K, A, B, C), 50000, t);
  sink = C[5];
  printf("ukr4x4\t%s\t%d\t%.1f\t%.4f\t%.2f\t%d\n", BUILD, K, t * 1e9, t * 1e9 / K, 32.0 * K / t / 1e9, 32 * K);
  for (int i = 0; i < N; i++) x[i] = 0.0f;
  TIME(recurrence(N, 0.5f, x, y), 20000, t);
  printf("recurrence\t%s\t%d\t%.1f\t%.4f\t%.2f\t%d\n", BUILD, N, t * 1e9, t * 1e9 / N, 2.0 * (N - 1) / t / 1e9, 2 * (N - 1));
  return 0;
}
