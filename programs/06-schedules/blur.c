/* One algorithm, several schedules: the two-stage 3×3 box blur of the Halide paper,
       bx(x, y)  = (in(x-1, y) + in(x, y) + in(x+1, y)) / 3
       out(x, y) = (bx(x, y-1) + bx(x, y) + bx(x, y+1)) / 3
   on a W×H float image (the border of one pixel is left out). Every schedule computes the
   same values in the same order of additions, so the results are bit-identical; only the
   order of the loops, the place where bx is stored and the vector width change.

   Schedules:
     root_rows     bx for the whole image first (a full intermediate image), then out; rows outer
     root_cols     the same, loops interchanged: columns outer, so every access strides by W
     inline        bx is not stored: out recomputes it, three times per pixel
     tiled_T       out in T×T tiles; for each tile, bx of its T+2 rows is computed into a small
                   buffer just before it is used (compute_at in Halide's terms)
     tiled64_vW    tiled_64 with the inner x loops vectorised at width W (1 means not vectorised)
   Output: a TSV record (see programs/README.md). */
#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define W 4096
#define H 2048

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static const float third = 1.0f / 3.0f;
#define BX(in, x, y) (((in)[(y) * W + (x) - 1] + (in)[(y) * W + (x)] + (in)[(y) * W + (x) + 1]) * third)

static float *bx_full;

static void root_rows(const float *in, float *out) {
  for (int y = 0; y < H; y++)
    for (int x = 1; x < W - 1; x++) bx_full[y * W + x] = BX(in, x, y);
  for (int y = 1; y < H - 1; y++)
    for (int x = 1; x < W - 1; x++)
      out[y * W + x] = (bx_full[(y - 1) * W + x] + bx_full[y * W + x] + bx_full[(y + 1) * W + x]) * third;
}

static void root_cols(const float *in, float *out) {
  for (int x = 1; x < W - 1; x++)
    for (int y = 0; y < H; y++) bx_full[y * W + x] = BX(in, x, y);
  for (int x = 1; x < W - 1; x++)
    for (int y = 1; y < H - 1; y++)
      out[y * W + x] = (bx_full[(y - 1) * W + x] + bx_full[y * W + x] + bx_full[(y + 1) * W + x]) * third;
}

static void inline_all(const float *in, float *out) {
  for (int y = 1; y < H - 1; y++)
    for (int x = 1; x < W - 1; x++)
      out[y * W + x] = (BX(in, x, y - 1) + BX(in, x, y) + BX(in, x, y + 1)) * third;
}

/* tiles of T rows × T columns; buf holds bx for rows y0-1 .. y0+T of the tile's columns */
#define TILED(NAME, PRAGMA)                                                                   \
  static void NAME(const float *in, float *out, int T) {                                      \
    float *buf = malloc(sizeof(float) * (T + 2) * T);                                         \
    for (int y0 = 1; y0 < H - 1; y0 += T)                                                     \
      for (int x0 = 1; x0 < W - 1; x0 += T) {                                                 \
        int th = H - 1 - y0 < T ? H - 1 - y0 : T, tw = W - 1 - x0 < T ? W - 1 - x0 : T;       \
        for (int r = 0; r < th + 2; r++) {                                                    \
          const int y = y0 - 1 + r;                                                           \
          float *b = buf + r * T;                                                             \
          PRAGMA                                                                              \
          for (int c = 0; c < tw; c++) b[c] = BX(in, x0 + c, y);                              \
        }                                                                                     \
        for (int r = 0; r < th; r++) {                                                        \
          float *o = out + (y0 + r) * W + x0;                                                 \
          const float *b0 = buf + r * T, *b1 = b0 + T, *b2 = b1 + T;                          \
          PRAGMA                                                                              \
          for (int c = 0; c < tw; c++) o[c] = (b0[c] + b1[c] + b2[c]) * third;                \
        }                                                                                     \
      }                                                                                       \
    free(buf);                                                                                \
  }
#define P(x) _Pragma(#x)
TILED(tiled, )
TILED(tiled_v1, P(clang loop vectorize(disable) interleave(disable)))
TILED(tiled_v4, P(clang loop vectorize_width(4) interleave_count(1)))
TILED(tiled_v8, P(clang loop vectorize_width(8) interleave_count(1)))
TILED(tiled_v16, P(clang loop vectorize_width(16) interleave_count(1)))

typedef void (*sched_t)(const float *, float *);
typedef void (*tsched_t)(const float *, float *, int);

static double run(const char *name, const char *param, sched_t f, tsched_t g, int T, const float *in, float *out, const float *ref) {
  double t[5];
  memset(out, 0, sizeof(float) * W * H);
  for (int r = 0; r < 5; r++) {
    double t0 = now();
    if (f) f(in, out); else g(in, out, T);
    t[r] = now() - t0;
  }
  qsort(t, 5, sizeof(double), cmpd);
  double err = 0;
  long same = 0, tot = 0;
  for (int y = 1; y < H - 1; y++)
    for (int x = 1; x < W - 1; x++) {
      double e = fabs((double)out[y * W + x] - ref[y * W + x]);
      if (!(e <= err)) err = e;
      same += out[y * W + x] == ref[y * W + x];
      tot++;
    }
  double px = (double)(W - 2) * (H - 2);
  printf("%s\t%s\t%.3f\t%.3f\t%.2e\t%.6f\n", name, param, t[2] * 1e3, px / t[2] / 1e9, err, (double)same / tot);
  fflush(stdout);
  return t[2];
}

int main(void) {
  float *in = malloc(sizeof(float) * W * H), *out = malloc(sizeof(float) * W * H), *ref = malloc(sizeof(float) * W * H);
  bx_full = malloc(sizeof(float) * W * H);
  unsigned s = 1;
  for (long i = 0; i < (long)W * H; i++) { s = s * 1664525u + 1013904223u; in[i] = (float)(s / 2147483648.0 - 1.0); }
  memset(ref, 0, sizeof(float) * W * H);
  root_rows(in, ref);
  printf("# image\t%d x %d float32 (%.0f MiB in, %.0f MiB out)\n", W, H, W * H * 4 / 1048576.0, W * H * 4 / 1048576.0);
  printf("# compiler\t%s\n", __VERSION__);
  printf("# timing\tmedian of 5 runs; gpix_per_s counts the (W-2)(H-2) output pixels\n");
  printf("# check\tagainst root_rows: max |difference| and the fraction of bit-identical pixels\n");
  printf("table\tschedules\n");
  printf("schedule\tparam\tms\tgpix_per_s\tmax_abs_diff\tbit_identical\n");
  run("root_rows", "-", root_rows, NULL, 0, in, out, ref);
  run("root_cols", "-", root_cols, NULL, 0, in, out, ref);
  run("inline", "-", inline_all, NULL, 0, in, out, ref);
  int Ts[] = {8, 16, 32, 64, 128, 256, 512};
  char p[32];
  for (int i = 0; i < 7; i++) { snprintf(p, sizeof p, "T=%d", Ts[i]); run("tiled", p, NULL, tiled, Ts[i], in, out, ref); }
  run("tiled64_vec", "W=1", NULL, tiled_v1, 64, in, out, ref);
  run("tiled64_vec", "W=4", NULL, tiled_v4, 64, in, out, ref);
  run("tiled64_vec", "W=8", NULL, tiled_v8, 64, in, out, ref);
  run("tiled64_vec", "W=16", NULL, tiled_v16, 64, in, out, ref);
  return 0;
}
