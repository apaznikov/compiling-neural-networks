/* Small loops for the code generation chapter. Each one is compiled with clang -O3 under
   several flag sets (see run.sh) and its assembly and vectoriser remarks are recorded. */

/* y = a·x + y: independent iterations, the textbook vectorisable loop */
void saxpy(int n, float a, const float *restrict x, float *restrict y) {
  for (int i = 0; i < n; i++)
    y[i] = a * x[i] + y[i];
}

/* a sum of products: a reduction. Vectorising it adds the products in a different order,
   which float addition does not allow unless -ffast-math (or -fassociative-math) says so */
float dot(int n, const float *x, const float *y) {
  float s = 0.0f;
  for (int i = 0; i < n; i++)
    s += x[i] * y[i];
  return s;
}

/* a 4×4 block of C = A·B kept in registers while k runs: a is K×4 (column i of the block
   at a[k*4 + i]), b is K×4 (row k at b[k*4]), the result is added to c (4×4, row-major) */
void ukr4x4(int K, const float *restrict a, const float *restrict b, float *restrict c) {
  float acc[4][4] = {{0}};
  for (int k = 0; k < K; k++)
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++)
        acc[i][j] += a[k * 4 + i] * b[k * 4 + j];
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
      c[i * 4 + j] += acc[i][j];
}

/* x[i] depends on x[i-1]: a loop-carried dependence of distance 1, so iteration i cannot
   start before iteration i-1 has finished, and no vector of iterations can run at once */
void recurrence(int n, float a, float *restrict x, const float *restrict y) {
  for (int i = 1; i < n; i++)
    x[i] = a * x[i - 1] + y[i];
}
