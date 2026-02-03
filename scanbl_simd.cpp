#include "scanbl_simd.h"
#include <immintrin.h>

void scanbl_simd(float *A, int N)
{

    for (int d = 1; d < N; d <<= 1)
    {
        int step = 2 * d;
        for (int i = 0; i <= N - step; i += step)
        {
            A[i + step - 1] += A[i + d - 1];
        }
    }

    A[N - 1] = 0;

    for (int d = N / 2; d >= 1; d >>= 1)
    {
        int step = 2 * d;
        for (int i = 0; i <= N - step; i += step)
        {
            float t = A[i + d - 1];
            A[i + d - 1] = A[i + step - 1];
            A[i + step - 1] += t;
        }
    }
}