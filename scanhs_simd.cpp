#include "scanhs_simd.h"
#include <immintrin.h>
#include <vector>

void scanhs_simd(const float *X, float *Y, int N)
{
    for (int i = 0; i < N; i++)
        Y[i] = X[i];

    for (int d = 1; d < N; d <<= 1)
    {
        std::vector<float> temp(Y, Y + N);

        for (int i = d; i <= N - 8; i += 8)
        {
            __m256 current = _mm256_loadu_ps(&temp[i]);
            __m256 prev = _mm256_loadu_ps(&temp[i - d]);
            __m256 res = _mm256_add_ps(current, prev);
            _mm256_storeu_ps(&Y[i], res);
        }

        for (int i = std::max(d, (N / 8) * 8); i < N; i++)
        {
            Y[i] = temp[i] + temp[i - d];
        }
    }
}