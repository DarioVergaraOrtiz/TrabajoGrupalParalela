#include "scanhs.h"
#include <omp.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <immintrin.h>

// -------- SERIAL --------
void scanhs_serial(const float *X, float *Y, int N)
{
    if (N <= 0)
        return;

    Y[0] = X[0];

    for (int i = 1; i < N; i++)
    {
        Y[i] = Y[i - 1] + X[i];
    }
}

// -------- SIMD --------
void scanhs_simd(const float *X, float *Y, int N)
{
    std::vector<float> T(N);

    // Copia inicial
    for (int i = 0; i < N; i++)
        Y[i] = X[i];

    for (int d = 1; d < N; d <<= 1)
    {
        // swap buffers (sin realloc)
        std::copy(Y, Y + N, T.begin());

        int i = d;

        for (; i <= N - 8; i += 8)
        {
            __m256 cur = _mm256_loadu_ps(&T[i]);
            __m256 prev = _mm256_loadu_ps(&T[i - d]);
            __m256 res = _mm256_add_ps(cur, prev);
            _mm256_storeu_ps(&Y[i], res);
        }

        for (; i < N; i++)
            Y[i] = T[i] + T[i - d];
    }
}

// -------- OPENMP --------
void scanhs_openmp(const float *X, float *Y, int N)
{
    for (int i = 0; i < N; i++)
        Y[i] = X[i];
    std::vector<float> T(N);

#pragma omp parallel
    {
        int thread_count = omp_get_num_threads();
        int thread_id = omp_get_thread_num();

        int delta = std::ceil(N * 1.0 / thread_count);
        int start = thread_id * delta;
        int end = std::min(start + delta, N);

        for (int d = 1; d < N; d <<= 1)
        {

            for (int i = start; i < end; i++)
                T[i] = Y[i];

#pragma omp barrier

            int local_start = std::max(start, d);
            for (int i = local_start; i < end; i++)
            {
                Y[i] = T[i] + T[i - d];
            }

#pragma omp barrier
        }
    }
}

// -------- OPENMP + SIMD --------
void scanhs_openmp_simd(const float *X, float *Y, int N)
{
// Copia inicial
#pragma omp parallel for
    for (int i = 0; i < N; i++)
        Y[i] = X[i];

    std::vector<float> T(N);

    // Hillis–Steele por niveles
    for (int d = 1; d < N; d <<= 1)
    {
// Copia Y -> T
#pragma omp parallel for
        for (int i = 0; i < N; i++)
            T[i] = Y[i];

// OpenMP + SIMD explícito
#pragma omp parallel
        {
            int tid = omp_get_thread_num();
            int nt = omp_get_num_threads();

            int start = (tid * N) / nt;
            int end = ((tid + 1) * N) / nt;

            int i = std::max(start, d);

            // SIMD explícito (AVX: 8 floats)
            for (; i <= end - 8; i += 8)
            {
                __m256 cur = _mm256_loadu_ps(&T[i]);
                __m256 prev = _mm256_loadu_ps(&T[i - d]);
                __m256 res = _mm256_add_ps(cur, prev);
                _mm256_storeu_ps(&Y[i], res);
            }

            // Resto escalar
            for (; i < end; i++)
            {
                Y[i] = T[i] + T[i - d];
            }
        }
    }
}
