#include "scanbl.h"
#include <immintrin.h>
#include <omp.h>
#include <cmath>
#include <algorithm>

// -------- SERIAL --------

void scanbl_serial(float *A, int N)
{

    for (int d = 1; d < N; d <<= 1)
    {
        for (int i = 0; i < N; i += 2 * d)
        {
            int right = i + 2 * d - 1;
            int left = i + d - 1;
            A[right] += A[left];
        }
    }

    A[N - 1] = 0;

    for (int d = N / 2; d >= 1; d >>= 1)
    {
        for (int i = 0; i < N; i += 2 * d)
        {
            int right = i + 2 * d - 1;
            int left = i + d - 1;

            float temp = A[left];
            A[left] = A[right];
            A[right] += temp;
        }
    }
}

// -------- SIMD --------

void scanbl_simd(float *A, int N)
{
    // ---------- UPSWEEP ----------
    for (int d = 1; d < N; d <<= 1)
    {
        int step = d << 1;

        for (int i = 0; i + 8 * step <= N; i += 8 * step)
        {
            // índices right y left para 8 chunks
            __m256 right = _mm256_set_ps(
                A[i + 7*step + step - 1],
                A[i + 6*step + step - 1],
                A[i + 5*step + step - 1],
                A[i + 4*step + step - 1],
                A[i + 3*step + step - 1],
                A[i + 2*step + step - 1],
                A[i + 1*step + step - 1],
                A[i + step - 1]
            );

            __m256 left = _mm256_set_ps(
                A[i + 7*step + d - 1],
                A[i + 6*step + d - 1],
                A[i + 5*step + d - 1],
                A[i + 4*step + d - 1],
                A[i + 3*step + d - 1],
                A[i + 2*step + d - 1],
                A[i + 1*step + d - 1],
                A[i + d - 1]
            );

            __m256 sum = _mm256_add_ps(right, left);

            // almacenar resultados
            float tmp[8];
            _mm256_storeu_ps(tmp, sum);

            for (int k = 0; k < 8; k++)
                A[i + k*step + step - 1] = tmp[7 - k];
        }

        // resto escalar
        for (int i = (N / step) * step; i < N; i += step)
            A[i + step - 1] += A[i + d - 1];
    }

    // exclusive
    A[N - 1] = 0;

    // ---------- DOWNSWEEP ----------
    for (int d = N >> 1; d >= 1; d >>= 1)
    {
        int step = d << 1;

        for (int i = 0; i + 8 * step <= N; i += 8 * step)
        {
            float t[8], l[8], r[8];

            for (int k = 0; k < 8; k++)
            {
                int base = i + k * step;
                l[k] = A[base + d - 1];
                r[k] = A[base + step - 1];
            }

            __m256 L = _mm256_loadu_ps(l);
            __m256 R = _mm256_loadu_ps(r);

            _mm256_storeu_ps(t, L);

            __m256 newR = _mm256_add_ps(R, L);

            _mm256_storeu_ps(r, newR);

            for (int k = 0; k < 8; k++)
            {
                int base = i + k * step;
                A[base + d - 1] = r[k] - t[k];
                A[base + step - 1] = r[k];
            }
        }

        // resto escalar
        for (int i = (N / step) * step; i < N; i += step)
        {
            float t = A[i + d - 1];
            A[i + d - 1] = A[i + step - 1];
            A[i + step - 1] += t;
        }
    }
}

// -------- OPENMP --------

void scanbl_openmp(float *A, int N)
{
#pragma omp parallel
    {
        const int thread_count = omp_get_num_threads();
        const int thread_id    = omp_get_thread_num();

        // -------- UPSWEEP --------
        for (int d = 1; d < N; d <<= 1)
        {
            const int step   = 2 * d;
            const int chunks = N / step;

            const int delta = static_cast<int>(
                std::ceil(chunks * 1.0 / thread_count)
            );

            const int start = thread_id * delta;
            const int end   = std::min(start + delta, chunks);

            for (int k = start; k < end; k++)
            {
                int i = k * step;
                A[i + step - 1] += A[i + d - 1];
            }

#pragma omp barrier
        }

        // Inicialización para scan exclusivo
        if (thread_id == 0)
            A[N - 1] = 0;

#pragma omp barrier

        // -------- DOWNSWEEP --------
        for (int d = N / 2; d >= 1; d >>= 1)
        {
            const int step   = 2 * d;
            const int chunks = N / step;

            const int delta = static_cast<int>(
                std::ceil(chunks * 1.0 / thread_count)
            );

            const int start = thread_id * delta;
            const int end   = std::min(start + delta, chunks);

            for (int k = start; k < end; k++)
            {
                int i = k * step;
                float t = A[i + d - 1];
                A[i + d - 1] = A[i + step - 1];
                A[i + step - 1] += t;
            }

#pragma omp barrier
        }
    }
}

// -------- OPENMP + SIMD --------

void scanbl_openmp_simd(float *A, int N)
{
#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nt  = omp_get_num_threads();

        // ================= UP-SWEEP =================
        for (int d = 1; d < N; d <<= 1)
        {
            const int step   = d << 1;
            const int chunks = N / step;

            const int start = (tid * chunks) / nt;
            const int end   = ((tid + 1) * chunks) / nt;

            int k = start;

            // ---- AVX: 8 chunks a la vez ----
            for (; k + 7 < end; k += 8)
            {
                int idx[8];
                for (int j = 0; j < 8; j++)
                    idx[j] = (k + j) * step;

                __m256 right = _mm256_set_ps(
                    A[idx[7] + step - 1],
                    A[idx[6] + step - 1],
                    A[idx[5] + step - 1],
                    A[idx[4] + step - 1],
                    A[idx[3] + step - 1],
                    A[idx[2] + step - 1],
                    A[idx[1] + step - 1],
                    A[idx[0] + step - 1]
                );

                __m256 left = _mm256_set_ps(
                    A[idx[7] + d - 1],
                    A[idx[6] + d - 1],
                    A[idx[5] + d - 1],
                    A[idx[4] + d - 1],
                    A[idx[3] + d - 1],
                    A[idx[2] + d - 1],
                    A[idx[1] + d - 1],
                    A[idx[0] + d - 1]
                );

                __m256 sum = _mm256_add_ps(right, left);

                float tmp[8];
                _mm256_storeu_ps(tmp, sum);

                for (int j = 0; j < 8; j++)
                    A[idx[j] + step - 1] = tmp[7 - j];
            }

            // ---- Resto escalar ----
            for (; k < end; k++)
            {
                int i = k * step;
                A[i + step - 1] += A[i + d - 1];
            }

#pragma omp barrier
        }

        // raíz a cero (exclusive scan)
        if (tid == 0)
            A[N - 1] = 0.0f;

#pragma omp barrier

        // ================= DOWN-SWEEP =================
        for (int d = N >> 1; d >= 1; d >>= 1)
        {
            const int step   = d << 1;
            const int chunks = N / step;

            const int start = (tid * chunks) / nt;
            const int end   = ((tid + 1) * chunks) / nt;

            for (int k = start; k < end; k++)
            {
                int i = k * step;
                float t = A[i + d - 1];
                A[i + d - 1] = A[i + step - 1];
                A[i + step - 1] += t;
            }

#pragma omp barrier
        }
    }
}

