#include "scanbl_openmp.h"
#include <omp.h>
#include <cmath>
#include <algorithm>

void scanbl_openmp(float *A, int N)
{
#pragma omp parallel
    {
        int thread_count = omp_get_num_threads();
        int thread_id = omp_get_thread_num();

        for (int d = 1; d < N; d <<= 1)
        {
            int step = 2 * d;
            int chunks = N / step;
            int delta = std::ceil(chunks * 1.0 / thread_count);
            int start = thread_id * delta;
            int end = std::min(start + delta, chunks);

            for (int k = start; k < end; k++)
            {
                A[(k * step) + step - 1] += A[(k * step) + d - 1];
            }
#pragma omp barrier
        }

        if (thread_id == 0)
        {
            A[N - 1] = 0;
        }
#pragma omp barrier

        for (int d = N / 2; d >= 1; d >>= 1)
        {
            int step = 2 * d;
            int chunks = N / step;
            int delta = std::ceil(chunks * 1.0 / thread_count);
            int start = thread_id * delta;
            int end = std::min(start + delta, chunks);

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