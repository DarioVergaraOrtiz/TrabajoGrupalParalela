#include "scanhs_openmp.h"
#include <omp.h>
#include <cmath>
#include <algorithm>
#include <vector>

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