#include "scanbl_serial.h"
#include <vector>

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
