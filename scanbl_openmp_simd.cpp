#include "scanbl_openmp_simd.h"
#include <omp.h>

void scanbl_openmp_simd(float *A, int N){
    // -------- UP-SWEEP --------
    for(int d = 1; d < N; d <<= 1){
        #pragma omp parallel for simd
        for(int i = 0; i < N; i += 2*d){
            int right = i + 2*d - 1;
            int left  = i + d - 1;
            A[right] += A[left];
        }
    }

    // Raíz a cero (scan exclusivo)
    A[N-1] = 0;

    // -------- DOWN-SWEEP --------
    for(int d = N/2; d >= 1; d >>= 1){
        #pragma omp parallel for simd
        for(int i = 0; i < N; i += 2*d){
            int right = i + 2*d - 1;
            int left  = i + d - 1;

            float temp = A[left];
            A[left] = A[right];
            A[right] += temp;
        }
    }
}
