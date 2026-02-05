#include "scanhs_openmp_simd.h"
#include <vector>
#include <omp.h>

void scanhs_openmp_simd(const float *X, float *Y, int N){
    // Copia inicial
    #pragma omp parallel for simd
    for(int i = 0; i < N; i++)
        Y[i] = X[i];

    std::vector<float> temp(N);

    for(int d = 1; d < N; d <<= 1){
        // Copiamos Y -> temp
        #pragma omp parallel for simd
        for(int i = 0; i < N; i++)
            temp[i] = Y[i];

        // Etapa Hillis–Steele
        #pragma omp parallel for simd
        for(int i = d; i < N; i++){
            Y[i] = temp[i] + temp[i-d];
        }
    }
}