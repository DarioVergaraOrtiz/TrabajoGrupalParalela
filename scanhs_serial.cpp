#include "scanhs_serial.h"

void scanhs_serial(const float *X, float *Y, int N){
    if(N <= 0) return;

    Y[0] = X[0];

    for(int i = 1; i < N; i++){
        Y[i] = Y[i-1] + X[i];
    }
}
