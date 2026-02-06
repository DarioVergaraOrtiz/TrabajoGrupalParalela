#pragma once

void scanhs_serial(const float* X, float* Y, int N);
void scanhs_simd(const float* X, float* Y, int N);
void scanhs_openmp(const float* X, float* Y, int N);
void scanhs_openmp_simd(const float* X, float* Y, int N);
