#pragma once

void scanbl_serial(float* Y, int N);
void scanbl_simd(float* Y, int N);
void scanbl_openmp(float* Y, int N);
void scanbl_openmp_simd(float* Y, int N);
