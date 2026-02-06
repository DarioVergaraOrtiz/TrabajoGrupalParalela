#pragma once

void hist_serial(const unsigned char* X, int N, int* H);
void hist_simd(const unsigned char* X, int N, int* H);
void hist_openmp(const unsigned char* X, int N, int* H);
void hist_openmp_simd(const unsigned char* X, int N, int* H);