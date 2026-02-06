#include "hist.h"
#include <omp.h>
#include <immintrin.h>
#include <vector>

// -------- SERIAL --------

void hist_serial(const unsigned char* X, int N, int* H)
{
    // Inicializar histograma
    for (int i = 0; i < 10; i++)
        H[i] = 0;

    for (int i = 0; i < N; i++)
    {
        int bin = X[i] / 26; // 256 / 10 ≈ 25.6
        if (bin > 9) bin = 9;
        H[bin]++;
    }
}

// -------- SIMD --------

void hist_simd(const unsigned char* X, int N, int* H)
{
    // Inicializar histograma
    for (int i = 0; i < 10; i++)
        H[i] = 0;

    const int VEC = 32; // AVX2: 32 bytes (32 uchar)

    int i = 0;
    unsigned char bins[VEC];

    for (; i <= N - VEC; i += VEC)
    {
        // Cargar 32 valores
        __m256i data = _mm256_loadu_si256((const __m256i*)(X + i));

        // Calcular bin = value / 26 (aprox)
        // Hacemos la división escalar luego (más simple y seguro)
        _mm256_storeu_si256((__m256i*)bins, data);

        for (int j = 0; j < VEC; j++)
        {
            int bin = bins[j] / 26;
            if (bin > 9) bin = 9;
            H[bin]++;
        }
    }

    // Resto
    for (; i < N; i++)
    {
        int bin = X[i] / 26;
        if (bin > 9) bin = 9;
        H[bin]++;
    }
}

// -------- OPENMP --------

void hist_openmp(const unsigned char* X, int N, int* H)
{
    // Inicializar histograma global
    for (int i = 0; i < 10; i++)
        H[i] = 0;

    int nthreads = omp_get_max_threads();
    std::vector<int> Hlocal(nthreads * 10, 0);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nt  = omp_get_num_threads();

        int start = (tid * N) / nt;
        int end   = ((tid + 1) * N) / nt;

        int* Hpriv = &Hlocal[tid * 10];

        for (int i = start; i < end; i++)
        {
            int bin = X[i] / 26;
            if (bin > 9) bin = 9;
            Hpriv[bin]++;
        }
    }

    // Reducción manual
    for (int t = 0; t < nthreads; t++)
        for (int i = 0; i < 10; i++)
            H[i] += Hlocal[t * 10 + i];
}

// -------- OPENMP + SIMD --------

void hist_openmp_simd(const unsigned char* X, int N, int* H)
{
    // Inicializar histograma global
    for (int i = 0; i < 10; i++)
        H[i] = 0;

#pragma omp parallel
    {
        int Hpriv[10] = {0};

        int i = 0;

        // --- SIMD: procesar 32 bytes a la vez ---
        #pragma omp for
        for (i = 0; i <= N - 32; i += 32)
        {
            __m256i v = _mm256_loadu_si256((__m256i const*)(X + i));

            unsigned char vals[32];
            _mm256_storeu_si256((__m256i*)vals, v);

            // Clasificación (escalar pero agrupada)
            for (int k = 0; k < 32; k++)
            {
                int bin = vals[k] / 26;
                if (bin > 9) bin = 9;
                Hpriv[bin]++;
            }
        }

        // --- Resto escalar ---
        #pragma omp for
        for (i = (N / 32) * 32; i < N; i++)
        {
            int bin = X[i] / 26;
            if (bin > 9) bin = 9;
            Hpriv[bin]++;
        }

        // --- Reducción ---
        #pragma omp critical
        {
            for (int b = 0; b < 10; b++)
                H[b] += Hpriv[b];
        }
    }
}
