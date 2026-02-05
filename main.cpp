#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <omp.h>

// Hillis–Steele
#include "scanhs_serial.h"
#include "scanhs_simd.h"
#include "scanhs_openmp.h"
#include "scanhs_openmp_simd.h"

// Blelloch
#include "scanbl_serial.h"
#include "scanbl_simd.h"
#include "scanbl_openmp.h"
#include "scanbl_openmp_simd.h"

int main()
{
    // ================= CONFIGURACION =================
    const int N   = 1 << 24;   // ~16 millones (potencia de 2)
    const int REP = 5;         // repeticiones para promedio
    // =================================================

    std::vector<float> X(N), Y(N);

    for (int i = 0; i < N; i++)
        X[i] = (float)(rand() % 10);

    // OpenMP detecta automaticamente los hilos
    int threads = omp_get_max_threads();

    char alg, ver;
    std::string nombreAlg, nombreVer;

    std::cout << "========================================\n";
    std::cout << "   BENCHMARK SCAN PARALELO              \n";
    std::cout << "========================================\n";
    std::cout << "Elementos (N): " << N << "\n";
    std::cout << "Hilos OpenMP detectados: " << threads << "\n\n";

    std::cout << "Seleccione el Algoritmo:\n";
    std::cout << "  h - Hillis-Steele\n";
    std::cout << "  b - Blelloch\n";
    std::cout << ">> Opcion: ";
    std::cin >> alg;

    std::cout << "\nSeleccione la VERSION:\n";
    std::cout << "  s - Serial\n";
    std::cout << "  v - SIMD\n";
    std::cout << "  o - OpenMP\n";
    std::cout << "  p - OpenMP + SIMD\n";
    std::cout << ">> Opcion: ";
    std::cin >> ver;

    double total = 0.0;

    for (int r = 0; r < REP; r++)
    {
        if (alg == 'b')
            std::copy(X.begin(), X.end(), Y.begin());

        auto t1 = std::chrono::high_resolution_clock::now();

        // ---------------- EJECUCION ----------------
        if (alg == 'h')
        {
            nombreAlg = "Hillis-Steele";

            if (ver == 's')
            {
                nombreVer = "Serial";
                scanhs_serial(X.data(), Y.data(), N);
            }
            else if (ver == 'v')
            {
                nombreVer = "SIMD";
                scanhs_simd(X.data(), Y.data(), N);
            }
            else if (ver == 'o')
            {
                nombreVer = "OpenMP";
                scanhs_openmp(X.data(), Y.data(), N);
            }
            else if (ver == 'p')
            {
                nombreVer = "OpenMP + SIMD";
                scanhs_openmp_simd(X.data(), Y.data(), N);
            }
            else
            {
                std::cout << "ERROR: Version no valida.\n";
                return 1;
            }
        }
        else if (alg == 'b')
        {
            nombreAlg = "Blelloch";

            if (ver == 's')
            {
                nombreVer = "Serial";
                scanbl_serial(Y.data(), N);
            }
            else if (ver == 'v')
            {
                nombreVer = "SIMD";
                scanbl_simd(Y.data(), N);
            }
            else if (ver == 'o')
            {
                nombreVer = "OpenMP";
                scanbl_openmp(Y.data(), N);
            }
            else if (ver == 'p')
            {
                nombreVer = "OpenMP + SIMD";
                scanbl_openmp_simd(Y.data(), N);
            }
            else
            {
                std::cout << "ERROR: Version no valida.\n";
                return 1;
            }
        }
        else
        {
            std::cout << "ERROR: Algoritmo no valido.\n";
            return 1;
        }
        // ------------------------------------------------

        auto t2 = std::chrono::high_resolution_clock::now();
        total += std::chrono::duration<double>(t2 - t1).count();
    }

    double promedio = total / REP;

    // Evitar que el compilador elimine el cálculo
    volatile float checksum = 0.0f;
    for (int i = 0; i < N; i++)
        checksum += Y[i];

    std::cout << "\n----------------------------------------\n";
    std::cout << "Algoritmo : " << nombreAlg << "\n";
    std::cout << "Version   : " << nombreVer << "\n";
    std::cout << "Repeticiones: " << REP << "\n";
    std::cout << "Tiempo promedio: " << promedio << " segundos\n";
    std::cout << "Checksum  : " << checksum << "\n";

    return 0;
}
