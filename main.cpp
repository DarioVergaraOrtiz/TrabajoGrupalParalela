#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <omp.h>

// Scan Hillis–Steele
#include "scan/scanhs.h"

// Scan Blelloch
#include "scan/scanbl.h"

// Histograma
#include "histogram/hist.h"

int main()
{
    // ================= CONFIGURACION =================
    const int N = 1 << 24; // ~16 millones
    const int REP = 5;
    // =================================================

    // Datos para scan
    std::vector<float> X(N), Y(N);

    // Datos para histograma
    std::vector<unsigned char> Ximg(N);
    int H[10];

    for (int i = 0; i < N; i++)
    {
        X[i] = static_cast<float>(rand() % 10);
        Ximg[i] = static_cast<unsigned char>(rand() % 256);
    }

    int threads = omp_get_max_threads();

    char alg, ver;
    std::string nombreAlg, nombreVer;

    std::cout << "========================================\n";
    std::cout << "   BENCHMARK PARALELO                   \n";
    std::cout << "========================================\n";
    std::cout << "Elementos (N): " << N << "\n";
    std::cout << "Hilos OpenMP detectados: " << threads << "\n\n";

    std::cout << "Seleccione el Algoritmo:\n";
    std::cout << "  h - Hillis-Steele (Scan)\n";
    std::cout << "  b - Blelloch (Scan)\n";
    std::cout << "  g - Histograma\n";
    std::cout << ">> Opcion: ";
    std::cin >> alg;

    // SIEMPRE pedir version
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
        auto t1 = std::chrono::high_resolution_clock::now();

        // ================= EJECUCION =================
        switch (alg)
        {
        case 'h': // Hillis–Steele
            nombreAlg = "Hillis-Steele";
            switch (ver)
            {
            case 's':
                nombreVer = "Serial";
                scanhs_serial(X.data(), Y.data(), N);
                break;
            case 'v':
                nombreVer = "SIMD";
                scanhs_simd(X.data(), Y.data(), N);
                break;
            case 'o':
                nombreVer = "OpenMP";
                scanhs_openmp(X.data(), Y.data(), N);
                break;
            case 'p':
                nombreVer = "OpenMP + SIMD";
                scanhs_openmp_simd(X.data(), Y.data(), N);
                break;
            default:
                std::cout << "ERROR: Version no valida.\n";
                return 1;
            }
            break;

        case 'b': // Blelloch
            nombreAlg = "Blelloch";
            std::copy(X.begin(), X.end(), Y.begin());
            switch (ver)
            {
            case 's':
                nombreVer = "Serial";
                scanbl_serial(Y.data(), N);
                break;
            case 'v':
                nombreVer = "SIMD";
                scanbl_simd(Y.data(), N);
                break;
            case 'o':
                nombreVer = "OpenMP";
                scanbl_openmp(Y.data(), N);
                break;
            case 'p':
                nombreVer = "OpenMP + SIMD";
                scanbl_openmp_simd(Y.data(), N);
                break;
            default:
                std::cout << "ERROR: Version no valida.\n";
                return 1;
            }
            break;

        case 'g':
            nombreAlg = "Histograma";
            switch (ver)
            {
            case 's':
                nombreVer = "Serial";
                hist_serial(Ximg.data(), N, H);
                break;
            case 'v':
                nombreVer = "SIMD";
                hist_simd(Ximg.data(), N, H);
                break;
            case 'o':
                nombreVer = "OpenMP (region)";
                hist_openmp(Ximg.data(), N, H);
                break;
            case 'p':
                nombreVer = "OpenMP + SIMD";
                hist_openmp_simd(Ximg.data(), N, H);
                break;
            default:
                std::cout << "ERROR: Version no valida para Histograma.\n";
                return 1;
            }
            break;

        default:
            std::cout << "ERROR: Algoritmo no valido.\n";
            return 1;
        }
        // =============================================

        auto t2 = std::chrono::high_resolution_clock::now();
        total += std::chrono::duration<double>(t2 - t1).count();
    }

    double promedio = total / REP;

    // -------- CHECKSUM --------
    volatile double checksum = 0.0;
    if (alg == 'g')
    {
        for (int i = 0; i < 10; i++)
            checksum += H[i];
    }
    else
    {
        for (int i = 0; i < N; i++)
            checksum += Y[i];
    }

    std::cout << "\n----------------------------------------\n";
    std::cout << "Algoritmo : " << nombreAlg << "\n";
    std::cout << "Version   : " << nombreVer << "\n";
    std::cout << "Repeticiones: " << REP << "\n";
    std::cout << "Tiempo promedio: " << promedio << " segundos\n";
    std::cout << "Checksum  : " << checksum << "\n";

    if (alg == 'g')
    {
        std::cout << "\nHistograma (10 barras):\n";
        for (int i = 0; i < 10; i++)
        {
            int inicio = i * 26;
            int fin = (i == 9) ? 255 : (inicio + 25);

            std::cout << "Barra " << i
                      << " | Rango [" << inicio << " - " << fin << "]"
                      << " | Cantidad: " << H[i] << "\n";
        }
    }

    return 0;
}
