#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>

#include "scanhs_serial.h"
#include "scanhs_simd.h"
#include "scanhs_openmp.h"

#include "scanbl_serial.h"
#include "scanbl_simd.h"
#include "scanbl_openmp.h"

int main()
{
    const int N = 1 << 20;
    std::vector<float> X(N), Y(N);

    for (int i = 0; i < N; i++)
        X[i] = (float)(rand() % 10);

    char alg, ver;
    std::string nombreAlg, nombreVer;

    std::cout << "========================================" << std::endl;
    std::cout << "   SISTEMA DE PROCESAMIENTO PARALELO    " << std::endl;
    std::cout << "========================================" << std::endl;

    std::cout << "\n Seleccione el Algoritmo:" << std::endl;
    std::cout << "    h - Hillis-Steele " << std::endl;
    std::cout << "    b - Blelloch      " << std::endl;
    std::cout << ">> Opcion: ";
    std::cin >> alg;

    std::cout << "\n Seleccione la VERSION de ejecucion:" << std::endl;
    std::cout << "    s - Serial " << std::endl;
    std::cout << "    v - SIMD " << std::endl;
    std::cout << "    o - OpenMP " << std::endl;
    std::cout << ">> Opcion: ";
    std::cin >> ver;

    std::cout << "\n----------------------------------------" << std::endl;
    std::cout << "Ejecutando..." << std::endl;

    auto t1 = std::chrono::high_resolution_clock::now();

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
        else
        {
            nombreVer = "OpenMP";
            scanhs_openmp(X.data(), Y.data(), N);
        }
    }
    else if (alg == 'b')
    {
        nombreAlg = "Blelloch";
        std::copy(X.begin(), X.end(), Y.begin()); 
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
        else
        {
            nombreVer = "OpenMP";
            scanbl_openmp(Y.data(), N);
        }
    }
    else
    {
        std::cout << "ERROR: Algoritmo no valido." << std::endl;
        return 1;
    }

    auto t2 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> tiempo = t2 - t1;

    std::cout << "Tiempo: " << tiempo.count() << " segundos\n";
    std::cout << "Primeros 10 resultados:\n";
    for (int i = 0; i < 10; i++)
        std::cout << Y[i] << " ";
    std::cout << "\n";

    return 0;
}
