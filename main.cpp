#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include "scanhs_serial.h"
#include "scanbl_serial.h"

int main(){
    const int N = 1 << 20;
    std::vector<float> X(N), Y(N);

    for(int i=0;i<N;i++)
        X[i] = rand() % 10;

    char opcion;
    std::cout << "Seleccione algoritmo:\n";
    std::cout << "h - Hillis-Steele\n";
    std::cout << "b - Blelloch\n";
    std::cout << "Opcion: ";
    std::cin >> opcion;

    auto t1 = std::chrono::high_resolution_clock::now();

    if(opcion == 'h'){
        scanhs_serial(X.data(), Y.data(), N);
        std::cout << "Hillis-Steele ejecutado\n";
    }
    else if(opcion == 'b'){
        std::copy(X.begin(), X.end(), Y.begin());
        scanbl_serial(Y.data(), N);
        std::cout << "Blelloch ejecutado\n";
    }
    else{
        std::cout << "Opcion invalida\n";
        return 0;
    }

    auto t2 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> tiempo = t2 - t1;

    std::cout << "Tiempo: " << tiempo.count() << " segundos\n";
    std::cout << "Primeros 10 resultados:\n";
    for(int i=0;i<10;i++)
        std::cout << Y[i] << " ";
    std::cout << "\n";

    return 0;
}
