cmake_minimum_required(VERSION 3.16)

project(TrabajoGrupal)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -fopenmp")

find_package(fmt CONFIG REQUIRED)
find_package(SFML COMPONENTS Network Graphics Window Audio System CONFIG REQUIRED)

add_executable(grupal 
main.cpp
scanhs_serial.cpp
scanbl_serial.cpp
scanhs_simd.cpp
scanbl_simd.cpp
scanhs_openmp.cpp
scanbl_openmp.cpp
scanhs_openmp_simd.cpp
scanbl_openmp_simd.cpp
)

target_link_libraries(grupal PRIVATE 
    fmt::fmt
    SFML::Network SFML::Graphics SFML::Window SFML::Audio SFML::System)
