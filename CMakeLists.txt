cmake_minimum_required(VERSION 3.22)

project(
    gpu_ladder
    VERSION 0.1.0
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED COMPONENTS CXX)

enable_testing()

add_subdirectory(cpp)
add_subdirectory(examples)
