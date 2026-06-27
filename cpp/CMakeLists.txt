add_library(
    gpulab_cpp
    src/benchmark.cpp
    src/input.cpp
    src/result.cpp
)

target_include_directories(
    gpulab_cpp
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(
    gpulab_cpp
    PUBLIC
        cxx_std_20
)
