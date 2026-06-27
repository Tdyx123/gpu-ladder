add_executable(
    e03_matrix_transpose
    main.cpp
    serial.cpp
    openmp.cpp
)

target_include_directories(
    e03_matrix_transpose
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(
    e03_matrix_transpose
    PRIVATE
        gpulab_cpp
        OpenMP::OpenMP_CXX
)

target_compile_features(
    e03_matrix_transpose
    PRIVATE
        cxx_std_20
)

add_test(
    NAME e03_matrix_transpose_serial_smoke
    COMMAND e03_matrix_transpose --implementation serial --size 1024 --warmup 1 --repeat 2
)

add_test(
    NAME e03_matrix_transpose_openmp_smoke
    COMMAND e03_matrix_transpose --implementation openmp --size 1024 --warmup 1 --repeat 2 --threads 2
)
