add_executable(
    e01_vector_add
    main.cpp
    serial.cpp
    openmp.cpp
)

target_include_directories(
    e01_vector_add
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(
    e01_vector_add
    PRIVATE
        gpulab_cpp
        OpenMP::OpenMP_CXX
)

target_compile_features(
    e01_vector_add
    PRIVATE
        cxx_std_20
)

add_test(
    NAME e01_vector_add_serial_smoke
    COMMAND e01_vector_add --implementation serial --size 1024 --warmup 1 --repeat 2
)

add_test(
    NAME e01_vector_add_openmp_smoke
    COMMAND e01_vector_add --implementation openmp --size 1024 --warmup 1 --repeat 2 --threads 2
)
