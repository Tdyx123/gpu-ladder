add_executable(
    e07_prefix_sum
    main.cpp
    serial.cpp
    openmp.cpp
)

target_include_directories(
    e07_prefix_sum
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(
    e07_prefix_sum
    PRIVATE
        gpulab_cpp
        OpenMP::OpenMP_CXX
)

target_compile_features(
    e07_prefix_sum
    PRIVATE
        cxx_std_20
)

add_test(
    NAME e07_prefix_sum_serial_smoke
    COMMAND e07_prefix_sum --implementation serial --size 1024 --warmup 1 --repeat 2
)

add_test(
    NAME e07_prefix_sum_openmp_smoke
    COMMAND e07_prefix_sum --implementation openmp --size 1024 --warmup 1 --repeat 2 --threads 2
)
