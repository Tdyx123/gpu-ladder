add_executable(
    e02_reduction
    main.cpp
    serial.cpp
    openmp.cpp
)

target_include_directories(
    e02_reduction
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(
    e02_reduction
    PRIVATE
        gpulab_cpp
        OpenMP::OpenMP_CXX
)

target_compile_features(
    e02_reduction
    PRIVATE
        cxx_std_20
)

add_test(
    NAME e02_reduction_serial_smoke
    COMMAND e02_reduction --implementation serial --size 1024 --warmup 1 --repeat 2
)

add_test(
    NAME e02_reduction_openmp_smoke
    COMMAND e02_reduction --implementation openmp --size 1024 --warmup 1 --repeat 2 --threads 2
)
