add_executable(
    e05_stencil_2d
    main.cpp
    serial.cpp
    openmp.cpp
)

target_include_directories(
    e05_stencil_2d
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(
    e05_stencil_2d
    PRIVATE
        gpulab_cpp
        OpenMP::OpenMP_CXX
)

target_compile_features(
    e05_stencil_2d
    PRIVATE
        cxx_std_20
)

add_test(
    NAME e05_stencil_2d_serial_smoke
    COMMAND e05_stencil_2d --implementation serial --size 1024 --warmup 1 --repeat 2
)

add_test(
    NAME e05_stencil_2d_openmp_smoke
    COMMAND e05_stencil_2d --implementation openmp --size 1024 --warmup 1 --repeat 2 --threads 2
)
