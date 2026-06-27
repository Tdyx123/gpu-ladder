add_executable(
    e08_stream_pipeline
    main.cpp
    serial.cpp
    openmp.cpp
)

target_include_directories(
    e08_stream_pipeline
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(
    e08_stream_pipeline
    PRIVATE
        gpulab_cpp
        OpenMP::OpenMP_CXX
)

target_compile_features(
    e08_stream_pipeline
    PRIVATE
        cxx_std_20
)

add_test(
    NAME e08_stream_pipeline_serial_smoke
    COMMAND e08_stream_pipeline --implementation serial --size 1024 --warmup 1 --repeat 2
)

add_test(
    NAME e08_stream_pipeline_openmp_smoke
    COMMAND e08_stream_pipeline --implementation openmp --size 1024 --warmup 1 --repeat 2 --threads 2
)
