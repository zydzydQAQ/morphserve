cmake_minimum_required(VERSION 3.16)
project(crossfade LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)
add_compile_options(-O2 -Wall -Wextra -Wpedantic -Werror)

# Plane 1: C++17 Control Plane (zero JSON, zero CUDA/OS deps).
add_library(crossfade_control SHARED
    cpp/control/topology_atlas.cc
    cpp/control/cluster_router.cc
    cpp/control/gpu_wait_queue.cc
    cpp/control/edf_scheduler.cc
    cpp/control/control_c_api.cc
)
target_include_directories(crossfade_control PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/cpp/control")
target_link_libraries(crossfade_control PUBLIC Threads::Threads)

# Plane 2: C++17 Systems Runtime (zero JSON, zero scheduling policy deps).
add_library(crossfade_runtime SHARED
    cpp/runtime/cuda_driver.cc
    cpp/runtime/numa_mirror.cc
    cpp/runtime/peer_transport.cc
    cpp/runtime/page_backend.cc
    cpp/runtime/tripool_vmm.cc
    cpp/runtime/runtime_c_api.cc
)
target_include_directories(crossfade_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/cpp/runtime")
target_link_libraries(crossfade_runtime PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

install(TARGETS crossfade_control crossfade_runtime LIBRARY DESTINATION lib)

option(CROSSFADE_BUILD_TESTS "Build Crossfade C++17 tests" ON)
if(CROSSFADE_BUILD_TESTS)
    enable_testing()
    find_package(GTest QUIET)

    add_executable(test_control tests/cpp/test_control.cc)
    target_link_libraries(test_control PRIVATE crossfade_control)
    target_include_directories(test_control PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp")

    add_executable(test_runtime tests/cpp/test_runtime.cc)
    target_link_libraries(test_runtime PRIVATE crossfade_runtime)
    target_include_directories(test_runtime PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp")

    if(GTest_FOUND)
        target_compile_definitions(test_control PRIVATE CROSSFADE_USE_GTEST=1)
        target_compile_definitions(test_runtime PRIVATE CROSSFADE_USE_GTEST=1)
        target_link_libraries(test_control PRIVATE GTest::gtest_main)
        target_link_libraries(test_runtime PRIVATE GTest::gtest_main)
    endif()

    add_test(NAME test_control COMMAND test_control)
    add_test(NAME test_runtime COMMAND test_runtime)
endif()
