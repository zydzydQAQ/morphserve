cmake_minimum_required(VERSION 3.16)
project(crossfade LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)

set(CROSSFADE_CORE_WARNINGS -O2 -Wall -Wextra -Wpedantic -Werror)

# Plane 1: C++17 Control Plane (zero CUDA, zero VMM, zero libdl deps).
add_library(crossfade_control STATIC
    src/crossfade/control/topology_atlas.cc
    src/crossfade/control/cluster_router.cc
    src/crossfade/control/gpu_wait_queue.cc
    src/crossfade/control/edf_scheduler.cc
)
target_include_directories(crossfade_control PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(crossfade_control PRIVATE ${CROSSFADE_CORE_WARNINGS})
target_link_libraries(crossfade_control PUBLIC Threads::Threads)

# Plane 2: C++17 VMM & Transport Runtime (zero control-plane deps).
add_library(crossfade_vmm STATIC
    src/crossfade/vmm/page_backend.cc
    src/crossfade/vmm/numa_mirror.cc
    src/crossfade/vmm/peer_transport.cc
    src/crossfade/vmm/tripool_vmm.cc
)
target_include_directories(crossfade_vmm PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(crossfade_vmm PRIVATE ${CROSSFADE_CORE_WARNINGS})
target_link_libraries(crossfade_vmm PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

# pybind11 Python extensions (`crossfade._control` and `crossfade._vmm`).
option(CROSSFADE_BUILD_PYTHON "Build Crossfade pybind11 Python extensions" ON)
if(CROSSFADE_BUILD_PYTHON)
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
    if(NOT pybind11_DIR)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
            OUTPUT_VARIABLE _PYBIND11_CMAKE_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(_PYBIND11_CMAKE_DIR)
            set(pybind11_DIR "${_PYBIND11_CMAKE_DIR}")
        endif()
    endif()
    find_package(pybind11 CONFIG REQUIRED)

    pybind11_add_module(_control src/crossfade/control/bindings.cc)
    target_link_libraries(_control PRIVATE crossfade_control)
    target_compile_options(_control PRIVATE -O2 -Wall -Wextra)
    set_target_properties(_control PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    )

    pybind11_add_module(_vmm src/crossfade/vmm/bindings.cc)
    target_link_libraries(_vmm PRIVATE crossfade_vmm)
    target_compile_options(_vmm PRIVATE -O2 -Wall -Wextra)
    set_target_properties(_vmm PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    )
endif()

option(CROSSFADE_BUILD_TESTS "Build Crossfade C++17 tests" ON)
if(CROSSFADE_BUILD_TESTS)
    enable_testing()
    find_package(GTest QUIET)

    add_executable(test_control tests/cpp/test_control.cc)
    target_link_libraries(test_control PRIVATE crossfade_control)
    target_include_directories(test_control PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp")
    target_compile_options(test_control PRIVATE ${CROSSFADE_CORE_WARNINGS})
    set_target_properties(test_control PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    add_executable(test_vmm tests/cpp/test_vmm.cc)
    target_link_libraries(test_vmm PRIVATE crossfade_vmm)
    target_include_directories(test_vmm PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp")
    target_compile_options(test_vmm PRIVATE ${CROSSFADE_CORE_WARNINGS})
    set_target_properties(test_vmm PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    if(GTest_FOUND)
        target_compile_definitions(test_control PRIVATE CROSSFADE_USE_GTEST=1)
        target_compile_definitions(test_vmm PRIVATE CROSSFADE_USE_GTEST=1)
        target_link_libraries(test_control PRIVATE GTest::gtest_main)
        target_link_libraries(test_vmm PRIVATE GTest::gtest_main)
    endif()

    add_test(NAME test_control COMMAND test_control)
    add_test(NAME test_vmm COMMAND test_vmm)
endif()
