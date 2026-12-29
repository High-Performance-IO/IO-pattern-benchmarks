cmake_minimum_required(VERSION 3.16)
project(capio_ai_training_bench LANGUAGES CXX)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenMP QUIET)
find_package(Threads REQUIRED)

function(configure_target target)
    target_compile_features(${target} PRIVATE cxx_std_17)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    target_link_libraries(${target} PUBLIC Threads::Threads)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(${target} PUBLIC OpenMP::OpenMP_CXX)
    endif()
endfunction()

add_library(train_core STATIC src/common.cpp src/mlp.cpp)
configure_target(train_core)
target_include_directories(train_core PUBLIC src)

foreach(stage preprocess train validate)
    add_executable(${stage} src/${stage}.cpp)
    configure_target(${stage})
    target_link_libraries(${stage} PRIVATE train_core)
endforeach()

include(CTest)
if(BUILD_TESTING)
    add_test(
        NAME local_standard
        COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_local.py"
            --no-tui --mode standard --skip-build
            --train-samples 2000 --val-samples 500
            --hidden 64 --epochs 5 --lr 0.04 --min-accuracy 0.88
    )
    set_tests_properties(local_standard PROPERTIES
        ENVIRONMENT "BUILD_DIR=${CMAKE_BINARY_DIR}"
        WORKING_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
