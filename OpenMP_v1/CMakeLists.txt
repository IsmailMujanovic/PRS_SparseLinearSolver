cmake_minimum_required(VERSION 3.16)
project(PRSSparseSolver LANGUAGES CXX)

if(POLICY CMP0144)
    cmake_policy(SET CMP0144 NEW)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(PRS_ENABLE_PROFILE "Print wall-clock timings for solver phases" OFF)
option(PRS_ENABLE_PREFETCH "Enable custom software prefetch in the numeric kernel" OFF)
set(PRS_PREFETCH_DISTANCE "8" CACHE STRING "Software prefetch lookahead distance in elements")
set(PRS_PREFETCH_SITES "1" CACHE STRING "Software prefetch site bitmask (see include/prefetch.hpp)")
set(PRS_PREFETCH_WRITE_HINT "1" CACHE STRING "Use prefetchw (1) or prefetcht0 (0) for write destinations")

if(PRS_ENABLE_PREFETCH)
    set(PRS_PREFETCH_DEFINITIONS
        PRS_ENABLE_PREFETCH=1
        PRS_PREFETCH_DISTANCE=${PRS_PREFETCH_DISTANCE}
        PRS_PREFETCH_SITES=${PRS_PREFETCH_SITES}
        PRS_PREFETCH_WRITE_HINT=${PRS_PREFETCH_WRITE_HINT})
else()
    set(PRS_PREFETCH_DEFINITIONS PRS_ENABLE_PREFETCH=0)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(SOLVER_SOURCES
    src/matrix.cpp
    src/amd.cpp
    src/md.cpp
    src/permute.cpp
    src/symbolic.cpp
    src/numeric.cpp)

add_library(prs_solver STATIC ${SOLVER_SOURCES})
target_include_directories(prs_solver PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(prs_solver PRIVATE ${PRS_PREFETCH_DEFINITIONS})

find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(prs_solver PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(program
    src/main.cpp
    src/validate.cpp)
target_link_libraries(program PRIVATE prs_solver)

function(add_pegase_program target matrix_number matrix_source)
    add_executable(${target} src/main.cpp src/validate.cpp ${matrix_source})
    target_link_libraries(${target} PRIVATE prs_solver)
    target_compile_definitions(${target} PRIVATE
        PRS_ENABLE_PROFILE=1
        PRS_WITH_PEGASE_MATRICES=1
        PRS_PEGASE_MATRIX=${matrix_number})
endfunction()

add_pegase_program(program_pegase_2 2 matrices/pegase_2_complex_csc.cpp)
add_pegase_program(program_pegase_6 6 matrices/pegase_6_complex_csc.cpp)
add_pegase_program(program_pegase_8 8 matrices/pegase_8_complex_csc.cpp)

add_executable(convert_matrices tools/convert_matrices.cpp)
target_link_libraries(convert_matrices PRIVATE prs_solver)

if(PRS_ENABLE_PROFILE)
    target_compile_definitions(program PRIVATE PRS_ENABLE_PROFILE=1)
endif()

add_executable(bench
    benchmark/bench_superlu.cpp
    benchmark/superlu_adapter.cpp)
target_include_directories(bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmark)
target_link_libraries(bench PRIVATE prs_solver)

add_executable(bench_phases benchmark/bench_phases.cpp)
target_include_directories(bench_phases PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(bench_phases PRIVATE ${PRS_PREFETCH_DEFINITIONS})
target_link_libraries(bench_phases PRIVATE prs_solver)

if(MSVC)
    target_compile_options(program PRIVATE /utf-8)
    target_compile_options(program_pegase_2 PRIVATE /utf-8)
    target_compile_options(program_pegase_6 PRIVATE /utf-8)
    target_compile_options(program_pegase_8 PRIVATE /utf-8)
    target_compile_options(convert_matrices PRIVATE /utf-8)
    target_compile_options(bench PRIVATE /utf-8)
    target_compile_options(bench_phases PRIVATE /utf-8)
else()
    target_compile_options(prs_solver PRIVATE -fno-omit-frame-pointer)
    target_compile_options(program PRIVATE -fno-omit-frame-pointer)
    target_compile_options(program_pegase_2 PRIVATE -fno-omit-frame-pointer)
    target_compile_options(program_pegase_6 PRIVATE -fno-omit-frame-pointer)
    target_compile_options(program_pegase_8 PRIVATE -fno-omit-frame-pointer)
    target_compile_options(convert_matrices PRIVATE -fno-omit-frame-pointer)
    target_compile_options(bench_phases PRIVATE -fno-omit-frame-pointer)
endif()

set(SUPERLU_ROOT "" CACHE PATH "SuperLU installation prefix")
set(SUPERLU_INCLUDE_DIR "" CACHE PATH "Directory containing slu_zdefs.h")
set(SUPERLU_LIBRARY "" CACHE FILEPATH "SuperLU library")
set(SUPERLU_BLAS_LIBRARIES "" CACHE STRING "BLAS libraries required by SuperLU")

if(SUPERLU_ROOT)
    list(PREPEND CMAKE_PREFIX_PATH "${SUPERLU_ROOT}")
endif()

find_package(superlu CONFIG QUIET)
if(NOT superlu_FOUND)
    find_package(SuperLU CONFIG QUIET)
endif()

if(TARGET superlu::superlu)
    set(SUPERLU_TARGET superlu::superlu)
elseif(TARGET SuperLU::SuperLU)
    set(SUPERLU_TARGET SuperLU::SuperLU)
elseif(TARGET superlu)
    set(SUPERLU_TARGET superlu)
endif()

if(NOT SUPERLU_TARGET)
    if(NOT SUPERLU_INCLUDE_DIR)
        find_path(SUPERLU_INCLUDE_DIR NAMES slu_zdefs.h
            HINTS
                "${SUPERLU_ROOT}/include"
                "${SUPERLU_ROOT}/include/superlu"
            PATHS
                /usr/include
                /usr/include/superlu
                /usr/local/include
                /usr/local/include/superlu)
    endif()

    if(NOT SUPERLU_LIBRARY)
        find_library(SUPERLU_LIBRARY NAMES superlu
            HINTS
                "${SUPERLU_ROOT}/lib"
                "${SUPERLU_ROOT}/lib64"
                "${SUPERLU_ROOT}/lib/x64"
            PATHS
                /usr/lib
                /usr/local/lib)
    endif()

    if(NOT SUPERLU_INCLUDE_DIR OR NOT SUPERLU_LIBRARY)
        message(FATAL_ERROR
            "SuperLU was not found. Set SUPERLU_ROOT, or set SUPERLU_INCLUDE_DIR and SUPERLU_LIBRARY.")
    endif()

    add_library(prs_superlu UNKNOWN IMPORTED)
    set_target_properties(prs_superlu PROPERTIES
        IMPORTED_LOCATION "${SUPERLU_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${SUPERLU_INCLUDE_DIR}")
    set(SUPERLU_TARGET prs_superlu)

    if(SUPERLU_BLAS_LIBRARIES)
        set_property(TARGET prs_superlu APPEND PROPERTY
            INTERFACE_LINK_LIBRARIES ${SUPERLU_BLAS_LIBRARIES})
    else()
        find_package(BLAS QUIET)
        if(BLAS_FOUND)
            set_property(TARGET prs_superlu APPEND PROPERTY
                INTERFACE_LINK_LIBRARIES BLAS::BLAS)
        else()
            find_library(PRS_BLAS_LIBRARY NAMES openblas blas
                HINTS
                    "${SUPERLU_ROOT}/lib"
                    "${SUPERLU_ROOT}/lib64")
            if(PRS_BLAS_LIBRARY)
                set_property(TARGET prs_superlu APPEND PROPERTY
                    INTERFACE_LINK_LIBRARIES "${PRS_BLAS_LIBRARY}")
            endif()
        endif()
    endif()
endif()

target_link_libraries(bench PRIVATE ${SUPERLU_TARGET})
