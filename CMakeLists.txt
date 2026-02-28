cmake_minimum_required(VERSION 3.18)
project(tastyfish VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(TF_USE_CUDA      "Enable CUDA/GPU acceleration"         OFF)
option(TF_USE_MPI       "Enable MPI distributed support"        ON)
option(TF_USE_POLYSCOPE "Enable Polyscope 3-D viewer"          ON)
option(TF_USE_DART      "Enable DART physics engine"            ON)
option(TF_BUILD_TESTS   "Build unit tests"                    ON)

# ---------------------------------------------------------------------------
# Dependencies (via vcpkg)
# ---------------------------------------------------------------------------
find_package(Eigen3 CONFIG REQUIRED)
find_package(cereal CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)
find_package(unofficial-sqlite3 CONFIG REQUIRED)
find_package(hdf5 CONFIG REQUIRED)

message(STATUS "Eigen3 version: ${Eigen3_VERSION}")
message(STATUS "spdlog version: ${spdlog_VERSION}")

# ---------------------------------------------------------------------------
# DART physics engine (via vcpkg)
# ---------------------------------------------------------------------------
if(TF_USE_DART)
    find_package(DART CONFIG REQUIRED)
    message(STATUS "DART found: ${DART_VERSION}")
endif()

# ---------------------------------------------------------------------------
# Polyscope (fetched from GitHub – not in vcpkg)
# ---------------------------------------------------------------------------
if(TF_USE_POLYSCOPE)
    include(FetchContent)
    FetchContent_Declare(
        polyscope
        GIT_REPOSITORY https://github.com/nmwsharp/polyscope.git
        GIT_TAG        v2.3.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(polyscope)
    message(STATUS "Polyscope fetched (v2.3.0)")
endif()

# ---------------------------------------------------------------------------
# MPI (optional but on by default)
# ---------------------------------------------------------------------------
if(TF_USE_MPI)
    find_package(MPI REQUIRED COMPONENTS CXX)
    message(STATUS "MPI CXX compiler: ${MPI_CXX_COMPILER}")
endif()

# ---------------------------------------------------------------------------
# Core library
# ---------------------------------------------------------------------------
add_library(tastyfish
    src/tastyfish/genome.cpp
    src/tastyfish/sim_state.cpp
    src/tastyfish/pbd.cpp
)

target_include_directories(tastyfish
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(tastyfish PUBLIC
    Eigen3::Eigen
    cereal::cereal
    spdlog::spdlog
    unofficial::sqlite3::sqlite3
    hdf5::hdf5-static
)

if(TF_USE_POLYSCOPE)
    target_link_libraries(tastyfish PUBLIC polyscope)
    target_compile_definitions(tastyfish PUBLIC TF_HAS_POLYSCOPE=1)
endif()

if(TF_USE_DART)
    target_link_libraries(tastyfish PUBLIC dart)
    target_compile_definitions(tastyfish PUBLIC TF_HAS_DART=1)
endif()

if(TF_USE_MPI)
    target_link_libraries(tastyfish PUBLIC MPI::MPI_CXX)
    target_compile_definitions(tastyfish PUBLIC TF_HAS_MPI=1)
endif()

if(TF_USE_CUDA)
    target_compile_definitions(tastyfish PUBLIC TF_HAS_CUDA=1)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(TF_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
