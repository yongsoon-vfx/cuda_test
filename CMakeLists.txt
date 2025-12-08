cmake_minimum_required(VERSION 3.18)
project(CudaMixbox LANGUAGES CXX CUDA)
include_directories( "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.4/include")
include_directories( "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1/include")

# 1. Set the C++ Standard (e.g., C++17)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 2. Set the CUDA Standard (e.g., C++17 for device code too)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Optional: Specify CUDA architecture (Auto-detects by default on newer CMake,
# but good to be explicit for distribution). 'native' targets your current GPU.
set(CMAKE_CUDA_ARCHITECTURES native)

# Set MSVC's runtime library flags for all targets in the project
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDebugDLL" CACHE STRING "MSVC runtime library" FORCE)
# Use MultiThreadedDebug (i.e. /MTd) if you prefer static linking


# 3. Define the executable and its sources
# Note: We list both the .cpp and .cu files here.
add_executable(cuda_test_app
    main.cpp
    kernels.cu
        dep/mixbox.cpp
)

# 4. Link specific CUDA libraries if needed (optional for basic runtime)
# The basic runtime (cudaMalloc, etc.) is usually linked automatically when
# LANGUAGES CUDA is enabled, but if you need libraries like cuBLAS or cuFFT:
# target_link_libraries(add_one PRIVATE CUDA::cublas)

# 5. Set include directories (if kernels.h is in a distinct folder)
# target_include_directories(add_one PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
