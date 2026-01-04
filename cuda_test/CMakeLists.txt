cmake_minimum_required(VERSION 3.18)
project(cuda_test LANGUAGES CXX CUDA)

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CUDA_STANDARD 14)

# 设置构建类型为 Release（优化性能）
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# CUDA 优化选项
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -use_fast_math")
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3 -lineinfo")

# 查找 CUDA（自动检测）
find_package(CUDAToolkit REQUIRED)

# CUDA 可执行文件
add_executable(matrix_mul matrix_mul.cu)
target_link_libraries(matrix_mul CUDA::cudart)

add_executable(monte_carlo monte_carlo.cu)
target_link_libraries(monte_carlo CUDA::cudart)

add_executable(rolling_stats rolling_stats.cu)
target_link_libraries(rolling_stats CUDA::cudart)
