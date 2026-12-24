cmake_minimum_required(VERSION 3.10)
project(edge_llm_benchmark CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# RKLLM 运行库不放在本仓库，从官方 SDK 里取：<SDK>/rkllm-runtime/Linux/librkllm_api
set(RKLLM_API_PATH "" CACHE PATH "librkllm_api 目录（里面有 include 和 aarch64）")
if(NOT EXISTS "${RKLLM_API_PATH}/include/rkllm.h")
  message(FATAL_ERROR "找不到 rkllm.h，请加 -DRKLLM_API_PATH=<SDK>/rkllm-runtime/Linux/librkllm_api")
endif()

find_package(Threads REQUIRED)

add_executable(my_llm src/my_llm.cpp)
target_include_directories(my_llm PRIVATE ${RKLLM_API_PATH}/include)
target_compile_options(my_llm PRIVATE -Wall -Wextra)
# CMake 会把运行库目录写进 RPATH，在 build 目录里可以直接运行
target_link_libraries(my_llm PRIVATE ${RKLLM_API_PATH}/aarch64/librkllmrt.so Threads::Threads)
