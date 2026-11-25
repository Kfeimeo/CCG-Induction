cmake_minimum_required(VERSION 3.18)
project(ccg_cuda_io LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89)
endif()

find_package(JNI REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_library(ccg_cuda_io SHARED
  cuda_io.cu
  jni_cuda_io.cpp
)

target_include_directories(ccg_cuda_io PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${JNI_INCLUDE_DIRS}
)

target_link_libraries(ccg_cuda_io PRIVATE CUDA::cudart)

set_target_properties(ccg_cuda_io PROPERTIES
  PREFIX ""
  OUTPUT_NAME "ccg_cuda_io"
  CUDA_SEPARABLE_COMPILATION OFF
)

if(UNIX)
  set_target_properties(ccg_cuda_io PROPERTIES PREFIX "lib")
endif()
