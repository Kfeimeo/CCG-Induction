cmake_minimum_required(VERSION 3.24)
if(WIN32)
  set(CMAKE_TOOLCHAIN_FILE "E:/vcpkg/scripts/buildsystems/vcpkg.cmake")
endif()
project(ccgi VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(CCGI_BUILD_TESTS "Build the unit tests" ON)
option(CCGI_WERROR "Treat warnings as errors" OFF)
option(CCGI_ENABLE_CUDA "Build the GPU backend of inside-outside (needs the CUDA toolkit)" OFF)
set(CCGI_SANITIZE "" CACHE STRING "Sanitizers to enable, e.g. 'address,undefined' or 'thread'")

# Settings shared by every target of the port.
add_library(ccgi_options INTERFACE)
target_compile_features(ccgi_options INTERFACE cxx_std_20)
if(MSVC)
  # /utf-8: the sources are UTF-8 and hold non-ASCII string literals; without it
  # MSVC reads them in the system code page.
  target_compile_options(ccgi_options INTERFACE /W4 /permissive- /fp:precise /utf-8)
  if(CCGI_WERROR)
    target_compile_options(ccgi_options INTERFACE /WX)
  endif()
else()
  # The Java code is strictfp and its results are the reference: keep IEEE
  # semantics, i.e. no fast-math and no fused multiply-add contraction.
  target_compile_options(ccgi_options INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion
                                                -ffp-contract=off)
  if(CCGI_WERROR)
    target_compile_options(ccgi_options INTERFACE -Werror)
  endif()
  if(CCGI_SANITIZE)
    target_compile_options(ccgi_options INTERFACE -fsanitize=${CCGI_SANITIZE} -fno-omit-frame-pointer
                                                  -fno-sanitize-recover=all)
    target_link_options(ccgi_options INTERFACE -fsanitize=${CCGI_SANITIZE})
  endif()
endif()

find_package(ZLIB REQUIRED)
find_package(Threads REQUIRED)

include(FetchContent)
# Uses an installed nlohmann_json when there is one, otherwise downloads it.
FetchContent_Declare(
  nlohmann_json
  GIT_REPOSITORY https://github.com/nlohmann/json.git
  GIT_TAG v3.11.3
  GIT_SHALLOW TRUE
  FIND_PACKAGE_ARGS NAMES nlohmann_json
)
set(JSON_BuildTests OFF CACHE INTERNAL "")
FetchContent_MakeAvailable(nlohmann_json)

add_library(ccgi
  src/version.cpp
  src/ccg/atoms.cpp
  src/ccg/category.cpp
  src/ccg/ccgcat.cpp
  src/ccg/dependencies.cpp
  src/grammar/combinator.cpp
  src/grammar/grammar.cpp
  src/grammar/grammar_io.cpp
  src/grammar/induction.cpp
  src/grammar/normal_form.cpp
  src/grammar/rule.cpp
  src/config/configuration.cpp
  src/cuda/backend_reference.cpp
  src/cuda/backend_threads.cpp
  src/cuda/forest_encoder.cpp
  src/cuda/inside_outside.cpp
  src/data/auto_format.cpp
  src/evaluation/dependency_evaluation.cpp
  src/evaluation/format.cpp
  src/evaluation/graph.cpp
  src/evaluation/programs.cpp
  src/tools/tools.cpp
  src/experiments/experiment.cpp
  src/data/json_format.cpp
  src/data/sentence.cpp
  src/data/sentences.cpp
  src/data/tagset.cpp
  src/data/word_table.cpp
  src/hmm/bigram_model.cpp
  src/io/archive.cpp
  src/io/text_file.cpp
  src/learning/distribution.cpp
  src/learning/distribution_print.cpp
  src/models/argument_model.cpp
  src/models/hdp_argument_model.cpp
  src/models/k_best.cpp
  src/models/model.cpp
  src/models/model_file.cpp
  src/models/pcfg_model.cpp
  src/parser/chart.cpp
  src/parser/dependencies.cpp
  src/parser/induction_parser.cpp
  src/parser/tree.cpp
  src/math/log.cpp
  src/util/hash.cpp
  src/util/java_text.cpp
  src/util/logger.cpp
  src/util/thread_pool.cpp
)
add_library(ccgi::ccgi ALIAS ccgi)
target_include_directories(ccgi PUBLIC include)
target_link_libraries(ccgi PUBLIC ccgi_options Threads::Threads PRIVATE ZLIB::ZLIB nlohmann_json::nlohmann_json)
target_compile_definitions(ccgi PRIVATE CCGI_VERSION="${PROJECT_VERSION}")

if(CCGI_ENABLE_CUDA)
  # The kernels are a target of their own: they are compiled by nvcc, without
  # the warning flags of the port. -DCMAKE_CUDA_ARCHITECTURES chooses the GPUs
  # to build for.
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(ccgi_cuda_kernels STATIC src/cuda/cuda_io.cu)
  set_target_properties(ccgi_cuda_kernels PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
                                                     POSITION_INDEPENDENT_CODE ON)
  target_include_directories(ccgi_cuda_kernels PUBLIC src/cuda)
  if(MSVC)
    # The host compiler reads the CUDA headers, which are UTF-8, in the system
    # code page otherwise (warning C4819).
    target_compile_options(ccgi_cuda_kernels PRIVATE -Xcompiler=/utf-8)
  endif()
  target_link_libraries(ccgi_cuda_kernels PUBLIC CUDA::cudart)
  target_sources(ccgi PRIVATE src/cuda/cuda_io_backend.cpp)
  target_compile_definitions(ccgi PRIVATE CCGI_HAVE_CUDA)
  target_link_libraries(ccgi PRIVATE ccgi_cuda_kernels)
endif()

# The program: runs the training regimen of a configuration file.
add_executable(ccgi_main tools/ccgi_main.cpp)
set_target_properties(ccgi_main PROPERTIES OUTPUT_NAME ccgi)
target_link_libraries(ccgi_main PRIVATE ccgi::ccgi)

# Writes the port's results in the layout of the Java reference data.
add_executable(ccgi_eval tools/ccgi_eval.cpp)
target_link_libraries(ccgi_eval PRIVATE ccgi::ccgi)

add_executable(ccgi_tools tools/ccgi_tools.cpp)
target_link_libraries(ccgi_tools PRIVATE ccgi::ccgi)

add_executable(ccgi_golden_export tools/golden_export.cpp)
target_link_libraries(ccgi_golden_export PRIVATE ccgi::ccgi)

if(CCGI_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
